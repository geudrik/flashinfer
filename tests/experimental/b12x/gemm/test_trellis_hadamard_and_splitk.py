"""Unit and SM120 GPU tests for native CuTeDSL Trellis Hadamard-128, direct E4M3 tile decode, and Split-K Trellis linear."""

from __future__ import annotations

import pytest
import torch

from b12x._lib.quant.lut_e4m3 import lut_e4m3_direct_table_cpu
from b12x.gemm import trellis_linear
from b12x.gemm.trellis_linear._hadamard import (
    run_trellis_decode_e4m3,
    run_trellis_hadamard_128,
)
from b12x.gemm.trellis_linear._tuning import TrellisConfig
from b12x.preparation import PreparationSession, PreparedCall


def _sm12x_available() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return major == 12 and minor in (0, 1)


def _reference_fwht_128(x: torch.Tensor) -> torch.Tensor:
    h = x.float().reshape(*x.shape[:-1], x.shape[-1] // 128, 128)
    step = 1
    while step < 128:
        h = h.view(*h.shape[:-1], 128 // (2 * step), 2, step)
        a, b = h[..., 0, :], h[..., 1, :]
        h = torch.stack((a + b, a - b), dim=-2).reshape(*x.shape[:-1], x.shape[-1] // 128, 128)
        step *= 2
    return (h * (128 ** -0.5)).reshape(x.shape)


def _reference_decode_lut_e4m3(trellis: torch.Tensor, bits: int) -> torch.Tensor:
    k_tiles, n_tiles, words_i16 = trellis.shape
    assert words_i16 == 16 * bits
    u16 = trellis.detach().cpu().view(torch.uint16).to(torch.int64)
    words = (u16[..., 0::2] | (u16[..., 1::2] << 16)) & 0xFFFFFFFF
    width = 8 * bits
    rate_offset = (bits - 2) << 16
    direct = lut_e4m3_direct_table_cpu()[rate_offset : rate_offset + (1 << 16)]

    out = torch.empty((n_tiles * 16, k_tiles * 16), dtype=torch.uint8)
    for kt in range(k_tiles):
        for nt in range(n_tiles):
            tile_w = words[kt, nt]
            for lane in range(32):
                r = lane % 4
                n0 = 2 * (lane // 8) + ((lane >> 2) & 1)
                ks = (2 * r, 2 * r + 1, 2 * r + 8, 2 * r + 9)
                for j in range(8):
                    end_bit = (lane * 8 + j + 257) * bits
                    start_bit = end_bit - 16
                    w0 = (start_bit // 32) % width
                    w1 = ((end_bit - 1) // 32) % width
                    shift = ((end_bit - 1) // 32 + 1) * 32 - end_bit
                    merged = (int(tile_w[w0].item()) << 32) | int(tile_w[w1].item())
                    win = (merged >> shift) & 0xFFFF
                    row = nt * 16 + n0 + (8 if j >= 4 else 0)
                    col = kt * 16 + ks[j % 4]
                    out[row, col] = direct[win]
    return out.view(torch.float8_e4m3fn)


@pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120/SM121 GPU")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_trellis_hadamard_128_matches_reference(dtype: torch.dtype) -> None:
    torch.manual_seed(2026)
    device = torch.device("cuda", torch.cuda.current_device())
    x = torch.randn((7, 512), dtype=dtype, device=device)
    left = (torch.randint(0, 2, (512,), device=device) * 2 - 1).to(torch.float16)
    right = (torch.randn((512,), device=device) * 0.5).to(torch.float16)

    out_left = torch.empty_like(x)
    run_trellis_hadamard_128(x, out_left, left, None, 1.0)
    ref_left = _reference_fwht_128(x.float() * left.float()).to(dtype)
    tol = 5e-3 if dtype == torch.float16 else 3e-2
    assert (out_left.float() - ref_left.float()).abs().max().item() <= tol

    out_right = torch.empty_like(x)
    run_trellis_hadamard_128(x, out_right, None, right, 1.0)
    ref_right = (_reference_fwht_128(x.float()) * right.float()).to(dtype)
    assert (out_right.float() - ref_right.float()).abs().max().item() <= tol


@pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120/SM121 GPU")
@pytest.mark.parametrize("bits", [2, 3, 4])
def test_trellis_decode_e4m3_is_bit_exact(bits: int) -> None:
    torch.manual_seed(4096 + bits)
    device = torch.device("cuda", torch.cuda.current_device())
    in_features, out_features = 256, 384
    trellis = torch.randint(
        -32768,
        32767,
        (in_features // 16, out_features // 16, 16 * bits),
        dtype=torch.int16,
        device=device,
    )
    actual = torch.empty((out_features, in_features), dtype=torch.float8_e4m3fn, device=device)
    run_trellis_decode_e4m3(trellis.view(torch.int32), actual, bits=bits)
    expected = _reference_decode_lut_e4m3(trellis, bits).to(device)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120/SM121 GPU")
def test_trellis_split_k_matches_whole_tile_and_replays_graph() -> None:
    torch.manual_seed(777)
    device = torch.device("cuda", torch.cuda.current_device())
    m, in_features, out_features = 4, 2048, 512
    trellis = torch.randint(
        -32768,
        32767,
        (in_features // 16, out_features // 16, 48),
        dtype=torch.int16,
        device=device,
    )
    suh = (torch.randint(0, 2, (in_features,), device=device) * 2 - 1).to(torch.float16)
    svh = (torch.randn((out_features,), device=device) * 0.05).to(torch.float16)
    weight = trellis_linear.prepare_weight(
        trellis,
        suh,
        svh,
        codebook="lut_e4m3",
        params_dtype=torch.float16,
    )
    x = torch.randn((m, in_features), dtype=torch.float16, device=device) * 0.1
    c_tmp = torch.empty((1 << 22,), dtype=torch.float32, device=device)

    def _run_mode(split_k: bool) -> torch.Tensor:
        out = torch.empty((m, out_features), dtype=torch.float16, device=device)
        gemm_out = torch.empty_like(out)
        rot = torch.empty_like(x)
        kw = {"output": out, "gemm_output": gemm_out, "rotated_f16": rot}
        query = trellis_linear.query_from_weight(
            weight,
            max_rows=m,
            input_dtype=torch.float16,
            output_mode="provided",
            c_tmp_mode="provided",
            gemm_output_provided=True,
            rotated_f16_provided=True,
        )
        override = TrellisConfig(backend="cutedsl", block_rows=8, tile_k=128, tile_n=64, split_k=split_k)
        plan = trellis_linear.plan(query, weight=weight, c_tmp=c_tmp, override=override)
        req = plan.request(
            name=f"split_{split_k}",
            prepare_call=lambda state: PreparedCall(run=lambda: state.run(x, **kw)),
        )
        with PreparationSession(device=device, autotune=False, compile_workers=1) as session:
            session.prepare((req,))
            eager = trellis_linear.run(x, plan=plan, **kw).clone()
            if split_k:
                g = torch.cuda.CUDAGraph()
                with session.capture(), torch.cuda.graph(g):
                    trellis_linear.run(x, plan=plan, **kw)
                out.fill_(float("nan"))
                for _ in range(10):
                    g.replay()
                torch.cuda.synchronize(device)
                assert torch.equal(out, eager)
        return eager

    whole = _run_mode(False)
    split = _run_mode(True)
    cos = torch.nn.functional.cosine_similarity(whole.float().flatten(), split.float().flatten(), dim=0)
    assert float(cos) >= 0.9999
