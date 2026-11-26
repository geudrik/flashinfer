"""Native CuTeDSL Hadamard-128 and E4M3 tile decoders for dense Trellis linear."""

from __future__ import annotations

from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cutlass_dsl import Int32, Int64, Uint32

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.intrinsics.memory import get_ptr_as_int64
from b12x._lib.intrinsics.trellis import packed_decode_lut_e4m3_direct_to_e4m3x8
from b12x._lib.program_cache import register_program_cache
from b12x._lib.quant.lut_e4m3 import (
    LUT_E4M3_DIRECT_TABLE_ENTRIES,
    lut_e4m3_direct_table,
)
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr
from b12x.moe._shared.kernels.w4a8_trellis_decode import (
    _w4a8_had128_quad,
    _w4a8_trellis_lane_geom,
)

_HADAMARD_CACHE: dict[tuple, TrellisHadamardCompileResult] = {}
_DECODE_E4M3_CACHE: dict[tuple, TrellisDecodeE4M3CompileResult] = {}

register_program_cache(_HADAMARD_CACHE)
register_program_cache(_DECODE_E4M3_CACHE)


def _dtype_tag(dtype: torch.dtype | str) -> str:
    if dtype in (torch.float16, "float16", "fp16"):
        return "fp16"
    if dtype in (torch.bfloat16, "bfloat16", "bf16"):
        return "bf16"
    raise TypeError(f"unsupported Trellis Hadamard dtype {dtype!r}")


def _cutlass_dtype(tag: str):
    if tag == "fp16":
        return cutlass.Float16
    if tag == "bf16":
        return cutlass.BFloat16
    raise ValueError(f"unsupported Trellis Hadamard dtype tag {tag!r}")


@dataclass(frozen=True)
class TrellisHadamardCompileResult:
    compiled: object
    in_dtype: str
    out_dtype: str
    has_left_scale: bool
    has_right_scale: bool


class TrellisHadamard128Kernel:
    """Block-128 normalized Sylvester Hadamard with optional pre/post FP16 vector scales."""

    warps_per_cta = 4
    cta_threads = warps_per_cta * 32

    def __init__(
        self,
        *,
        in_dtype: str,
        out_dtype: str,
        has_left_scale: bool,
        has_right_scale: bool,
    ) -> None:
        if in_dtype not in ("fp16", "bf16") or out_dtype not in ("fp16", "bf16"):
            raise ValueError("TrellisHadamard128Kernel requires fp16 or bf16 I/O")
        self.in_dtype = in_dtype
        self.out_dtype = out_dtype
        self.has_left_scale = bool(has_left_scale)
        self.has_right_scale = bool(has_right_scale)

    @cute.jit
    def _cast_out(self, value: cutlass.Float32):
        if cutlass.const_expr(self.out_dtype == "fp16"):
            return cutlass.Float16(value)
        return cutlass.BFloat16(value)

    @cute.jit
    def __call__(
        self,
        src_ptr: cute.Pointer,
        dst_ptr: cute.Pointer,
        left_ptr: cute.Pointer,
        right_ptr: cute.Pointer,
        cols: cutlass.Int32,
        total_blocks: cutlass.Int32,
        scale: cutlass.Float32,
        grid_x: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        total_elems = Int64(total_blocks) * Int64(128)
        src_flat = cute.make_tensor(
            src_ptr, layout=cute.make_layout((total_elems,), stride=(1,))
        )
        dst_flat = cute.make_tensor(
            dst_ptr, layout=cute.make_layout((total_elems,), stride=(1,))
        )
        left_flat = cute.make_tensor(
            left_ptr, layout=cute.make_layout((Int64(cols),), stride=(1,))
        )
        right_flat = cute.make_tensor(
            right_ptr, layout=cute.make_layout((Int64(cols),), stride=(1,))
        )
        self.kernel(
            src_flat,
            dst_flat,
            left_flat,
            right_flat,
            cols,
            total_blocks,
            scale,
        ).launch(
            grid=(grid_x, 1, 1),
            block=[self.cta_threads, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        src_flat: cute.Tensor,
        dst_flat: cute.Tensor,
        left_flat: cute.Tensor,
        right_flat: cute.Tensor,
        cols: cutlass.Int32,
        total_blocks: cutlass.Int32,
        scale: cutlass.Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        blk = Int32(bidx) * Int32(self.warps_per_cta) + warp
        if blk < total_blocks:
            blocks_per_row = cols >> Int32(7)
            col_blk = blk % blocks_per_row
            col0 = (col_blk << Int32(7)) + (lane << Int32(2))
            base = Int64(blk) * Int64(128) + Int64(lane << Int32(2))

            v0 = src_flat[base + Int64(0)].to(cutlass.Float32)
            v1 = src_flat[base + Int64(1)].to(cutlass.Float32)
            v2 = src_flat[base + Int64(2)].to(cutlass.Float32)
            v3 = src_flat[base + Int64(3)].to(cutlass.Float32)

            if cutlass.const_expr(self.has_left_scale):
                v0 *= left_flat[col0 + Int32(0)].to(cutlass.Float32)
                v1 *= left_flat[col0 + Int32(1)].to(cutlass.Float32)
                v2 *= left_flat[col0 + Int32(2)].to(cutlass.Float32)
                v3 *= left_flat[col0 + Int32(3)].to(cutlass.Float32)

            v0, v1, v2, v3 = _w4a8_had128_quad(v0, v1, v2, v3, lane)

            if cutlass.const_expr(self.has_right_scale):
                v0 *= right_flat[col0 + Int32(0)].to(cutlass.Float32)
                v1 *= right_flat[col0 + Int32(1)].to(cutlass.Float32)
                v2 *= right_flat[col0 + Int32(2)].to(cutlass.Float32)
                v3 *= right_flat[col0 + Int32(3)].to(cutlass.Float32)

            v0 *= scale
            v1 *= scale
            v2 *= scale
            v3 *= scale

            dst_flat[base + Int64(0)] = self._cast_out(v0)
            dst_flat[base + Int64(1)] = self._cast_out(v1)
            dst_flat[base + Int64(2)] = self._cast_out(v2)
            dst_flat[base + Int64(3)] = self._cast_out(v3)


def compile_trellis_hadamard_128(
    *,
    in_dtype: torch.dtype | str,
    out_dtype: torch.dtype | str,
    has_left_scale: bool,
    has_right_scale: bool,
) -> TrellisHadamardCompileResult:
    in_tag = _dtype_tag(in_dtype)
    out_tag = _dtype_tag(out_dtype)
    has_left = bool(has_left_scale)
    has_right = bool(has_right_scale)
    device = int(torch.cuda.current_device()) if torch.cuda.is_available() else None
    compile_key = ("trellis_had128", in_tag, out_tag, has_left, has_right)
    cache_key = (device, compile_key)
    cached = _HADAMARD_CACHE.get(cache_key)
    if cached is not None:
        return attach_programs(cached, cached.compiled)

    kernel = TrellisHadamard128Kernel(
        in_dtype=in_tag,
        out_dtype=out_tag,
        has_left_scale=has_left,
        has_right_scale=has_right,
    )
    raise_if_kernel_resolution_frozen(
        "cute.compile", target=kernel, cache_key=cache_key
    )
    src_fake = make_ptr(
        _cutlass_dtype(in_tag), 16, cute.AddressSpace.gmem, assumed_align=8
    )
    dst_fake = make_ptr(
        _cutlass_dtype(out_tag), 16, cute.AddressSpace.gmem, assumed_align=8
    )
    scale_fake = make_ptr(
        cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=8
    )
    compiled = b12x_compile(
        kernel,
        src_fake,
        dst_fake,
        scale_fake,
        scale_fake,
        Int32(128),
        Int32(1),
        cutlass.Float32(1.0),
        Int32(1),
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "gemm.trellis_linear.had128",
            1,
            compile_key,
        ),
    )
    result = TrellisHadamardCompileResult(
        compiled=compiled,
        in_dtype=in_tag,
        out_dtype=out_tag,
        has_left_scale=has_left,
        has_right_scale=has_right,
    )
    attach_programs(result, compiled)
    _HADAMARD_CACHE[cache_key] = result
    return result


def run_trellis_hadamard_128(
    source: torch.Tensor,
    destination: torch.Tensor,
    left_scale: torch.Tensor | None = None,
    right_scale: torch.Tensor | None = None,
    scale: float = 1.0,
    *,
    launcher: TrellisHadamardCompileResult | None = None,
    stream: cuda.CUstream | None = None,
) -> torch.Tensor:
    if (
        source.ndim != 2
        or destination.shape != source.shape
        or source.device != destination.device
        or not source.is_cuda
        or not source.is_contiguous()
        or not destination.is_contiguous()
    ):
        raise ValueError(
            "Trellis Hadamard-128 requires matching contiguous 2D CUDA tensors"
        )
    rows, cols = (int(v) for v in source.shape)
    if cols <= 0 or cols % 128 != 0:
        raise ValueError(f"Trellis Hadamard-128 requires cols % 128 == 0, got {cols}")
    in_tag = _dtype_tag(source.dtype)
    out_tag = _dtype_tag(destination.dtype)
    has_left = left_scale is not None
    has_right = right_scale is not None
    for name, vec in (("left_scale", left_scale), ("right_scale", right_scale)):
        if vec is not None and (
            vec.device != source.device
            or vec.dtype != torch.float16
            or tuple(vec.shape) != (cols,)
            or not vec.is_contiguous()
        ):
            raise ValueError(
                f"{name} must be contiguous float16[({cols},)] on {source.device}"
            )
    if launcher is None:
        with torch.cuda.device(source.device):
            launcher = compile_trellis_hadamard_128(
                in_dtype=in_tag,
                out_dtype=out_tag,
                has_left_scale=has_left,
                has_right_scale=has_right,
            )
    elif (
        launcher.in_dtype,
        launcher.out_dtype,
        launcher.has_left_scale,
        launcher.has_right_scale,
    ) != (in_tag, out_tag, has_left, has_right):
        raise ValueError("Trellis Hadamard-128 launcher metadata mismatch")

    total_blocks = rows * (cols // 128)
    if total_blocks <= 0:
        return destination
    grid_x = (
        total_blocks + TrellisHadamard128Kernel.warps_per_cta - 1
    ) // TrellisHadamard128Kernel.warps_per_cta
    dummy_ptr = source.data_ptr()
    left_ptr = left_scale.data_ptr() if left_scale is not None else dummy_ptr
    right_ptr = right_scale.data_ptr() if right_scale is not None else dummy_ptr
    active_stream = current_cuda_stream() if stream is None else stream
    launcher.compiled(
        make_ptr(
            _cutlass_dtype(in_tag),
            source.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=8,
        ),
        make_ptr(
            _cutlass_dtype(out_tag),
            destination.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=8,
        ),
        make_ptr(cutlass.Float16, left_ptr, cute.AddressSpace.gmem, assumed_align=8),
        make_ptr(cutlass.Float16, right_ptr, cute.AddressSpace.gmem, assumed_align=8),
        cols,
        total_blocks,
        float(scale),
        grid_x,
        active_stream,
    )
    return destination


@dataclass(frozen=True)
class TrellisDecodeE4M3CompileResult:
    compiled: object
    bits: int


class TrellisLutE4M3DecodeKernel:
    """Decode ``[K/16, N/16, 16*bits]i16`` ``lut_e4m3`` tiles to ``[N, K]`` E4M3."""

    warps_per_cta = 4
    cta_threads = warps_per_cta * 32

    def __init__(self, *, bits: int) -> None:
        bits = int(bits)
        if bits not in (2, 3, 4):
            raise ValueError(f"TrellisLutE4M3DecodeKernel requires bits in (2,3,4), got {bits}")
        self.bits = bits
        self.words_per_tile = 8 * bits

    @cute.jit
    def __call__(
        self,
        trellis_u32: cute.Tensor,
        direct_lut: cute.Tensor,
        out_u16_ptr: cute.Pointer,
        k16: cutlass.Int32,
        n16: cutlass.Int32,
        grid_x: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        total_u16 = Int64(n16) * Int64(16) * Int64(k16) * Int64(8)
        out_u16 = cute.make_tensor(
            out_u16_ptr, layout=cute.make_layout((total_u16,), stride=(1,))
        )
        self.kernel(
            trellis_u32,
            direct_lut,
            out_u16,
            k16,
            n16,
        ).launch(
            grid=(grid_x, 1, 1),
            block=[self.cta_threads, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        trellis_u32: cute.Tensor,
        direct_lut: cute.Tensor,
        out_u16: cute.Tensor,
        k16: cutlass.Int32,
        n16: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        lane = tid & Int32(31)
        warp = tid >> Int32(5)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class SharedStorage:
            ring: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, 4 * 32], 128
            ]
            tile_u16: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint16, 4 * 128], 128
            ]

        storage = smem.allocate(SharedStorage)
        ring_smem = storage.ring.get_tensor(cute.make_layout((4 * 32,)))
        tile_smem = storage.tile_u16.get_tensor(cute.make_layout((4, 16, 8)))
        lut_addr = get_ptr_as_int64(direct_lut, Int32(0))

        total_tiles = k16 * n16
        tile_idx = Int32(bidx) * Int32(self.warps_per_cta) + warp
        if tile_idx < total_tiles:
            w_words = Int32(self.words_per_tile)
            src_base = Int64(tile_idx) * Int64(self.words_per_tile)
            ring_warp_off = warp * Int32(32)
            if lane < w_words:
                ring_smem[ring_warp_off + lane] = trellis_u32[src_base + Int64(lane)]
            cute.arch.sync_warp()

            ia, ib, s2 = _w4a8_trellis_lane_geom(lane, self.bits)
            a = Uint32(ring_smem[ring_warp_off + ia])
            b = Uint32(ring_smem[ring_warp_off + ib])
            merged = (Int64(a) << Int64(32)) | Int64(b)
            win_a = Uint32(merged >> Int64(s2))
            win_b = Uint32(merged >> Int64(s2 + Int32(4 * self.bits)))
            lo, hi = packed_decode_lut_e4m3_direct_to_e4m3x8(
                win_a,
                win_b,
                lut_addr,
                self.bits,
                rate_indexed=True,
            )

            r = lane & Int32(3)
            n0 = ((lane >> Int32(3)) << Int32(1)) + ((lane >> Int32(2)) & Int32(1))
            tile_smem[warp, n0, r] = cutlass.Uint16(lo & Uint32(0xFFFF))
            tile_smem[warp, n0, r + Int32(4)] = cutlass.Uint16(lo >> Uint32(16))
            tile_smem[warp, n0 + Int32(8), r] = cutlass.Uint16(hi & Uint32(0xFFFF))
            tile_smem[warp, n0 + Int32(8), r + Int32(4)] = cutlass.Uint16(
                hi >> Uint32(16)
            )
            cute.arch.sync_warp()

            k_tile = tile_idx // n16
            n_tile = tile_idx - k_tile * n16
            row_stride_u16 = Int64(k16) * Int64(8)
            for step in cutlass.range_constexpr(4):
                elem = lane + Int32(step * 32)
                row_local = elem >> Int32(3)
                col_u16 = elem & Int32(7)
                global_row = Int64(n_tile * Int32(16) + row_local)
                global_col_u16 = Int64(k_tile * Int32(8) + col_u16)
                out_u16[global_row * row_stride_u16 + global_col_u16] = tile_smem[
                    warp, row_local, col_u16
                ]


def compile_trellis_decode_e4m3(*, bits: int) -> TrellisDecodeE4M3CompileResult:
    bits = int(bits)
    device = int(torch.cuda.current_device()) if torch.cuda.is_available() else None
    compile_key = ("trellis_decode_e4m3", bits)
    cache_key = (device, compile_key)
    cached = _DECODE_E4M3_CACHE.get(cache_key)
    if cached is not None:
        return attach_programs(cached, cached.compiled)

    kernel = TrellisLutE4M3DecodeKernel(bits=bits)
    raise_if_kernel_resolution_frozen(
        "cute.compile", target=kernel, cache_key=cache_key
    )
    trellis_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint32, (8 * bits,), assumed_align=16
    )
    lut_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (LUT_E4M3_DIRECT_TABLE_ENTRIES,), assumed_align=16
    )
    out_fake = make_ptr(cutlass.Uint16, 16, cute.AddressSpace.gmem, assumed_align=16)
    compiled = b12x_compile(
        kernel,
        trellis_fake,
        lut_fake,
        out_fake,
        Int32(1),
        Int32(1),
        Int32(1),
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "gemm.trellis_linear.decode_e4m3",
            1,
            compile_key,
        ),
    )
    result = TrellisDecodeE4M3CompileResult(compiled=compiled, bits=bits)
    attach_programs(result, compiled)
    _DECODE_E4M3_CACHE[cache_key] = result
    return result


def run_trellis_decode_e4m3(
    trellis_i32: torch.Tensor,
    out_e4m3: torch.Tensor,
    *,
    bits: int,
    direct_lut: torch.Tensor | None = None,
    launcher: TrellisDecodeE4M3CompileResult | None = None,
    stream: cuda.CUstream | None = None,
) -> torch.Tensor:
    if (
        out_e4m3.ndim != 2
        or out_e4m3.dtype != torch.float8_e4m3fn
        or not out_e4m3.is_cuda
        or not out_e4m3.is_contiguous()
    ):
        raise ValueError("out_e4m3 must be a contiguous 2D CUDA float8_e4m3fn matrix")
    out_features, in_features = (int(v) for v in out_e4m3.shape)
    if out_features % 16 != 0 or in_features % 16 != 0:
        raise ValueError("out_e4m3 dimensions must be multiples of 16")
    k16 = in_features // 16
    n16 = out_features // 16
    expected_u32 = k16 * n16 * 8 * int(bits)
    flat_u32 = trellis_i32.view(torch.uint32).reshape(-1)
    if flat_u32.numel() != expected_u32 or flat_u32.device != out_e4m3.device:
        raise ValueError("trellis_i32 word count or device does not match out_e4m3")
    if direct_lut is None:
        direct_lut = lut_e4m3_direct_table(out_e4m3.device)
    if launcher is None:
        with torch.cuda.device(out_e4m3.device):
            launcher = compile_trellis_decode_e4m3(bits=bits)
    elif launcher.bits != int(bits):
        raise ValueError("Trellis E4M3 decode launcher bits mismatch")
    total_tiles = k16 * n16
    grid_x = (
        total_tiles + TrellisLutE4M3DecodeKernel.warps_per_cta - 1
    ) // TrellisLutE4M3DecodeKernel.warps_per_cta
    active_stream = current_cuda_stream() if stream is None else stream
    launcher.compiled(
        flat_u32,
        direct_lut,
        make_ptr(
            cutlass.Uint16,
            out_e4m3.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        k16,
        n16,
        grid_x,
        active_stream,
    )
    return out_e4m3
