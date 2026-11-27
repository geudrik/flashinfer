"""CPU qualification of mul1_e4m3, dual-width projection slots, Trellis A8 planning, and exlr8."""

from __future__ import annotations

import json
import pathlib
import struct

import pytest
import torch

from b12x.moe import fused_moe
from b12x.moe.checkpoints.exl3 import trellis_from_exl3
from b12x.moe.checkpoints.exlr8 import (
    _SafeFile,
    _decode_tiles,
    _reconstruct_trellis,
    decode_exlr8_shared_expert,
    load_exlr8_dense_layer,
    load_exlr8_vocab,
    read_exlr8_layer,
    read_exlr8_manifest,
    trellis_from_exlr8,
)
from b12x.moe.fused_moe._impl import plan_tp_moe_execution
from b12x.moe.fused_moe.config import TrellisCodebook, TrellisConfig
from b12x.moe.fused_moe.source import TrellisSource
from b12x.moe.fused_moe.trellis import (
    _effective_input_scales,
    _effective_intermediate_scales,
    _effective_output_scales,
)
from b12x.moe.fused_moe.trellis_layout import (
    TrellisStaging,
    assemble_projection_uniform_slots,
)
from tests.experimental.b12x.moe.test_trellis_adapter import _layer


_TORCH_TO_SAFE_DTYPE = {
    torch.bfloat16: "BF16",
    torch.float16: "F16",
    torch.float32: "F32",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.int16: "I16",
    torch.int8: "I8",
    torch.uint8: "U8",
}


def _write_safetensors(
    path: pathlib.Path,
    tensors: dict[str, torch.Tensor],
    *,
    metadata: dict[str, str] | None = None,
    dtype_overrides: dict[str, str] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    dtype_overrides = dtype_overrides or {}
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    blobs: list[bytes] = []
    offset = 0
    for name, tensor in tensors.items():
        contig = tensor.detach().cpu().contiguous()
        raw = bytes(contig.view(torch.uint8).reshape(-1).numpy())
        end = offset + len(raw)
        header[name] = {
            "dtype": dtype_overrides.get(name, _TORCH_TO_SAFE_DTYPE[contig.dtype]),
            "shape": list(contig.shape),
            "data_offsets": [offset, end],
        }
        blobs.append(raw)
        offset = end
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        for raw in blobs:
            handle.write(raw)


def _dual_width_config(
    *,
    codebook: str = "mul1_e4m3",
    granularity: str = "per_expert_projection",
    per_expert_scales: bool = True,
) -> TrellisConfig:
    vec = "per_expert" if per_expert_scales else "broadcast"
    return TrellisConfig.from_dict(
        {
            "version": 2,
            "codebook": codebook,
            "rate": {"granularity": granularity},
            "scale": {
                "input_scales": {"vectors": vec, "gains": "none"},
                "intermediate_scales": {"vectors": "per_expert", "gains": "none"},
                "output_scales": {"vectors": vec, "gains": "none"},
            },
            "transform": {
                "projection": {"kind": "scaled_hadamard", "block_size": 128},
                "expert": {"kind": "none"},
            },
        }
    )


def test_mul1_codebook_and_dual_width_source_validation() -> None:
    from b12x.moe._shared.trellis_codebooks import MUL1_MULTIPLIER, normalize_codebook

    assert normalize_codebook("mul1") == "mul1_e4m3"
    assert normalize_codebook("mul1_e4m3") == "mul1_e4m3"
    assert normalize_codebook(MUL1_MULTIPLIER) == "mul1_e4m3"
    with pytest.raises(ValueError, match="mul1_e4m3"):
        _dual_width_config(codebook="mul1")

    cfg = _dual_width_config(codebook="mul1_e4m3")
    assert cfg.codebook is TrellisCodebook.MUL1_E4M3
    src = TrellisSource(config=cfg, uniform_bits=2, fc2_uniform_bits=4)
    assert src.uniform_bits == 2
    assert src.fc2_uniform_bits == 4
    assert src.effective_fc2_bits == 4

    src_same = TrellisSource(
        config=_dual_width_config(granularity="uniform"), uniform_bits=3
    )
    assert src_same.effective_fc2_bits == 3

    with pytest.raises(ValueError, match="per_expert_projection"):
        TrellisSource(
            config=_dual_width_config(granularity="uniform"),
            uniform_bits=2,
            fc2_uniform_bits=4,
        )

    with pytest.raises(ValueError, match="K2/K3/K4"):
        TrellisSource(config=cfg, uniform_bits=2, fc2_uniform_bits=5)


@pytest.mark.parametrize("fc1_bits,fc2_bits", [(2, 3), (2, 4), (4, 2), (3, 3)])
@pytest.mark.parametrize("batch", [1, 2, 16])
def test_dual_width_slot_assembly_is_bit_exact(
    fc1_bits: int, fc2_bits: int, batch: int
) -> None:
    experts, hidden, slots = 5, 256, 4
    tiles = hidden // 16
    fc1_bytes = tiles * 64 * fc1_bits
    fc2_bytes = tiles * 64 * fc2_bits
    stride = 2 * fc1_bytes + fc2_bytes
    payload = experts * stride
    padded = torch.zeros((slots, payload + 512), dtype=torch.uint8)
    padded[:, :payload] = torch.randint(
        0, 256, (slots, payload), dtype=torch.uint8, generator=torch.Generator().manual_seed(17)
    )
    codes = padded[:, :payload]

    expected_w13 = torch.empty(
        (2, experts, tiles, 2 * slots, 16 * fc1_bits), dtype=torch.int16
    )
    expected_w2 = torch.empty(
        (experts, 2 * slots, tiles, 16 * fc2_bits), dtype=torch.int16
    )
    for slot in range(slots):
        for expert in range(experts):
            base = expert * stride
            for mat in range(2):
                start = base + mat * fc1_bytes
                words = codes[slot, start : start + fc1_bytes].contiguous().view(torch.int16)
                for half in range(2):
                    plane = words[
                        half * tiles * 16 * fc1_bits : (half + 1) * tiles * 16 * fc1_bits
                    ]
                    expected_w13[mat, expert, :, 2 * slot + half] = plane.view(
                        tiles, 16 * fc1_bits
                    )
            down_start = base + 2 * fc1_bytes
            down_words = (
                codes[slot, down_start : down_start + fc2_bytes]
                .contiguous()
                .view(torch.int16)
            )
            for half in range(2):
                plane = down_words[
                    half * tiles * 16 * fc2_bits : (half + 1) * tiles * 16 * fc2_bits
                ]
                expected_w2[expert, 2 * slot + half] = plane.view(tiles, 16 * fc2_bits)

    actual_w13, actual_w2 = assemble_projection_uniform_slots(
        codes,
        num_experts=experts,
        hidden_size=hidden,
        fc1_bits=fc1_bits,
        fc2_bits=fc2_bits,
        device="cpu",
        staging=TrellisStaging(max_experts=batch),
    )
    assert torch.equal(actual_w13, expected_w13)
    assert torch.equal(actual_w2, expected_w2)

    one_expert_bytes = slots * stride
    budget = TrellisStaging(max_bytes=2 * one_expert_bytes + 13)
    assert (
        budget.batch_size(
            slots=slots, hidden_size=hidden, bits=fc1_bits, fc2_bits=fc2_bits
        )
        == 2
    )


def test_trellis_a8_planning_and_execution_dispatch() -> None:
    # 1. Broadcast scales + lut_e4m3 K3 (GLM-5.3 / Qwen3.8 EXL3-K3 contract).
    exl3_source, _ = trellis_from_exl3(
        _layer(first=0, slots=16, experts=8, bits=3, per_expert=False, hadamard=False)
    )
    exl3_plan = fused_moe.plan_weights(
        source=exl3_source,
        activation=fused_moe.ActivationSpec(
            mode="a8",
            nonlinearity="silu",
            io_dtype=torch.bfloat16,
            rotation_dtype=torch.float16,
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=8, hidden_size=512, intermediate_size=512
        ),
    )
    assert exl3_plan._impl.quant_modes == frozenset({"w4a8_mx", "w4a16"})
    assert exl3_plan._impl.trellis_bits == 3
    assert exl3_plan._impl.fc2_trellis_bits is None
    assert exl3_source.effective_fc2_bits == 3
    assert exl3_plan._impl.trellis_full_rotation is True
    assert exl3_plan._impl.trellis_broadcast_suh is True
    assert exl3_plan._impl.trellis_broadcast_svh is True

    # 2. Per-expert scales + mul1_e4m3 dual-width K2/K4 (exlr8 contract).
    exlr8_source = TrellisSource(
        config=_dual_width_config(codebook="mul1_e4m3", per_expert_scales=True),
        uniform_bits=2,
        fc2_uniform_bits=4,
    )
    exlr8_plan = fused_moe.plan_weights(
        source=exlr8_source,
        activation=fused_moe.ActivationSpec(
            mode="a8",
            nonlinearity="silu",
            io_dtype=torch.bfloat16,
            rotation_dtype=torch.float16,
            swiglu_limit=10.0,
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=16, hidden_size=512, intermediate_size=256
        ),
    )
    assert exlr8_plan._impl.quant_modes == frozenset({"w4a8_mx", "w4a16"})
    assert exlr8_plan._impl.trellis_codebook == "mul1_e4m3"
    assert exlr8_plan._impl.trellis_bits == 2
    assert exlr8_plan._impl.fc2_trellis_bits == 4
    assert exlr8_plan._impl.trellis_broadcast_suh is False
    assert exlr8_plan._impl.trellis_broadcast_svh is False

    # 3. Verify decode M=1..8 dispatches to micro (w4a8_mx) and M>8 dispatches to w4a16.
    from b12x.moe.fused_moe._tuning import MoeDecodeQuery, _default_config
    from b12x.preparation import FrozenMapping

    def _query_for_tokens(num_tokens: int) -> MoeDecodeQuery:
        return MoeDecodeQuery(
            quant_mode="multi",
            quant_modes=("w4a16", "w4a8_mx"),
            source_format="b12x_trellis",
            activation="silu",
            io_dtype="bfloat16",
            num_experts=16,
            hidden_size=512,
            intermediate_size=256,
            top_k=8,
            num_tokens=num_tokens,
            routed_rows=num_tokens * 8,
            route_num_experts=None,
            route_logits_dtype=None,
            apply_router_weight_on_input=False,
            collect_activation_amax=False,
            deterministic_output=False,
            swiglu_limit=10.0,
            swiglu_alpha=None,
            swiglu_beta=None,
            w13_layout="w31",
            weight_layouts=("trellis_native",),
            w4a16_weight_layout="trellis_t256",
            w4a16_scale_format="trellis_scales",
            w4a16_block_size_m=None,
            fast_math=True,
            numerical_recipe=None,
            controls=FrozenMapping(),
        )

    for num_tokens in (1, 2, 4, 5, 8):
        cfg = _default_config(_query_for_tokens(num_tokens), None)
        assert cfg.backend == "micro"
        exec_plan = plan_tp_moe_execution(
            num_tokens=num_tokens,
            num_topk=8,
            device=torch.device("cpu"),
            weight_plan=exlr8_plan._impl,
            quant_mode="w4a8_mx",
            decode_config=cfg,
        )
        assert exec_plan.implementation == "micro"
        assert exec_plan.spec.quant_mode == "w4a8_mx"

    for num_tokens in (9, 16, 64):
        cfg = _default_config(_query_for_tokens(num_tokens), None)
        assert cfg.backend == "w4a16"
        exec_plan = plan_tp_moe_execution(
            num_tokens=num_tokens,
            num_topk=8,
            device=torch.device("cpu"),
            weight_plan=exlr8_plan._impl,
            quant_mode="w4a16",
            decode_config=cfg,
        )
        assert exec_plan.implementation == "w4a16"
        assert exec_plan.spec.quant_mode == "w4a16"


def _build_synthetic_exlr8_repo(root: pathlib.Path) -> dict[str, torch.Tensor]:
    hidden = 128
    inter = 256
    units = inter // 128  # 2 units = 8 slots (TP2 -> 4 slots = 128 channels/rank)
    experts = 4
    fc1_bits, fc2_bits = 2, 3
    gen = torch.Generator().manual_seed(2026)

    manifest = {
        "format": "exlr8-v2-manifest",
        "name": "bit322",
        "version": "2.0",
        "set_id": "synth-glm53",
        "layers": {
            "3": {
                "gate": [[fc1_bits] * units for _ in range(experts)],
                "up": [[fc1_bits] * units for _ in range(experts)],
                "down": [fc2_bits] * experts,
                "shared": {
                    "gate": [fc1_bits] * units,
                    "up": [fc1_bits] * units,
                    "down": fc2_bits,
                },
            }
        },
        "dense": {"3": {"self_attn.o_proj": 4}},
    }
    manifest_path = root / "manifests" / "exlr8-manifest-bit322.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest))

    fc1_unit_bytes = 16 * fc1_bits * hidden
    fc2_unit_bytes = 16 * fc2_bits * hidden

    k2_tensors = {
        "trellis.gate.mul1": torch.randint(
            0, 256, (experts * units * fc1_unit_bytes,), dtype=torch.uint8, generator=gen
        ),
        "trellis.up.mul1": torch.randint(
            0, 256, (experts * units * fc1_unit_bytes,), dtype=torch.uint8, generator=gen
        ),
        "trellis.down.mul1": torch.randint(
            0, 256, (experts * units * fc1_unit_bytes,), dtype=torch.uint8, generator=gen
        ),
        "shared.trellis.gate.mul1": torch.randint(
            0, 256, (units * fc1_unit_bytes,), dtype=torch.uint8, generator=gen
        ),
        "shared.trellis.up.mul1": torch.randint(
            0, 256, (units * fc1_unit_bytes,), dtype=torch.uint8, generator=gen
        ),
        "shared.trellis.down.mul1": torch.randint(
            0, 256, (units * fc1_unit_bytes,), dtype=torch.uint8, generator=gen
        ),
    }
    k3_tensors = {
        "trellis.gate.mul1": torch.randint(
            0, 256, (experts * units * fc2_unit_bytes,), dtype=torch.uint8, generator=gen
        ),
        "trellis.up.mul1": torch.randint(
            0, 256, (experts * units * fc2_unit_bytes,), dtype=torch.uint8, generator=gen
        ),
        "trellis.down.mul1": torch.randint(
            0, 256, (experts * units * fc2_unit_bytes,), dtype=torch.uint8, generator=gen
        ),
        "shared.trellis.gate.mul1": torch.randint(
            0, 256, (units * fc2_unit_bytes,), dtype=torch.uint8, generator=gen
        ),
        "shared.trellis.up.mul1": torch.randint(
            0, 256, (units * fc2_unit_bytes,), dtype=torch.uint8, generator=gen
        ),
        "shared.trellis.down.mul1": torch.randint(
            0, 256, (units * fc2_unit_bytes,), dtype=torch.uint8, generator=gen
        ),
    }
    wf_meta = {
        "format": "exlr8-v2",
        "codebook": "mul1 0x83dcd12d",
        "gate_up_order": "grouped",
        "down_order": "item128",
    }
    k2_path = root / "experts" / "exlr8-layer-003.k2.safetensors"
    k3_path = root / "experts" / "exlr8-layer-003.k3.safetensors"
    _write_safetensors(k2_path, k2_tensors, metadata=wf_meta)
    _write_safetensors(k3_path, k3_tensors, metadata=wf_meta)

    def build_index_tables(path: pathlib.Path, unit_bytes: int) -> tuple[torch.Tensor, torch.Tensor]:
        sf = _SafeFile(path)
        routed_idx = torch.empty((experts, 3, units, 2), dtype=torch.int64)
        shared_idx = torch.empty((1, 3, units, 2), dtype=torch.int64)
        for p_idx, proj in enumerate(("gate", "up", "down")):
            r_start = sf.start + int(sf.header[f"trellis.{proj}.mul1"]["data_offsets"][0])
            for e in range(experts):
                for u in range(units):
                    routed_idx[e, p_idx, u, 0] = r_start + (e * units + u) * unit_bytes
                    routed_idx[e, p_idx, u, 1] = unit_bytes
            s_start = sf.start + int(sf.header[f"shared.trellis.{proj}.mul1"]["data_offsets"][0])
            for u in range(units):
                shared_idx[0, p_idx, u, 0] = s_start + u * unit_bytes
                shared_idx[0, p_idx, u, 1] = unit_bytes
        return routed_idx, shared_idx

    k2_idx, sh_k2_idx = build_index_tables(k2_path, fc1_unit_bytes)
    k3_idx, sh_k3_idx = build_index_tables(k3_path, fc2_unit_bytes)

    signs_in = (torch.randint(0, 2, (hidden,), generator=gen) * 2 - 1).to(torch.float16)
    signs_out = (torch.randint(0, 2, (hidden,), generator=gen) * 2 - 1).to(torch.float16)

    index_tensors: dict[str, torch.Tensor] = {
        "signs.in": signs_in,
        "signs.out": signs_out,
        "k2.index": k2_idx,
        "k3.index": k3_idx,
        "shared.k2.index": sh_k2_idx,
        "shared.k3.index": sh_k3_idx,
    }
    for bits in (2, 3):
        index_tensors[f"k{bits}.gate.su_block"] = torch.randn(
            (experts, hidden // 128), generator=gen
        ).half()
        index_tensors[f"k{bits}.up.su_block"] = torch.randn(
            (experts, hidden // 128), generator=gen
        ).half()
        index_tensors[f"k{bits}.down.sv_block"] = torch.randn(
            (experts, hidden // 128), generator=gen
        ).half()
        index_tensors[f"k{bits}.gate.svh"] = torch.randn(
            (experts, inter), generator=gen
        ).half()
        index_tensors[f"k{bits}.up.svh"] = torch.randn(
            (experts, inter), generator=gen
        ).half()
        index_tensors[f"k{bits}.down.suh"] = torch.randn(
            (experts, inter), generator=gen
        ).half()
        index_tensors[f"shared.k{bits}.gate.su_block"] = torch.randn(
            (1, hidden // 128), generator=gen
        ).half()
        index_tensors[f"shared.k{bits}.up.su_block"] = torch.randn(
            (1, hidden // 128), generator=gen
        ).half()
        index_tensors[f"shared.k{bits}.down.sv_block"] = torch.randn(
            (1, hidden // 128), generator=gen
        ).half()
        index_tensors[f"shared.k{bits}.gate.svh"] = torch.randn(
            (1, inter), generator=gen
        ).half()
        index_tensors[f"shared.k{bits}.up.svh"] = torch.randn(
            (1, inter), generator=gen
        ).half()
        index_tensors[f"shared.k{bits}.down.suh"] = torch.randn(
            (1, inter), generator=gen
        ).half()

    index_path = root / "experts" / "exlr8-layer-003.index.safetensors"
    _write_safetensors(
        index_path,
        index_tensors,
        metadata={
            "format": "exlr8-v2",
            "hidden_size": str(hidden),
            "moe_intermediate_size": str(inter),
            "n_routed_experts": str(experts),
        },
        dtype_overrides={
            "k2.index": "U64",
            "k3.index": "U64",
            "shared.k2.index": "U64",
            "shared.k3.index": "U64",
        },
    )

    # Write synthetic dense layer & vocab files to verify dense/vocab decoders.
    o_proj_bf16 = torch.randn((hidden, hidden), generator=gen, dtype=torch.bfloat16)
    norm_bf16 = torch.ones((hidden,), dtype=torch.bfloat16)
    _write_safetensors(
        root / "dense" / "exlr8-dense-003.safetensors",
        {
            "self_attn.o_proj.k4.record": torch.tensor([6, hidden, hidden, 16, 0], dtype=torch.int64),
            "self_attn.o_proj.k4.bf16": o_proj_bf16,
            "input_layernorm.weight": norm_bf16,
        },
        metadata={"tensor_prefix": "model.layers."},
    )
    embed_bf16 = torch.randn((32, hidden), generator=gen, dtype=torch.bfloat16)
    _write_safetensors(
        root / "dense" / "exlr8-vocab.safetensors",
        {
            "embed_tokens.record": torch.tensor([6, 32, hidden, 16, 0], dtype=torch.int64),
            "embed_tokens.bf16": embed_bf16,
            "norm.weight": norm_bf16,
        },
    )

    # Reference full routed expert weights [out, in] in float32 via upstream unit formulas.
    ref: dict[str, torch.Tensor] = {}
    for proj in ("gate", "up"):
        raw = k2_tensors[f"trellis.{proj}.mul1"].view(experts, units, fc1_unit_bytes)
        su_full = signs_in.float().unsqueeze(0) * index_tensors[
            f"k2.{proj}.su_block"
        ].float().repeat_interleave(128, dim=1)
        svh = index_tensors[f"k2.{proj}.svh"]
        mats = []
        for e in range(experts):
            cols = []
            for u in range(units):
                tiles = (
                    _decode_tiles(raw[e, u].view(-1, 32 * fc1_bits), fc1_bits, "mul1")
                    .view(hidden // 16, 8, 16, 16)
                    .permute(0, 2, 1, 3)
                    .reshape(hidden, 128)
                )
                cols.append(
                    _reconstruct_trellis(
                        tiles, su_full[e].half(), svh[e, 128 * u : 128 * (u + 1)]
                    )
                )
            mats.append(torch.cat(cols, dim=1).T)  # [inter, hidden]
        ref[proj] = torch.stack(mats, dim=0)

    down_raw = k3_tensors["trellis.down.mul1"].view(experts, units, fc2_unit_bytes)
    down_sv_full = signs_out.float().unsqueeze(0) * index_tensors[
        "k3.down.sv_block"
    ].float().repeat_interleave(128, dim=1)
    down_suh = index_tensors["k3.down.suh"]
    down_mats = []
    for e in range(experts):
        rows = []
        for u in range(units):
            tiles = (
                _decode_tiles(down_raw[e, u].view(-1, 32 * fc2_bits), fc2_bits, "mul1")
                .view(hidden // 128, 8, 8, 16, 16)
                .permute(1, 3, 0, 2, 4)
                .reshape(128, hidden)
            )
            rows.append(
                _reconstruct_trellis(
                    tiles, down_suh[e, 128 * u : 128 * (u + 1)], down_sv_full[e].half()
                )
            )
        down_mats.append(torch.cat(rows, dim=0).T)  # [hidden, inter]
    ref["down"] = torch.stack(down_mats, dim=0)
    ref["o_proj"] = o_proj_bf16
    ref["embed_tokens"] = embed_bf16
    return ref


def test_exlr8_v2_round_trip_and_numerical_equivalence(tmp_path: pathlib.Path) -> None:
    ref = _build_synthetic_exlr8_repo(tmp_path)
    manifest = read_exlr8_manifest(tmp_path)
    assert manifest.name == "bit322"
    widths = manifest.layers[3]
    assert (widths.fc1_bits, widths.fc2_bits) == (2, 3)
    assert (widths.shared_fc1_bits, widths.shared_fc2_bits) == (2, 3)

    # Reconstruct across TP2 shards (4 slots = 128 intermediate channels per rank) and verify bit-exact match.
    reconstructed_gate = []
    reconstructed_up = []
    reconstructed_down = []
    for first_slot in (0, 4):
        layer = read_exlr8_layer(
            tmp_path, manifest, 3, first_slot=first_slot, slot_count=4
        )
        source, weights = trellis_from_exlr8(layer)
        plan = fused_moe.plan_weights(
            source=source,
            activation=fused_moe.ActivationSpec(
                mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16
            ),
            geometry=fused_moe.MoEGeometry(
                num_experts=4, hidden_size=128, intermediate_size=128
            ),
        )
        assert plan._impl.trellis_bits == 2
        assert plan._impl.fc2_trellis_bits == 3
        assert plan._impl.trellis_codebook == "mul1_e4m3"

        w13, w2 = assemble_projection_uniform_slots(
            weights.codes,
            num_experts=4,
            hidden_size=128,
            fc1_bits=2,
            fc2_bits=3,
            device="cpu",
        )
        gate_suh, up_suh = _effective_input_scales(
            weights.input_scales,
            source.config.scale.input_scales,
            num_experts=4,
            hidden_size=128,
            device=torch.device("cpu"),
        )
        inter = _effective_intermediate_scales(
            weights.intermediate_scales,
            source.config.scale.intermediate_scales,
            num_experts=4,
            intermediate_size=128,
            device=torch.device("cpu"),
        )
        down_svh = _effective_output_scales(
            weights.output_scales,
            source.config.scale.output_scales,
            num_experts=4,
            hidden_size=128,
            device=torch.device("cpu"),
        )

        shard_gate = []
        shard_up = []
        shard_down = []
        for e in range(4):
            g_tiles = (
                _decode_tiles(
                    w13[0, e].contiguous().view(torch.uint8).view(-1, 64), 2, "mul1"
                )
                .view(128 // 16, 8, 16, 16)
                .permute(0, 2, 1, 3)
                .reshape(128, 128)
            )
            shard_gate.append(
                _reconstruct_trellis(g_tiles, gate_suh[e], inter[e, 0]).T
            )
            u_tiles = (
                _decode_tiles(
                    w13[1, e].contiguous().view(torch.uint8).view(-1, 64), 2, "mul1"
                )
                .view(128 // 16, 8, 16, 16)
                .permute(0, 2, 1, 3)
                .reshape(128, 128)
            )
            shard_up.append(_reconstruct_trellis(u_tiles, up_suh[e], inter[e, 1]).T)
            d_tiles = (
                _decode_tiles(
                    w2[e].contiguous().view(torch.uint8).view(-1, 96), 3, "mul1"
                )
                .view(8, 128 // 16, 16, 16)
                .permute(0, 2, 1, 3)
                .reshape(128, 128)
            )
            shard_down.append(
                _reconstruct_trellis(d_tiles, inter[e, 2], down_svh[e]).T
            )
        reconstructed_gate.append(torch.stack(shard_gate, dim=0))
        reconstructed_up.append(torch.stack(shard_up, dim=0))
        reconstructed_down.append(torch.stack(shard_down, dim=0))

    assert torch.equal(torch.cat(reconstructed_gate, dim=1), ref["gate"])
    assert torch.equal(torch.cat(reconstructed_up, dim=1), ref["up"])
    assert torch.equal(torch.cat(reconstructed_down, dim=2), ref["down"])

    shared = decode_exlr8_shared_expert(tmp_path, manifest, 3, dtype=torch.float32)
    assert shared["gate_proj.weight"].shape == (256, 128)
    assert shared["up_proj.weight"].shape == (256, 128)
    assert shared["down_proj.weight"].shape == (128, 256)
    assert all(torch.isfinite(t).all() for t in shared.values())

    dense = load_exlr8_dense_layer(tmp_path, 3, manifest=manifest)
    assert torch.equal(dense["model.layers.3.self_attn.o_proj.weight"], ref["o_proj"])
    assert "model.layers.3.input_layernorm.weight" in dense

    vocab = load_exlr8_vocab(tmp_path)
    assert torch.equal(vocab["model.embed_tokens.weight"], ref["embed_tokens"])
    assert "model.norm.weight" in vocab


def test_trellis_dynamic_dual_input_eligibility_and_tuning_policy() -> None:
    from b12x.moe.fused_moe._preparation import _trellis_dynamic_eligible
    from b12x.moe.fused_moe._tuning import (
        MoeDecodeConfig,
        MoeDecodeQuery,
        TUNING,
        _default_config,
    )
    from b12x.preparation import DeviceIdentity, FrozenMapping

    exl3_source, _ = trellis_from_exl3(
        _layer(first=0, slots=16, experts=8, bits=3, per_expert=False, hadamard=False)
    )
    exl3_plan = fused_moe.plan_weights(
        source=exl3_source,
        activation=fused_moe.ActivationSpec(
            mode="a8",
            nonlinearity="silu",
            io_dtype=torch.bfloat16,
            rotation_dtype=torch.float16,
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=8, hidden_size=512, intermediate_size=512
        ),
    )._impl

    assert _trellis_dynamic_eligible(
        exl3_plan,
        deterministic_output=False,
        output_layout="tokens",
        prequantized_input=False,
    )
    assert not _trellis_dynamic_eligible(
        exl3_plan,
        deterministic_output=True,
        output_layout="tokens",
        prequantized_input=False,
    )
    assert not _trellis_dynamic_eligible(
        exl3_plan,
        deterministic_output=False,
        output_layout="routes",
        prequantized_input=False,
    )

    per_expert_source, _ = trellis_from_exl3(
        _layer(first=0, slots=16, experts=8, bits=3, per_expert=True, hadamard=False)
    )
    per_expert_plan = fused_moe.plan_weights(
        source=per_expert_source,
        activation=fused_moe.ActivationSpec(
            mode="a8",
            nonlinearity="silu",
            io_dtype=torch.bfloat16,
            rotation_dtype=torch.float16,
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=8, hidden_size=512, intermediate_size=512
        ),
    )._impl
    assert not _trellis_dynamic_eligible(
        per_expert_plan,
        deterministic_output=False,
        output_layout="tokens",
        prequantized_input=False,
    )

    dev = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 0),
        sm_count=188,
        product_name="test-sm120",
    )

    def _query(num_tokens: int, *, eligible: bool) -> MoeDecodeQuery:
        return MoeDecodeQuery(
            quant_mode="multi",
            quant_modes=("w4a16", "w4a8_mx"),
            source_format="b12x_trellis",
            activation="silu",
            io_dtype="bfloat16",
            num_experts=256,
            hidden_size=6144,
            intermediate_size=512,
            top_k=8,
            num_tokens=num_tokens,
            routed_rows=num_tokens * 8,
            route_num_experts=None,
            route_logits_dtype=None,
            apply_router_weight_on_input=False,
            collect_activation_amax=False,
            deterministic_output=False,
            swiglu_limit=None,
            swiglu_alpha=None,
            swiglu_beta=None,
            w13_layout="w13",
            weight_layouts=("trellis_t256",),
            w4a16_weight_layout=None,
            w4a16_scale_format=None,
            w4a16_block_size_m=None,
            fast_math=True,
            numerical_recipe=None,
            controls=FrozenMapping(),
            trellis_dynamic_eligible=eligible,
        )

    assert _default_config(_query(1, eligible=True), dev).backend == "micro"
    assert _default_config(_query(3, eligible=True), dev).backend == "micro"
    for tokens, expected_tile in ((4, 16), (10, 16), (40, 16), (256, 16), (512, 64)):
        cfg = _default_config(_query(tokens, eligible=True), dev)
        assert cfg.backend == "dynamic"
        assert cfg.dynamic_tile_m == expected_tile
        assert cfg.dynamic_route_mode == "grouped"

    dyn_cfg = MoeDecodeConfig(
        "dynamic", "internal", None, dynamic_tile_m=16, dynamic_route_mode="grouped"
    )
    assert (
        TUNING.materialize(_query(40, eligible=True), dev, dyn_cfg.to_dict()).backend
        == "dynamic"
    )
    with pytest.raises(ValueError, match="trellis dynamic MoE"):
        TUNING.materialize(_query(40, eligible=False), dev, dyn_cfg.to_dict())
