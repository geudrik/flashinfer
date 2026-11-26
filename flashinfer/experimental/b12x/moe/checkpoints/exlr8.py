"""Normalize ``exlr8`` (v2/v4) width-profiled MoE layers into ``b12x_trellis``.

``exlr8`` checkpoints (such as ``kindlingai/glm-5.3-exlr8-k2-k3-k4``) store
routed and shared experts in 128-channel intermediate *units* (4 canonical
32-channel slots) across per-width files (``exlr8-layer-LLL.k{2,3,4}.safetensors``)
indexed by ``exlr8-layer-LLL.index.safetensors`` and selected at load time by a
width-profile manifest (``manifests/exlr8-manifest-<profile>.json``).

Only this adapter interprets ``exlr8`` unit indexing, ``gate_up_order=grouped``
and ``down_order=item128`` tile layouts, and 128-block input/output scale
expansion. Preparation and execution consume ordinary ``TrellisSource`` and
``TrellisWeights`` contracts without container-specific branches.
"""

from __future__ import annotations

import json
import math
import pathlib
import re
import struct
from dataclasses import dataclass

import torch

from b12x.moe._shared.trellis_codebooks import (
    MCG,
    MCG_MULTIPLIER,
    MUL1_E4M3,
    MUL1_MULTIPLIER,
)
from b12x.moe.fused_moe.config import TrellisConfig
from b12x.moe.fused_moe.source import TrellisExtent, TrellisSource
from b12x.moe.fused_moe.weights import ScaleFactors, TrellisWeights

EXLR8_V2_FORMAT = "exlr8-v2"
EXLR8_V4_FORMAT = "exlr8-v4"
EXLR8_MANIFEST_FORMATS = frozenset({"exlr8-v2-manifest", "exlr8-v4-manifest"})
SLOT_CHANNELS = 32
UNIT_CHANNELS = 128
SLOTS_PER_UNIT = UNIT_CHANNELS // SLOT_CHANNELS

_PROJS = ("gate", "up", "down")
_DEFAULT_GLM53_META = {
    "hidden_size": 6144,
    "moe_intermediate_size": 2048,
    "n_routed_experts": 256,
    "num_hidden_layers": 78,
    "first_moe_layer": 3,
    "tensor_prefix": "model.layers.",
}
_CODEBOOK_CANONICAL = {
    "mcg": MCG,
    "mul1": MUL1_E4M3,
}
_CODEBOOK_MULTIPLIERS = {
    "mcg": f"{MCG_MULTIPLIER:#010x}",
    "mul1": f"{MUL1_MULTIPLIER:#010x}",
}
_SAFE_DTYPES = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "U64": torch.int64,
}
_DENSE_TRELLIS = 1
_DENSE_INT4 = 2
_DENSE_MXFP8 = 3
_DENSE_FP8_BLOCK = 4
_DENSE_FP8_ROW = 5
_DENSE_BF16 = 6
_DENSE_FP32 = 7
_DENSE_FP8_B32 = 8
_DENSE_ROWS = 9
_DENSE_SIDE_IN = 2
_DENSE_DATA = {
    _DENSE_TRELLIS: ("trellis", "suh", "svh"),
    _DENSE_INT4: ("q4", "s4"),
    _DENSE_MXFP8: ("fp8", "e8m0"),
    _DENSE_FP8_BLOCK: ("fp8", "scale"),
    _DENSE_FP8_ROW: ("fp8", "scale"),
    _DENSE_BF16: ("bf16",),
    _DENSE_FP32: ("fp32",),
    _DENSE_FP8_B32: ("fp8", "e8m0"),
    _DENSE_ROWS: ("rows", "svh", "suh"),
}
_C_MUL1 = 0.00676727294921875
_D_MUL1 = -10.3828125


class _SafeFile:
    """Minimal safetensors header and byte-range reader supporting U64 views."""

    def __init__(self, path: pathlib.Path) -> None:
        self.path = pathlib.Path(path)
        with self.path.open("rb") as handle:
            header_len = struct.unpack("<Q", handle.read(8))[0]
            header = json.loads(handle.read(header_len))
        self.meta: dict[str, str] = header.pop("__metadata__", None) or {}
        self.header: dict[str, dict] = header
        self.start = 8 + header_len

    def names(self) -> list[str]:
        return [key for key in self.header if not key.startswith("__pad.")]

    def read_range(self, offset: int, length: int) -> torch.Tensor:
        with self.path.open("rb") as handle:
            handle.seek(offset)
            data = handle.read(length)
        if len(data) != length:
            raise OSError(f"{self.path}: short read at offset {offset}")
        return torch.frombuffer(bytearray(data), dtype=torch.uint8)

    def get(self, name: str) -> torch.Tensor:
        info = self.header[name]
        begin, end = info["data_offsets"]
        raw = self.read_range(self.start + int(begin), int(end) - int(begin))
        return raw.view(_SAFE_DTYPES[info["dtype"]]).reshape(tuple(info["shape"]))


def _uniform_width(spec: object, *, where: str) -> int:
    """Extract a uniform integer bitrate in {2, 3, 4, 5} from a manifest entry."""
    values: set[object] = set()

    def collect(item: object) -> None:
        if isinstance(item, list):
            for sub in item:
                collect(sub)
        else:
            values.add(item)

    collect(spec)
    if len(values) != 1:
        raise ValueError(
            f"{where} uses mixed widths {sorted(map(str, values))}; "
            "projection-uniform preparation requires a single K per projection"
        )
    value = next(iter(values))
    if isinstance(value, bool) or not isinstance(value, int) or value not in (2, 3, 4, 5):
        raise ValueError(
            f"{where} width {value!r} must be an integer trellis width in 2..5"
        )
    return int(value)


@dataclass(frozen=True)
class Exlr8LayerWidths:
    """Per-layer routed and shared expert trellis bitrates from an exlr8 manifest."""

    layer_index: int
    fc1_bits: int
    fc2_bits: int
    shared_fc1_bits: int | None
    shared_fc2_bits: int | None


@dataclass(frozen=True)
class Exlr8Manifest:
    """Parsed projection-uniform width profile for an exlr8 checkpoint."""

    format: str
    name: str
    version: str | None
    set_id: str | None
    layers: dict[int, Exlr8LayerWidths]
    dense_widths: dict[int, dict[str, int | float]]

    @staticmethod
    def from_dict(data: dict) -> "Exlr8Manifest":
        if not isinstance(data, dict):
            raise ValueError("exlr8 manifest must be a JSON object")
        fmt = data.get("format")
        if fmt not in EXLR8_MANIFEST_FORMATS:
            raise ValueError(
                f"exlr8 manifest format must be in {sorted(EXLR8_MANIFEST_FORMATS)}, "
                f"got {fmt!r}"
            )
        name = str(data.get("name") or "")
        if not name:
            raise ValueError("exlr8 manifest must declare a non-empty name")
        raw_layers = data.get("layers")
        if not isinstance(raw_layers, dict) or not raw_layers:
            raise ValueError("exlr8 manifest must declare a non-empty layers mapping")
        layers: dict[int, Exlr8LayerWidths] = {}
        for key, entry in raw_layers.items():
            if not isinstance(key, str) or not key.isdigit():
                raise ValueError(f"exlr8 layer key must be a decimal string, got {key!r}")
            if not isinstance(entry, dict):
                raise ValueError(f"exlr8 layer {key} entry must be a JSON object")
            layer_idx = int(key)
            gate_bits = _uniform_width(entry.get("gate"), where=f"layer {layer_idx} gate")
            up_bits = _uniform_width(entry.get("up"), where=f"layer {layer_idx} up")
            if gate_bits != up_bits:
                raise ValueError(
                    f"layer {layer_idx} gate (K{gate_bits}) and up (K{up_bits}) "
                    "must share one FC1 width"
                )
            down_bits = _uniform_width(entry.get("down"), where=f"layer {layer_idx} down")
            shared_fc1 = shared_fc2 = None
            shared = entry.get("shared")
            if isinstance(shared, dict):
                sg = _uniform_width(
                    shared.get("gate"), where=f"layer {layer_idx} shared.gate"
                )
                su = _uniform_width(
                    shared.get("up"), where=f"layer {layer_idx} shared.up"
                )
                if sg != su:
                    raise ValueError(
                        f"layer {layer_idx} shared.gate (K{sg}) and shared.up (K{su}) "
                        "must share one width"
                    )
                shared_fc1 = sg
                shared_fc2 = _uniform_width(
                    shared.get("down"), where=f"layer {layer_idx} shared.down"
                )
            layers[layer_idx] = Exlr8LayerWidths(
                layer_index=layer_idx,
                fc1_bits=gate_bits,
                fc2_bits=down_bits,
                shared_fc1_bits=shared_fc1,
                shared_fc2_bits=shared_fc2,
            )
        dense_raw = data.get("dense") or {}
        dense_widths: dict[int, dict[str, int | float]] = {}
        if isinstance(dense_raw, dict):
            for key, mapping in dense_raw.items():
                if isinstance(key, str) and key.isdigit() and isinstance(mapping, dict):
                    dense_widths[int(key)] = dict(mapping)
        return Exlr8Manifest(
            format=str(fmt),
            name=name,
            version=None if data.get("version") is None else str(data["version"]),
            set_id=None if data.get("set_id") is None else str(data["set_id"]),
            layers=layers,
            dense_widths=dense_widths,
        )


@dataclass(frozen=True)
class Exlr8Layer:
    """One MoE layer's rank-local canonical codes and FP16 scale vectors."""

    manifest: Exlr8Manifest
    layer_index: int
    codebook: str
    num_experts: int
    hidden_size: int
    global_intermediate_size: int
    first_slot: int
    slot_count: int
    fc1_bits: int
    fc2_bits: int
    codes: torch.Tensor
    rotations: torch.Tensor
    gate_suh: torch.Tensor
    up_suh: torch.Tensor
    down_svh: torch.Tensor

    @property
    def local_intermediate_size(self) -> int:
        return self.slot_count * SLOT_CHANNELS


def resolve_exlr8_manifest_path(
    root: str | pathlib.Path, profile: str | pathlib.Path | None = None
) -> pathlib.Path:
    """Resolve an exlr8 manifest JSON path by profile name or explicit path."""
    root_path = pathlib.Path(root)
    if profile is not None:
        candidate = pathlib.Path(profile)
        if candidate.is_file():
            return candidate
        name = str(profile)
        if not name.endswith(".json"):
            if not name.startswith("exlr8-manifest-"):
                name = f"exlr8-manifest-{name}"
            name = f"{name}.json"
        in_manifests = root_path / "manifests" / name
        if in_manifests.is_file():
            return in_manifests
        in_root = root_path / name
        if in_root.is_file():
            return in_root
        raise FileNotFoundError(
            f"could not locate exlr8 manifest {profile!r} under {root_path}"
        )
    manifests_dir = root_path / "manifests"
    if not manifests_dir.is_dir():
        raise FileNotFoundError(f"{root_path} has no manifests/ directory")
    candidates = sorted(manifests_dir.glob("exlr8-manifest-*.json"))
    if not candidates:
        raise FileNotFoundError(f"no exlr8-manifest-*.json files in {manifests_dir}")
    # Prefer bit322 or bit300 when no explicit profile is supplied.
    by_name = {path.stem.removeprefix("exlr8-manifest-"): path for path in candidates}
    for preferred in ("bit322", "bit300"):
        if preferred in by_name:
            return by_name[preferred]
    return candidates[len(candidates) // 2]


def read_exlr8_manifest(
    root: str | pathlib.Path, profile: str | pathlib.Path | None = None
) -> Exlr8Manifest:
    path = resolve_exlr8_manifest_path(root, profile)
    return Exlr8Manifest.from_dict(json.loads(path.read_text()))


def _file_codebook(safe_file: _SafeFile) -> str:
    found: set[str] = set()
    for name in safe_file.names():
        parts = name.removeprefix("shared.").split(".")
        if len(parts) >= 2 and parts[0] == "trellis" and parts[1] in _PROJS:
            found.add(parts[2] if len(parts) > 2 else "mcg")
    if len(found) != 1:
        raise ValueError(
            f"{safe_file.path}: expected one trellis codebook, found {sorted(found)}"
        )
    raw_cb = next(iter(found))
    if raw_cb not in _CODEBOOK_CANONICAL:
        raise ValueError(
            f"{safe_file.path}: unsupported exlr8 trellis codebook {raw_cb!r}; "
            f"supported: {sorted(_CODEBOOK_CANONICAL)}"
        )
    meta_cb = safe_file.meta.get("codebook")
    if meta_cb is not None or raw_cb != "mcg":
        text = (meta_cb or "").strip()
        first = text.replace(",", " ").split()[0] if text else ""
        expected_mul = _CODEBOOK_MULTIPLIERS[raw_cb]
        if first != raw_cb or expected_mul.lower() not in text.lower():
            raise ValueError(
                f"{safe_file.path}: codebook metadata {meta_cb!r} does not match "
                f"{raw_cb} ({expected_mul})"
            )
    return raw_cb


def _gather_projection_units(
    safe_file: _SafeFile,
    *,
    tensor_name: str,
    offsets: torch.Tensor,
    unit_bytes: int,
) -> torch.Tensor:
    """Read `[E, unit_count, unit_bytes]` uint8 bytes from one trellis tensor."""
    if tensor_name not in safe_file.header:
        raise ValueError(f"{safe_file.path}: missing tensor {tensor_name!r}")
    data_begin, data_end = (
        safe_file.start + int(v) for v in safe_file.header[tensor_name]["data_offsets"]
    )
    offs = offsets[:, :, 0].to(torch.int64)
    lens = offsets[:, :, 1].to(torch.int64)
    if bool(torch.any(lens != unit_bytes)):
        raise ValueError(
            f"{safe_file.path}: {tensor_name} unit length mismatch (expected {unit_bytes})"
        )
    min_off = int(offs.min().item())
    max_end = int((offs + lens).max().item())
    if min_off < data_begin or max_end > data_end:
        raise ValueError(
            f"{safe_file.path}: {tensor_name} unit range [{min_off}, {max_end}) "
            f"lies outside [{data_begin}, {data_end})"
        )
    span = safe_file.read_range(min_off, max_end - min_off)
    num_experts, unit_count = int(offs.shape[0]), int(offs.shape[1])
    out = torch.empty(
        (num_experts, unit_count, unit_bytes), dtype=torch.uint8, device="cpu"
    )
    for expert in range(num_experts):
        for unit in range(unit_count):
            rel = int(offs[expert, unit].item()) - min_off
            out[expert, unit].copy_(span[rel : rel + unit_bytes])
    return out


def read_exlr8_layer(
    root: str | pathlib.Path,
    manifest: Exlr8Manifest,
    layer_index: int,
    *,
    first_slot: int,
    slot_count: int,
) -> Exlr8Layer:
    """Load one TP slot extent of an exlr8 MoE layer as canonical CPU tensors."""
    root_path = pathlib.Path(root)
    if layer_index not in manifest.layers:
        raise ValueError(f"exlr8 manifest {manifest.name!r} has no layer {layer_index}")
    widths = manifest.layers[layer_index]
    base = root_path / "experts" / f"exlr8-layer-{int(layer_index):03d}"
    index_file = _SafeFile(base.with_name(base.name + ".index.safetensors"))
    fmt = index_file.meta.get("format")
    if fmt not in (EXLR8_V2_FORMAT, EXLR8_V4_FORMAT):
        raise ValueError(f"{index_file.path}: unsupported format {fmt!r}")
    meta = {k: index_file.meta.get(k, v) for k, v in _DEFAULT_GLM53_META.items()}
    hidden_size = int(meta["hidden_size"])
    intermediate_size = int(meta["moe_intermediate_size"])
    num_experts = int(meta["n_routed_experts"])
    if hidden_size % 128 != 0 or intermediate_size % UNIT_CHANNELS != 0:
        raise ValueError(
            f"exlr8 geometry H={hidden_size}, I={intermediate_size} must be "
            "multiples of 128"
        )
    total_slots = intermediate_size // SLOT_CHANNELS
    if (
        first_slot < 0
        or slot_count <= 0
        or first_slot + slot_count > total_slots
        or first_slot % SLOTS_PER_UNIT != 0
        or slot_count % SLOTS_PER_UNIT != 0
    ):
        raise ValueError(
            f"exlr8 extent [{first_slot}, {first_slot + slot_count}) must align to "
            f"{SLOTS_PER_UNIT} slots (128 channels) within {total_slots} slots"
        )
    first_unit = first_slot // SLOTS_PER_UNIT
    unit_count = slot_count // SLOTS_PER_UNIT
    local_inter = slot_count * SLOT_CHANNELS
    chan_slice = slice(first_unit * UNIT_CHANNELS, (first_unit + unit_count) * UNIT_CHANNELS)

    fc1_bits = widths.fc1_bits
    fc2_bits = widths.fc2_bits
    files_by_bits: dict[int, tuple[_SafeFile, str]] = {}
    for bits in sorted({fc1_bits, fc2_bits}):
        wf = _SafeFile(base.with_name(f"{base.name}.k{bits}.safetensors"))
        if wf.meta.get("format") not in (EXLR8_V2_FORMAT, EXLR8_V4_FORMAT):
            raise ValueError(f"{wf.path}: unsupported format {wf.meta.get('format')!r}")
        if wf.meta.get("gate_up_order", "grouped") != "grouped" or (
            wf.meta.get("down_order", "item128") != "item128"
        ):
            raise ValueError(f"{wf.path}: unexpected tile order metadata")
        files_by_bits[bits] = (wf, _file_codebook(wf))

    fc1_file, fc1_cb = files_by_bits[fc1_bits]
    fc2_file, fc2_cb = files_by_bits[fc2_bits]
    if fc1_cb != fc2_cb:
        raise ValueError(
            f"layer {layer_index} mixes codebooks across FC1 ({fc1_cb}) and FC2 ({fc2_cb})"
        )
    canonical_codebook = _CODEBOOK_CANONICAL[fc1_cb]
    suffix = "" if fc1_cb == "mcg" else f".{fc1_cb}"

    signs_in = index_file.get("signs.in").to(torch.float32)
    signs_out = index_file.get("signs.out").to(torch.float32)
    fc1_index = index_file.get(f"k{fc1_bits}.index")
    fc2_index = (
        fc1_index if fc2_bits == fc1_bits else index_file.get(f"k{fc2_bits}.index")
    )

    gate_su_block = index_file.get(f"k{fc1_bits}.gate.su_block").to(torch.float32)
    up_su_block = index_file.get(f"k{fc1_bits}.up.su_block").to(torch.float32)
    down_sv_block = index_file.get(f"k{fc2_bits}.down.sv_block").to(torch.float32)
    gate_suh = (
        (signs_in.unsqueeze(0) * gate_su_block.repeat_interleave(128, dim=1))
        .to(torch.float16)
        .contiguous()
    )
    up_suh = (
        (signs_in.unsqueeze(0) * up_su_block.repeat_interleave(128, dim=1))
        .to(torch.float16)
        .contiguous()
    )
    down_svh = (
        (signs_out.unsqueeze(0) * down_sv_block.repeat_interleave(128, dim=1))
        .to(torch.float16)
        .contiguous()
    )

    gate_svh = index_file.get(f"k{fc1_bits}.gate.svh")[:, chan_slice].contiguous()
    up_svh = index_file.get(f"k{fc1_bits}.up.svh")[:, chan_slice].contiguous()
    down_suh = index_file.get(f"k{fc2_bits}.down.suh")[:, chan_slice].contiguous()
    # Match Exl3Layer.rotations shape [slot_count, num_experts, 3, 32] fp16.
    rotations = (
        torch.stack((gate_svh, up_svh, down_suh), dim=1)
        .reshape(num_experts, 3, slot_count, SLOT_CHANNELS)
        .permute(2, 0, 1, 3)
        .contiguous()
    )
    assert local_inter == slot_count * SLOT_CHANNELS

    hidden_tiles = hidden_size // 16
    fc1_unit_bytes = 16 * fc1_bits * hidden_size
    fc2_unit_bytes = 16 * fc2_bits * hidden_size
    fc1_slot_bytes = hidden_tiles * 64 * fc1_bits
    fc2_slot_bytes = hidden_tiles * 64 * fc2_bits
    expert_stride = 2 * fc1_slot_bytes + fc2_slot_bytes

    gate_raw = _gather_projection_units(
        fc1_file,
        tensor_name=f"trellis.gate{suffix}",
        offsets=fc1_index[:, 0, first_unit : first_unit + unit_count],
        unit_bytes=fc1_unit_bytes,
    )
    up_raw = _gather_projection_units(
        fc1_file,
        tensor_name=f"trellis.up{suffix}",
        offsets=fc1_index[:, 1, first_unit : first_unit + unit_count],
        unit_bytes=fc1_unit_bytes,
    )
    down_raw = _gather_projection_units(
        fc2_file,
        tensor_name=f"trellis.down{suffix}",
        offsets=fc2_index[:, 2, first_unit : first_unit + unit_count],
        unit_bytes=fc2_unit_bytes,
    )

    # gate/up unit u: [H/16, 8, 32*K] -> [4_slots, 2_planes, H/16, 32*K]
    gate_slots = (
        gate_raw.reshape(
            num_experts, unit_count, hidden_tiles, SLOTS_PER_UNIT, 2, 32 * fc1_bits
        )
        .permute(1, 3, 0, 4, 2, 5)
        .reshape(slot_count, num_experts, fc1_slot_bytes)
    )
    up_slots = (
        up_raw.reshape(
            num_experts, unit_count, hidden_tiles, SLOTS_PER_UNIT, 2, 32 * fc1_bits
        )
        .permute(1, 3, 0, 4, 2, 5)
        .reshape(slot_count, num_experts, fc1_slot_bytes)
    )
    # down unit u: [H/128, 8_r, 8_c, 32*K] -> [4_slots, 2_planes, H/16, 32*K]
    down_slots = (
        down_raw.reshape(
            num_experts,
            unit_count,
            hidden_size // 128,
            SLOTS_PER_UNIT,
            2,
            8,
            32 * fc2_bits,
        )
        .permute(1, 3, 0, 4, 2, 5, 6)
        .reshape(slot_count, num_experts, fc2_slot_bytes)
    )
    codes = (
        torch.cat((gate_slots, up_slots, down_slots), dim=2)
        .reshape(slot_count, num_experts * expert_stride)
        .contiguous()
    )

    return Exlr8Layer(
        manifest=manifest,
        layer_index=layer_index,
        codebook=canonical_codebook,
        num_experts=num_experts,
        hidden_size=hidden_size,
        global_intermediate_size=intermediate_size,
        first_slot=first_slot,
        slot_count=slot_count,
        fc1_bits=fc1_bits,
        fc2_bits=fc2_bits,
        codes=codes,
        rotations=rotations,
        gate_suh=gate_suh,
        up_suh=up_suh,
        down_svh=down_svh,
    )


def trellis_from_exlr8(layer: Exlr8Layer) -> tuple[TrellisSource, TrellisWeights]:
    """Convert a CPU ``Exlr8Layer`` extent into ``(TrellisSource, TrellisWeights)``."""
    if not isinstance(layer, Exlr8Layer):
        raise TypeError("layer must be an Exlr8Layer")
    experts = layer.num_experts
    local = layer.local_intermediate_size
    dual_width = layer.fc1_bits != layer.fc2_bits
    rate_granularity = "per_expert_projection" if dual_width else "uniform"
    config = TrellisConfig.from_dict(
        {
            "version": 2,
            "codebook": layer.codebook,
            "rate": {"granularity": rate_granularity},
            "scale": {
                "input_scales": {"vectors": "per_expert", "gains": "none"},
                "intermediate_scales": {"vectors": "per_expert", "gains": "none"},
                "output_scales": {"vectors": "per_expert", "gains": "none"},
            },
            "transform": {
                "projection": {"kind": "scaled_hadamard", "block_size": 128},
                "expert": {"kind": "none"},
            },
        }
    )
    if dual_width:
        rate = (
            torch.tensor(
                [[layer.fc1_bits * 17, layer.fc1_bits * 17, layer.fc2_bits * 17]],
                dtype=torch.uint8,
            )
            .expand(experts, 3)
            .contiguous()
        )
    else:
        rate = torch.tensor([layer.fc1_bits * 17], dtype=torch.uint8)
    return (
        TrellisSource(
            config=config,
            uniform_bits=layer.fc1_bits,
            fc2_uniform_bits=layer.fc2_bits if dual_width else None,
            extent=TrellisExtent(
                global_intermediate_size=layer.global_intermediate_size,
                first_slot=layer.first_slot,
                slot_count=layer.slot_count,
            ),
        ),
        TrellisWeights(
            codes=layer.codes,
            rate=rate,
            input_scales=ScaleFactors(
                torch.stack((layer.gate_suh, layer.up_suh), dim=-2).contiguous()
            ),
            intermediate_scales=ScaleFactors(
                layer.rotations.permute(1, 2, 0, 3)
                .reshape(experts, 3, local)
                .contiguous()
            ),
            output_scales=ScaleFactors(layer.down_svh.contiguous()),
            expert_sign_patterns=None,
        ),
    )


def _hadamard(size: int = 128, device: torch.device | str = "cpu") -> torch.Tensor:
    mat = torch.ones((1, 1), dtype=torch.float32, device=device)
    while mat.shape[0] < size:
        mat = torch.cat(
            (torch.cat((mat, mat), dim=1), torch.cat((mat, -mat), dim=1)), dim=0
        )
    return mat * (1.0 / math.sqrt(size))


def _tile_perm() -> torch.Tensor:
    idx = []
    for t in range(32):
        r0 = 2 * (t % 4)
        c0 = t // 4
        for dr, dc in (
            (0, 0),
            (1, 0),
            (8, 0),
            (9, 0),
            (0, 8),
            (1, 8),
            (8, 8),
            (9, 8),
        ):
            idx.append((r0 + dr) * 16 + (c0 + dc))
    return torch.tensor(idx, dtype=torch.long)


def _decode_trellis_states(states: torch.Tensor, cb: str) -> torch.Tensor:
    name = cb.removesuffix("-f16")
    if name == "mcg":
        prod = ((states & 0xFFFF) * MCG_MULTIPLIER) & 0xFFFFFFFF
        masked = (prod & 0x8FFF8FFF) ^ 0x3B603B60
        lo = (((masked & 0xFFFF) ^ 0x8000) - 0x8000).to(torch.int16).view(torch.float16)
        hi = (((masked >> 16) ^ 0x8000) - 0x8000).to(torch.int16).view(torch.float16)
        vals = (lo + hi).float()
    elif name == "mul1":
        prod = ((states & 0xFFFF) * MUL1_MULTIPLIER) & 0xFFFFFFFF
        bsum = sum((prod >> shift) & 0xFF for shift in (0, 8, 16, 24))
        if cb.endswith("-f16"):
            return (bsum - 510).float() * _C_MUL1
        vals = ((1024 + bsum).double() * _C_MUL1 + _D_MUL1).half().float()
    else:
        raise ValueError(f"unsupported dense/shared exlr8 codebook {cb!r}")
    if cb.endswith("-f16"):
        return vals
    return vals.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()


def _decode_tiles(raw: torch.Tensor, bits: int, cb: str) -> torch.Tensor:
    num_tiles = int(raw.shape[0])
    num_words = 16 * bits
    pairs = raw.reshape(num_tiles, num_words, 2).long()
    words = (
        (pairs[..., 0] | (pairs[..., 1] << 8))
        .reshape(num_tiles, num_words // 2, 2)
        .flip(-1)
        .reshape(num_tiles, num_words)
    )
    stream = (
        (words.unsqueeze(-1) >> torch.arange(15, -1, -1, device=raw.device)) & 1
    ).reshape(num_tiles, 16 * num_words)
    ends = (torch.arange(256, device=raw.device) + 1) * bits
    idx = (ends.unsqueeze(1) - 16 + torch.arange(16, device=raw.device)) % stream.shape[1]
    states = (stream[:, idx] << torch.arange(15, -1, -1, device=raw.device)).sum(-1)
    vals = _decode_trellis_states(states, cb)
    out = torch.empty((num_tiles, 256), dtype=torch.float32, device=raw.device)
    out[:, _tile_perm().to(raw.device)] = vals
    return out.view(num_tiles, 16, 16)


def _reconstruct_trellis(
    tiles: torch.Tensor, suh: torch.Tensor, svh: torch.Tensor
) -> torch.Tensor:
    rows, cols = int(tiles.shape[0]), int(tiles.shape[1])
    had = _hadamard(128, tiles.device)
    x = (had @ tiles.view(-1, 128, cols)).view(rows, cols) * suh.float().unsqueeze(1)
    return (x.view(rows, -1, 128) @ had).view(rows, cols) * svh.float().unsqueeze(0)


def decode_exlr8_shared_expert(
    root: str | pathlib.Path,
    manifest: Exlr8Manifest,
    layer_index: int,
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    """Decode a layer's shared expert `(gate_proj, up_proj, down_proj)` into `[out, in]` weights."""
    root_path = pathlib.Path(root)
    widths = manifest.layers[layer_index]
    if widths.shared_fc1_bits is None or widths.shared_fc2_bits is None:
        raise ValueError(f"exlr8 layer {layer_index} manifest declares no shared expert")
    base = root_path / "experts" / f"exlr8-layer-{int(layer_index):03d}"
    index_file = _SafeFile(base.with_name(base.name + ".index.safetensors"))
    meta = {k: index_file.meta.get(k, v) for k, v in _DEFAULT_GLM53_META.items()}
    hidden = int(meta["hidden_size"])
    units = int(meta["moe_intermediate_size"]) // UNIT_CHANNELS
    signs_in = index_file.get("signs.in").to(device=device, dtype=torch.float32)
    signs_out = index_file.get("signs.out").to(device=device, dtype=torch.float32)

    out: dict[str, torch.Tensor] = {}
    for proj_idx, proj in enumerate(_PROJS):
        bits = widths.shared_fc2_bits if proj == "down" else widths.shared_fc1_bits
        assert bits is not None
        wf = _SafeFile(base.with_name(f"{base.name}.k{bits}.safetensors"))
        cb = _file_codebook(wf)
        suffix = "" if cb == "mcg" else f".{cb}"
        prefix = f"shared.k{bits}."
        idx_table = index_file.get(prefix + "index")[0, proj_idx]
        tname = f"shared.trellis.{proj}{suffix}"
        parts = []
        for unit in range(units):
            off, length = int(idx_table[unit, 0]), int(idx_table[unit, 1])
            raw = wf.read_range(off, length).to(device=device)
            chan_slice = slice(128 * unit, 128 * (unit + 1))
            if proj == "down":
                tiles = (
                    _decode_tiles(raw.view(-1, 32 * bits), bits, cb)
                    .view(hidden // 128, 8, 8, 16, 16)
                    .permute(1, 3, 0, 2, 4)
                    .reshape(128, hidden)
                )
                chan = index_file.get(prefix + "down.suh")[0, chan_slice].to(device=device)
                block = (
                    index_file.get(prefix + "down.sv_block")[0]
                    .to(device=device, dtype=torch.float32)
                    .repeat_interleave(128)
                )
                parts.append(_reconstruct_trellis(tiles, chan, signs_out * block))
            else:
                tiles = (
                    _decode_tiles(raw.view(-1, 32 * bits), bits, cb)
                    .view(hidden // 16, 8, 16, 16)
                    .permute(0, 2, 1, 3)
                    .reshape(hidden, 128)
                )
                chan = index_file.get(prefix + f"{proj}.svh")[0, chan_slice].to(
                    device=device
                )
                block = (
                    index_file.get(prefix + f"{proj}.su_block")[0]
                    .to(device=device, dtype=torch.float32)
                    .repeat_interleave(128)
                )
                parts.append(_reconstruct_trellis(tiles, signs_in * block, chan))
        full = torch.cat(parts, dim=0 if proj == "down" else 1).T.to(dtype=dtype)
        out[f"{proj}_proj.weight"] = full.contiguous()
    return out


def _e8m0_to_f32(scales: torch.Tensor) -> torch.Tensor:
    exp = scales.view(torch.uint8).to(torch.int32) - 127
    return torch.ldexp(torch.ones_like(exp, dtype=torch.float32), exp)


def _decode_dense_matrix(
    rec: torch.Tensor,
    tensors: dict[str, torch.Tensor],
    *,
    cb: str,
    device: torch.device | str,
) -> torch.Tensor:
    fmt, out_dim, in_dim, bits_raw, side = (int(x) for x in rec[:5])
    bits = bits_raw if bits_raw >= 0 else -bits_raw // 2
    t = {k: v.to(device=device) for k, v in tensors.items()}
    if fmt == _DENSE_ROWS:
        weight = torch.empty((out_dim, in_dim), dtype=torch.float32, device=device)
        perm = _tile_perm().to(device=device)
        had = _hadamard(128, device=device)
        suh = t["suh"].float().unsqueeze(0)
        svh = t["svh"].float().unsqueeze(1)
        for row0 in range(0, out_dim, 4096):
            rows = t["rows"][row0 : row0 + 4096]
            num_tiles = int(rows.shape[0]) * in_dim // 256
            decoded = _decode_trellis_states(
                _ring_states_from_rows(rows.reshape(num_tiles, 32 * bits), bits),
                cb,
            )[:, perm]
            weight[row0 : row0 + rows.shape[0]] = (
                (decoded.reshape(-1, 128) @ had).view(-1, in_dim)
                * suh
                * svh[row0 : row0 + rows.shape[0]]
            )
        return weight
    if fmt == _DENSE_TRELLIS:
        ent = t["trellis"]
        if side == _DENSE_SIDE_IN:
            tiles = torch.cat(
                [
                    _decode_tiles(ent[g].view(-1, 32 * bits), bits, cb)
                    .view(out_dim // 128, 8, 8, 16, 16)
                    .permute(1, 3, 0, 2, 4)
                    .reshape(128, out_dim)
                    for g in range(int(ent.shape[0]))
                ],
                dim=0,
            )
        else:
            tiles = torch.cat(
                [
                    _decode_tiles(ent[g].view(-1, 32 * bits), bits, cb)
                    .view(in_dim // 16, 8, 16, 16)
                    .permute(0, 2, 1, 3)
                    .reshape(in_dim, 128)
                    for g in range(int(ent.shape[0]))
                ],
                dim=1,
            )
        return _reconstruct_trellis(tiles, t["suh"], t["svh"]).T
    if fmt == _DENSE_INT4:
        q4, s4 = t["q4"], t["s4"]
        if side == _DENSE_SIDE_IN:
            q4 = q4.transpose(0, 1).reshape(out_dim, -1)
            s4 = s4.transpose(0, 1).reshape(out_dim, -1)
        nibbles = (
            torch.stack(((q4 & 15).int() - 8, (q4 >> 4).int() - 8), dim=-1)
            .reshape(out_dim, in_dim)
            .float()
        )
        return nibbles * s4.float().repeat_interleave(32, dim=1)
    if fmt == _DENSE_MXFP8:
        return t["fp8"].view(torch.float8_e4m3fn).float() * _e8m0_to_f32(
            t["e8m0"]
        ).repeat_interleave(32, dim=1)
    if fmt == _DENSE_FP8_B32:
        q, s = t["fp8"], t["e8m0"]
        if side == _DENSE_SIDE_IN:
            q = q.permute(1, 0, 2).reshape(q.shape[1], -1)
            s = s.permute(1, 0, 2).reshape(s.shape[1], -1)
        return (
            q.view(torch.float8_e4m3fn).float()
            * _e8m0_to_f32(s)
            .repeat_interleave(32, dim=0)[:out_dim]
            .repeat_interleave(32, dim=1)[:, :in_dim]
        )
    if fmt == _DENSE_FP8_BLOCK:
        return (
            t["fp8"].view(torch.float8_e4m3fn).float()
            * t["scale"]
            .repeat_interleave(128, dim=0)[:out_dim]
            .repeat_interleave(128, dim=1)[:, :in_dim]
        )
    if fmt == _DENSE_FP8_ROW:
        return t["fp8"].view(torch.float8_e4m3fn).float() * t["scale"].unsqueeze(1)
    return t["bf16" if fmt == _DENSE_BF16 else "fp32"].float()


def _ring_states_from_rows(raw: torch.Tensor, bits: int) -> torch.Tensor:
    num_tiles = int(raw.shape[0])
    num_words = 16 * bits
    pairs = raw.reshape(num_tiles, num_words, 2).long()
    words = (
        (pairs[..., 0] | (pairs[..., 1] << 8))
        .reshape(num_tiles, num_words // 2, 2)
        .flip(-1)
        .reshape(num_tiles, num_words)
    )
    stream = (
        (words.unsqueeze(-1) >> torch.arange(15, -1, -1, device=raw.device)) & 1
    ).reshape(num_tiles, 16 * num_words)
    ends = (torch.arange(256, device=raw.device) + 1) * bits
    idx = (ends.unsqueeze(1) - 16 + torch.arange(16, device=raw.device)) % stream.shape[1]
    return (stream[:, idx] << torch.arange(15, -1, -1, device=raw.device)).sum(-1)


def _load_dense_safetensors(
    safe_file: _SafeFile,
    prefix_fn,
    *,
    dtype: torch.dtype,
    device: torch.device | str,
    widths: dict[str, int | float] | None = None,
) -> dict[str, torch.Tensor]:
    names = set(safe_file.names())
    stored: dict[str, dict[str | None, str]] = {}
    for name in names:
        if not name.endswith(".record"):
            continue
        base = name[: -len(".record")]
        mat, _, wtag = base.rpartition(".")
        if mat and re.fullmatch(r"k\d+(p5)?", wtag) and f"{mat}.record" not in names:
            stored.setdefault(mat, {})[wtag] = base
        else:
            stored[base] = {None: base}
    widths = widths or {}
    owned: set[str] = set()
    chosen: dict[str, tuple[str, str, dict[str, str]]] = {}

    def resolve_tensors(base: str) -> tuple[str, dict[str, str]]:
        fmt = int(safe_file.get(base + ".record")[0])
        codes_tag = "rows" if fmt == _DENSE_ROWS else "trellis"
        found = [
            n[len(f"{base}.{codes_tag}.") :]
            for n in names
            if n.startswith(f"{base}.{codes_tag}.")
        ]
        cb = found[0] if found else "mcg"
        mapping = {
            suffix: f"{base}.{suffix}.{cb}"
            if suffix == codes_tag and found
            else f"{base}.{suffix}"
            for suffix in _DENSE_DATA[fmt]
        }
        return cb, mapping

    for mat, options in stored.items():
        for base in options.values():
            _, mapping = resolve_tensors(base)
            owned.update((base + ".record", base + ".checksum", *mapping.values()))
        if None in options:
            base = options[None]
        else:
            picked = widths[mat]
            wtag = f"k{int(picked)}" + ("p5" if picked != int(picked) else "")
            base = options[wtag]
        cb, mapping = resolve_tensors(base)
        chosen[mat] = (base, cb, mapping)

    out: dict[str, torch.Tensor] = {}
    for mat, (base, cb, mapping) in chosen.items():
        rec = safe_file.get(base + ".record")
        fmt = int(rec[0])
        tensors = {suffix: safe_file.get(tname) for suffix, tname in mapping.items()}
        if fmt == _DENSE_BF16 and dtype == torch.bfloat16:
            out[prefix_fn(mat) + ".weight"] = tensors["bf16"].to(device=device).contiguous()
        else:
            out[prefix_fn(mat) + ".weight"] = (
                _decode_dense_matrix(rec, tensors, cb=cb, device=device)
                .to(dtype=dtype)
                .contiguous()
            )
    for name in safe_file.names():
        if name not in owned:
            out[prefix_fn(name)] = safe_file.get(name).to(device=device).contiguous()
    return out


def load_exlr8_dense_layer(
    root: str | pathlib.Path,
    layer_index: int,
    *,
    manifest: Exlr8Manifest | None = None,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    """Decode `dense/exlr8-dense-LLL.safetensors` into HF-named tensors for layer `L`."""
    root_path = pathlib.Path(root)
    sf = _SafeFile(root_path / "dense" / f"exlr8-dense-{int(layer_index):03d}.safetensors")
    prefix = sf.meta.get("hf_prefix") or (
        f"{sf.meta.get('tensor_prefix', _DEFAULT_GLM53_META['tensor_prefix'])}{int(layer_index)}."
    )
    widths = None if manifest is None else manifest.dense_widths.get(int(layer_index))
    return _load_dense_safetensors(
        sf, lambda name: prefix + name, dtype=dtype, device=device, widths=widths
    )


def load_exlr8_vocab(
    root: str | pathlib.Path,
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    """Decode `dense/exlr8-vocab.safetensors` (`embed_tokens`, `lm_head`, `norm`)."""
    root_path = pathlib.Path(root)
    sf = _SafeFile(root_path / "dense" / "exlr8-vocab.safetensors")
    names = {
        "embed_tokens": "model.embed_tokens",
        "lm_head": "lm_head",
        "norm.weight": "model.norm.weight",
    }
    if "hf_names" in sf.meta:
        names = json.loads(sf.meta["hf_names"])
    return _load_dense_safetensors(
        sf, lambda name: names.get(name, name), dtype=dtype, device=device
    )


__all__ = [
    "Exlr8Layer",
    "Exlr8LayerWidths",
    "Exlr8Manifest",
    "decode_exlr8_shared_expert",
    "load_exlr8_dense_layer",
    "load_exlr8_vocab",
    "read_exlr8_layer",
    "read_exlr8_manifest",
    "resolve_exlr8_manifest_path",
    "trellis_from_exlr8",
]
