"""Capture-safe broadcast-scale Hadamard rotation kernels for dynamic W4A8 trellis MoE.

For full-rotation EXL3/trellis models with broadcast input (`gate_suh`, `up_suh`)
and output (`down_svh`) scale vectors across experts:
- ``TrellisBroadcastDualInputQuantKernel`` transforms each BF16 token row into
  two MXFP8-quantized, K32-permuted input planes (gate in rows ``0..M-1``, up in
  rows ``M..2M-1``) using ``H128(fp16(x) * suh)``.
- ``TrellisBroadcastOutputHadamardKernel`` applies the linear broadcast output
  rotation ``BF16(H128(y) * down_svh)`` in-place after FC2 token reduction.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cutlass_dsl import Float32, Int32, Int64, Uint8, Uint32

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, run_compiled
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.intrinsics.constants import FLOAT8_E4M3_MAX
from b12x._lib.intrinsics.conversion import (
    cvt_f32x4_to_e4m3x4,
    pow2_ceil_ue8m0,
    ue8m0_to_output_scale,
)
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import get_ptr_as_int64, st_global_u32
from b12x._lib.intrinsics.packed import pack_f32x2_to_bfloat2
from b12x._lib.program_cache import program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr
from b12x.moe._shared.kernels.w4a8_trellis_decode import _w4a8_had128_quad


class TrellisBroadcastDualInputQuantKernel:
    """Compute H128(fp16(a) * gate_suh) and H128(fp16(a) * up_suh) -> MXFP8 K32-permuted."""

    def __init__(self, hidden_size: int):
        if hidden_size <= 0 or hidden_size % 128 != 0:
            raise ValueError(f"hidden_size must be a positive multiple of 128, got {hidden_size}")
        self.k = int(hidden_size)
        self.k128_tiles = self.k // 128
        self.k32_blocks = self.k // 32
        self.words_per_row = self.k // 4

    @cute.jit
    def __call__(
        self,
        a_ptr: cute.Pointer,
        gate_suh_ptr: cute.Pointer,
        up_suh_ptr: cute.Pointer,
        packed_a_ptr: cute.Pointer,
        scale_a_ptr: cute.Pointer,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        layout = cute.make_layout((Int64(1) << Int64(50),))
        a_input = cute.make_tensor(a_ptr, layout)
        gate_suh = cute.make_tensor(gate_suh_ptr, cute.make_layout((self.k,)))
        up_suh = cute.make_tensor(up_suh_ptr, cute.make_layout((self.k,)))
        packed_a_u32 = cute.make_tensor(packed_a_ptr, layout)
        scale_a = cute.make_tensor(scale_a_ptr, layout)
        self.kernel(
            a_input,
            gate_suh,
            up_suh,
            packed_a_u32,
            scale_a,
            num_tokens,
        ).launch(
            grid=(num_tokens, Int32(self.k128_tiles), Int32(1)),
            block=[32, 1, 1],
            stream=stream,
        )

    @cute.jit
    def _quant_and_store_k128(
        self,
        v0: Float32,
        v1: Float32,
        v2: Float32,
        v3: Float32,
        row_idx: Int32,
        blk128: Int32,
        lane: Int32,
        smem_f32: cute.Tensor,
        packed_a_u32: cute.Tensor,
        scale_a: cute.Tensor,
    ):
        smem_f32[lane * Int32(4) + Int32(0)] = v0
        smem_f32[lane * Int32(4) + Int32(1)] = v1
        smem_f32[lane * Int32(4) + Int32(2)] = v2
        smem_f32[lane * Int32(4) + Int32(3)] = v3
        cute.arch.sync_warp()

        blk_max = fmax_f32(
            fmax_f32(fabs_f32(v0), fabs_f32(v1)),
            fmax_f32(fabs_f32(v2), fabs_f32(v3)),
        )
        for shift in cutlass.range_constexpr(3):
            peer = Float32(cute.arch.shuffle_sync_bfly(blk_max, offset=1 << shift))
            blk_max = fmax_f32(blk_max, peer)

        _, scale_byte = pow2_ceil_ue8m0(
            blk_max * Float32(1.0 / FLOAT8_E4M3_MAX)
        )
        inv_scale = ue8m0_to_output_scale(scale_byte)

        block = lane >> Int32(3)
        w = lane & Int32(7)
        # Closed-form _W4A8_TRELLIS_A_K32_PERM for word w in 0..7:
        #   w=0:(0,1,8,9), 1:(4,5,12,13), 2:(2,3,10,11), 3:(6,7,14,15),
        #   4:(20,21,28,29), 5:(16,17,24,25), 6:(22,23,30,31), 7:(18,19,26,27)
        w_hi = w >> Int32(2)
        base0 = (
            (block << Int32(5))
            + (w_hi << Int32(4))
            + (((w & Int32(1)) ^ w_hi) << Int32(2))
            + (((w >> Int32(1)) & Int32(1)) << Int32(1))
        )
        p0 = smem_f32[base0]
        p1 = smem_f32[base0 + Int32(1)]
        p2 = smem_f32[base0 + Int32(8)]
        p3 = smem_f32[base0 + Int32(9)]
        qword = cvt_f32x4_to_e4m3x4(
            p0 * inv_scale,
            p1 * inv_scale,
            p2 * inv_scale,
            p3 * inv_scale,
        )
        dst_word = (
            Int64(row_idx) * Int64(self.words_per_row)
            + Int64(blk128 * Int32(32) + lane)
        )
        packed_a_u32[dst_word] = qword
        if w == Int32(0):
            dst_sf = (
                Int64(row_idx) * Int64(self.k32_blocks)
                + Int64(blk128 * Int32(4) + block)
            )
            scale_a[dst_sf] = Uint8(scale_byte & Uint32(0xFF))
        cute.arch.sync_warp()

    @cute.kernel
    def kernel(
        self,
        a_input: cute.Tensor,
        gate_suh: cute.Tensor,
        up_suh: cute.Tensor,
        packed_a_u32: cute.Tensor,
        scale_a: cute.Tensor,
        num_tokens: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()
        lane = Int32(tidx)
        t = Int32(bidx)
        blk128 = Int32(bidy)

        smem_ptr = cute.arch.alloc_smem(Float32, 128)
        smem_f32 = cute.make_tensor(smem_ptr, cute.make_layout(128))

        col0 = blk128 * Int32(128) + lane * Int32(4)
        x_base = Int64(t) * Int64(self.k) + Int64(col0)
        x0 = Float32(cutlass.Float16(Float32(a_input[x_base + Int64(0)])))
        x1 = Float32(cutlass.Float16(Float32(a_input[x_base + Int64(1)])))
        x2 = Float32(cutlass.Float16(Float32(a_input[x_base + Int64(2)])))
        x3 = Float32(cutlass.Float16(Float32(a_input[x_base + Int64(3)])))

        sg0 = Float32(gate_suh[col0 + Int32(0)])
        sg1 = Float32(gate_suh[col0 + Int32(1)])
        sg2 = Float32(gate_suh[col0 + Int32(2)])
        sg3 = Float32(gate_suh[col0 + Int32(3)])
        su0 = Float32(up_suh[col0 + Int32(0)])
        su1 = Float32(up_suh[col0 + Int32(1)])
        su2 = Float32(up_suh[col0 + Int32(2)])
        su3 = Float32(up_suh[col0 + Int32(3)])

        g0 = Float32(cutlass.Float16(x0 * sg0))
        g1 = Float32(cutlass.Float16(x1 * sg1))
        g2 = Float32(cutlass.Float16(x2 * sg2))
        g3 = Float32(cutlass.Float16(x3 * sg3))
        u0 = Float32(cutlass.Float16(x0 * su0))
        u1 = Float32(cutlass.Float16(x1 * su1))
        u2 = Float32(cutlass.Float16(x2 * su2))
        u3 = Float32(cutlass.Float16(x3 * su3))

        gh0, gh1, gh2, gh3 = _w4a8_had128_quad(g0, g1, g2, g3, lane)
        uh0, uh1, uh2, uh3 = _w4a8_had128_quad(u0, u1, u2, u3, lane)

        self._quant_and_store_k128(
            gh0, gh1, gh2, gh3, t, blk128, lane, smem_f32, packed_a_u32, scale_a
        )
        self._quant_and_store_k128(
            uh0,
            uh1,
            uh2,
            uh3,
            num_tokens + t,
            blk128,
            lane,
            smem_f32,
            packed_a_u32,
            scale_a,
        )


class TrellisBroadcastOutputHadamardKernel:
    """In-place BF16(H128(output) * down_svh) over [M, K]."""

    def __init__(self, hidden_size: int):
        if hidden_size <= 0 or hidden_size % 128 != 0:
            raise ValueError(f"hidden_size must be a positive multiple of 128, got {hidden_size}")
        self.k = int(hidden_size)
        self.k128_tiles = self.k // 128

    @cute.jit
    def __call__(
        self,
        output_ptr: cute.Pointer,
        down_svh_ptr: cute.Pointer,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        output = cute.make_tensor(
            output_ptr, cute.make_layout((Int64(1) << Int64(50),))
        )
        down_svh = cute.make_tensor(down_svh_ptr, cute.make_layout((self.k,)))
        self.kernel(output, down_svh).launch(
            grid=(num_tokens, Int32(self.k128_tiles), Int32(1)),
            block=[32, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        output: cute.Tensor,
        down_svh: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()
        lane = Int32(tidx)
        t = Int32(bidx)
        blk128 = Int32(bidy)

        col0 = blk128 * Int32(128) + lane * Int32(4)
        out_base = Int64(t) * Int64(self.k) + Int64(col0)
        v0 = Float32(output[out_base + Int64(0)])
        v1 = Float32(output[out_base + Int64(1)])
        v2 = Float32(output[out_base + Int64(2)])
        v3 = Float32(output[out_base + Int64(3)])
        h0, h1, h2, h3 = _w4a8_had128_quad(v0, v1, v2, v3, lane)
        h0 = h0 * Float32(down_svh[col0 + Int32(0)])
        h1 = h1 * Float32(down_svh[col0 + Int32(1)])
        h2 = h2 * Float32(down_svh[col0 + Int32(2)])
        h3 = h3 * Float32(down_svh[col0 + Int32(3)])
        st_global_u32(
            get_ptr_as_int64(output, out_base),
            pack_f32x2_to_bfloat2(h0, h1),
        )
        st_global_u32(
            get_ptr_as_int64(output, out_base + Int64(2)),
            pack_f32x2_to_bfloat2(h2, h3),
        )


@program_cache
def compile_trellis_dual_input_quant(device_index: int, hidden_size: int):
    kernel = TrellisBroadcastDualInputQuantKernel(hidden_size)
    key = (int(hidden_size),)
    with torch.cuda.device(device_index):
        raise_if_kernel_resolution_frozen(
            "cute.compile",
            target=kernel,
            cache_key=(device_index, int(hidden_size)),
        )

        def dummy(dtype, align=16):
            return make_ptr(dtype, align, cute.AddressSpace.gmem, assumed_align=align)

        raw = b12x_compile(
            kernel,
            dummy(cutlass.BFloat16),
            dummy(cutlass.Float16),
            dummy(cutlass.Float16),
            dummy(cutlass.Uint32),
            dummy(cutlass.Uint8),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "moe.w4a8.trellis_dual_input_quant",
                1,
                key,
            ),
        )

    def run(a, gate_suh, up_suh, packed_a_flat, scale_flat, m):
        with torch.cuda.device(device_index):
            run_compiled(
                raw,
                (
                    make_ptr(
                        cutlass.BFloat16,
                        a.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    make_ptr(
                        cutlass.Float16,
                        gate_suh.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    make_ptr(
                        cutlass.Float16,
                        up_suh.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    make_ptr(
                        cutlass.Uint32,
                        packed_a_flat.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    make_ptr(
                        cutlass.Uint8,
                        scale_flat.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    Int32(m),
                    current_cuda_stream(),
                ),
            )

    return attach_programs(run, raw)


@program_cache
def compile_trellis_output_hadamard(device_index: int, hidden_size: int):
    kernel = TrellisBroadcastOutputHadamardKernel(hidden_size)
    key = (int(hidden_size),)
    with torch.cuda.device(device_index):
        raise_if_kernel_resolution_frozen(
            "cute.compile",
            target=kernel,
            cache_key=(device_index, int(hidden_size)),
        )

        def dummy(dtype, align=16):
            return make_ptr(dtype, align, cute.AddressSpace.gmem, assumed_align=align)

        raw = b12x_compile(
            kernel,
            dummy(cutlass.BFloat16),
            dummy(cutlass.Float16),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "moe.w4a8.trellis_output_hadamard",
                1,
                key,
            ),
        )

    def run(output, down_svh, m):
        with torch.cuda.device(device_index):
            run_compiled(
                raw,
                (
                    make_ptr(
                        cutlass.BFloat16,
                        output.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    make_ptr(
                        cutlass.Float16,
                        down_svh.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    Int32(m),
                    current_cuda_stream(),
                ),
            )

    return attach_programs(run, raw)


@torch.library.custom_op(
    "b12x::trellis_dual_input_quant",
    mutates_args=("packed_a_flat", "scale_flat"),
)
def _trellis_dual_input_quant_op(
    a: torch.Tensor,
    gate_suh: torch.Tensor,
    up_suh: torch.Tensor,
    packed_a_flat: torch.Tensor,
    scale_flat: torch.Tensor,
    m: int,
    k: int,
) -> None:
    compiled = compile_trellis_dual_input_quant(a.device.index, int(k))
    compiled(a, gate_suh, up_suh, packed_a_flat, scale_flat, int(m))


@_trellis_dual_input_quant_op.register_fake
def _trellis_dual_input_quant_fake(
    a: torch.Tensor,
    gate_suh: torch.Tensor,
    up_suh: torch.Tensor,
    packed_a_flat: torch.Tensor,
    scale_flat: torch.Tensor,
    m: int,
    k: int,
) -> None:
    return None


@torch.library.custom_op(
    "b12x::trellis_output_hadamard_svh",
    mutates_args=("output",),
)
def _trellis_output_hadamard_svh_op(
    output: torch.Tensor,
    down_svh: torch.Tensor,
    m: int,
    k: int,
) -> None:
    compiled = compile_trellis_output_hadamard(output.device.index, int(k))
    compiled(output, down_svh, int(m))


@_trellis_output_hadamard_svh_op.register_fake
def _trellis_output_hadamard_svh_fake(
    output: torch.Tensor,
    down_svh: torch.Tensor,
    m: int,
    k: int,
) -> None:
    return None


def launch_trellis_dual_input_quant(
    a: torch.Tensor,
    gate_suh: torch.Tensor,
    up_suh: torch.Tensor,
    packed_a_flat: torch.Tensor,
    scale_flat: torch.Tensor,
    m: int,
    k: int,
) -> None:
    _trellis_dual_input_quant_op(a, gate_suh, up_suh, packed_a_flat, scale_flat, int(m), int(k))


def launch_trellis_output_hadamard_svh(
    output: torch.Tensor,
    down_svh: torch.Tensor,
    m: int,
    k: int,
) -> None:
    _trellis_output_hadamard_svh_op(output, down_svh, int(m), int(k))


__all__ = [
    "TrellisBroadcastDualInputQuantKernel",
    "TrellisBroadcastOutputHadamardKernel",
    "compile_trellis_dual_input_quant",
    "compile_trellis_output_hadamard",
    "launch_trellis_dual_input_quant",
    "launch_trellis_output_hadamard_svh",
]
