# Copyright (c) 2022-2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Tensor class with FP8 data"""
from __future__ import annotations
from collections.abc import Iterable
import math
from typing import Optional, Tuple

import torch
import transformer_engine_torch as tex

from transformer_engine_torch import DType as TE_DType
from transformer_engine.common.recipe import MXFP8BlockScaling, Recipe
from ..constants import MXFP8_BLOCK_SCALING_SIZE
from ..utils import devices_match, round_up_to_nearest_multiple

from ._internal.mxfp8_tensor_base import MXFP8TensorBase, _FromMXFP8Func
from .quantized_tensor import QuantizedTensor, Quantizer, _IdentityFunc

from .fp4_impl import quantize_mxfp4, dequantize_mxfp4

aten = torch.ops.aten


class MXFP8Quantizer(Quantizer):
    """Builder class for FP8 tensors with MX block scaling

    High-precision tensors (e.g. in FP32 or BF16) are quantized by
    dividing them into groups of 32 elements, each scaled and cast
    separately using current data.

    """

    dtype: TE_DType

    def __init__(
        self,
        fp8_dtype: TE_DType,
        *,
        rowwise: bool = True,
        columnwise: bool = True,
    ) -> None:
        super().__init__(rowwise=rowwise, columnwise=columnwise)
        self.dtype = fp8_dtype

    """
    def update_quantized(
        self,
        src: torch.Tensor,
        dst: QuantizedTensor,
        *,
        noop_flag: Optional[torch.Tensor] = None,
    ) -> QuantizedTensor:

        assert isinstance(dst, MXFP8Tensor), f"Cannot store quantized MXFP8 in {type(dst)} type."

        # Make sure input is in expected format
        if not devices_match(src.device, dst.device):
            src = src.to(device=dst.device)
        if not src.is_contiguous():
            src = src.contiguous()

        # Launch cast kernel
        tex.quantize(src, self, dst, noop_flag)

        # Update FP8 dtype
        dst._fp8_dtype = self.dtype

        return dst
    """

    def is_quantizable(self, inp: torch.Tensor) -> bool:
        """Returns whether or not given inp can be quantized"""
        if inp.ndim < 2:
            return False
        if inp.shape[-1] % MXFP8_BLOCK_SCALING_SIZE != 0:
            return False
        if math.prod(inp.shape[:-1]) % MXFP8_BLOCK_SCALING_SIZE != 0:
            return False
        return True

    def make_empty(
        self,
        shape: Iterable[int],
        *,
        dtype: torch.dtype = torch.float32,
        device: Optional[torch.device] = None,
        requires_grad: bool = False,
    ) -> MXFP8Tensor:

        # Canonicalize tensor attributes
        if device is None:
            device = torch.device("cuda")

        assert (
            shape[-1] % MXFP8_BLOCK_SCALING_SIZE == 0
            and math.prod(shape[:-1]) % MXFP8_BLOCK_SCALING_SIZE == 0
        ), (
            f"Incorrect shape {shape} for MXFP8. Tensor dims must be divisible by"
            f" {MXFP8_BLOCK_SCALING_SIZE}"
        )

        # Allocate FP8 data
        data = torch.empty(shape, dtype=torch.uint8, device=device)
        scale_inv = torch.zeros(
            round_up_to_nearest_multiple(math.prod(shape[:-1]), 128),
            round_up_to_nearest_multiple(shape[-1] // MXFP8_BLOCK_SCALING_SIZE, 4),
            dtype=torch.uint8,
            device=device,
        )

        # Allocate FP8 data transpose if needed
        columnwise_data = None
        columnwise_scale_inv = None
        if self.columnwise_usage:
            columnwise_data = torch.empty_like(data)
            columnwise_scale_inv = torch.zeros(
                round_up_to_nearest_multiple(math.prod(shape[:-1]) // MXFP8_BLOCK_SCALING_SIZE, 4),
                round_up_to_nearest_multiple(shape[-1], 128),
                dtype=torch.uint8,
                device=device,
            )

        # Construct FP8 tensor
        return MXFP8Tensor(
            shape=shape,
            dtype=dtype,
            fp8_dtype=self.dtype,
            rowwise_data=data,
            rowwise_scale_inv=scale_inv,
            columnwise_data=columnwise_data,
            columnwise_scale_inv=columnwise_scale_inv,
            quantizer=self,
            requires_grad=requires_grad,
        )

    def calibrate(self, tensor: torch.Tensor) -> None:
        # TODO(ksivamani): No calibration needed for mxfp8?
        pass

    def _quantize_impl(
        self,
        src: torch.Tensor,
        dst: "MXFP8Tensor",
        *,
        noop_flag: Optional[torch.Tensor] = None,
    ):
        if noop_flag is not None and bool(noop_flag.item()):
            return dst

        # 转为 float32 计算，减少精度损失
        x = src
        if x.dtype != torch.float32:
            x = x.to(torch.float32)

        # 逻辑上把所有前置维度合并
        original_shape = x.shape
        M = math.prod(original_shape[:-1])
        K = original_shape[-1]
        x_2d = x.reshape(M, K)

        # print("dst._rowwise_data: ", dst._rowwise_data)
        # print("dst._columnwise_data: ", dst._columnwise_data)

        # 分别量化
        if dst._rowwise_data is not None:
            self._quantize_rowwise(x_2d, dst)

        if dst._columnwise_data is not None:
            self._quantize_columnwise(x_2d, dst)

        return dst


    def _quantize_rowwise(self, x_2d: torch.Tensor, dst: "MXFP8Tensor"):
        """
        Rowwise：对 (M,K) 每行沿 K 分 block 量化:
            q_row shape = (M,K)
            scale_row shape = (M, K//block)
        """
        block = MXFP8_BLOCK_SCALING_SIZE
        M, K = x_2d.shape
        assert K % block == 0
        # 调用你已有的 quantize_mxfp4，它内部将 (M,K) → view(-1, block)
        # print("x_2d: ", x_2d)
        q_u8, scale = quantize_mxfp4(x_2d, block_size=block)  # q_u8:(M,K); scale:(M, K//block)
        # print("q_u8: ", q_u8)
        # print("dequant q_u8: ", dequantize_mxfp4(q_u8, scale))
        # 拷贝到目标 buffer（注意 padding）
        assert dst._rowwise_data is not None
        assert dst._rowwise_scale_inv is not None
        dst._rowwise_data.copy_(q_u8.view_as(dst._rowwise_data))
        scale_buf = dst._rowwise_scale_inv
        scale_buf.zero_()
        scale_buf[:M, : K // block].copy_(scale)

    def _quantize_columnwise(self, x_2d: torch.Tensor, dst: "MXFP8Tensor"):
        """
        Columnwise：把原矩阵转置为 (K,M)，沿最后一维 (M) 分 block 量化。
          令 x_t = x_2d^T shape (K,M)
          量化得到：
              q_t:(K,M), scale_t:(K, M//block)
          存储:
              columnwise_data = q_t^T  (形状 (M,K))
              columnwise_scale_inv = scale_t^T  形状 (M//block, K)
        """
        block = MXFP8_BLOCK_SCALING_SIZE
        M, K = x_2d.shape
        assert M % block == 0, (
            f"For columnwise quantization, M={M} must be divisible by block={block}. "
            "如果想支持不能整除，需要在 allocate 及 quant 函数里处理 padding / mask。"
        )

        x_t = x_2d.transpose(0, 1).contiguous()  # (K,M)
        q_t, scale_t = quantize_mxfp4(x_t, block_size=block)  # q_t:(K,M), scale_t:(K, M//block)

        # 写入 buffers
        assert dst._columnwise_data is not None
        assert dst._columnwise_scale_inv is not None

        # 数据：转置回来 (M,K)
        dst._columnwise_data.copy_(q_t.transpose(0, 1).contiguous().view_as(dst._columnwise_data))

        # scale：转置 (M//block, K) 存
        col_scale_buf = dst._columnwise_scale_inv
        col_scale_buf.zero_()
        col_scale_buf[: M // block, : K].copy_(scale_t.transpose(0, 1).contiguous())


    def _do_block_quant(
        self,
        x_2d: torch.Tensor,
        out_uint8: torch.Tensor,
        scale_inv_buf: torch.Tensor,
        *,
        block: int,
        along_last: bool,
    ):
        """
        x_2d: (M, K)
        out_uint8: shape same as x_2d (最终 reshape 回原状)
        scale_inv_buf: [M_pad, K_pad/block]  (rowwise 情况)
        """
        M, K = x_2d.shape
        assert K % block == 0
        x_view = x_2d.view(M, K // block, block)
        max_abs = x_view.abs().amax(dim=-1)  # (M, K//block)
        scale = max_abs / float(self.fp4_range)
        scale = torch.where(scale > 0, scale, torch.full_like(scale, 1.0))  # 避免全零
        scale_inv = 1.0 / (scale + self.eps)

        # 量化
        q = torch.round(x_view * scale_inv.unsqueeze(-1))
        q.clamp_(-self.fp4_range, self.fp4_range)

        # 存储：uint8 的低 4 bit
        q_int = q.to(torch.int32)
        q_u8 = (q_int & 0x0F).to(torch.uint8)
        # 展平 -> (M, K)
        q_u8 = q_u8.view(M, K)
        out_uint8.copy_(q_u8.view_as(out_uint8))

        # scale_inv 存储（与 mxfp8 不同：这里直接存 float32，后续 dequant 用）
        m_pad, n_pad = scale_inv_buf.shape
        scale_inv_buf.zero_()
        scale_inv_buf[: scale_inv.shape[0], : scale_inv.shape[1]].copy_(scale_inv)

    def update_quantized(
        self,
        src: torch.Tensor,
        dst: QuantizedTensor,
        *,
        noop_flag: Optional[torch.Tensor] = None,
    ) -> QuantizedTensor:
        assert isinstance(dst, MXFP8Tensor)
        if not devices_match(src.device, dst.device):
            src = src.to(dst.device)
        if not src.is_contiguous():
            src = src.contiguous()
        self._quantize_impl(src, dst, noop_flag=noop_flag)
        return dst

    def quantize(self, src: torch.Tensor, *, noop_flag: Optional[torch.Tensor] = None, dtype: Optional[torch.dtype] = None,) -> "MXFP8Tensor":
        if not self.is_quantizable(src):
            raise RuntimeError(f"Input shape {src.shape} not quantizable by MXFP8 constraints.")
        dst = self.make_empty(src.shape, dtype=src.dtype, device=src.device, requires_grad=src.requires_grad)
        return self.update_quantized(src, dst, noop_flag=noop_flag)

    '''
    def quantize(
        self,
        tensor: torch.Tensor,
        *,
        out: Optional[QuantizedTensor] = None,
        dtype: Optional[torch.dtype] = None,  # pylint: disable=unused-argument # used by override
    ) -> QuantizedTensor:
        """Quantize tensor"""
        if out is not None:
            return self.update_quantized(tensor, out)
        if (not self.internal) and torch.is_grad_enabled():
            return _QuantizeFunc.apply(tensor, self)
        return _QuantizeFunc.forward(None, tensor, self)
    '''
    def _get_compatible_recipe(self) -> Union[type[Recipe], None]:
        return MXFP8BlockScaling



class MXFP8Tensor(MXFP8TensorBase, QuantizedTensor):
    """Experimental tensor class with FP8 data

    The tensor presents as having a standard, higher-precision dtype,
    but the data itself is (scaled) FP8. For most tensor operations,
    the data will be cast to the nominal dtype before performing the
    operation.

    Parameters
    ----------
    data: torch.Tensor
          Raw FP8 data in a uint8 tensor
    fp8_dtype: transformer_engine_torch.DType, default = kFloat8E4M3
               FP8 format.
    fp8_scale_inv: torch.Tensor
                   Reciprocal of the scaling factor applied when
                   casting to FP8, i.e. the scaling factor that must
                   be applied when casting from FP8 to higher
                   precision. Can be inferred from fp8_meta if
                   provided.
    dtype: torch.dtype, default = torch.float32
           Nominal tensor datatype.

    """

    def __repr__(self, *, tensor_contents=None):
        return f"MXFP8Tensor(fp8_dtype={self._fp8_dtype}, data={self.dequantize(dtype=self.dtype)})"

    # -------------- 解量化内部工具 -------------- #
    def _slice_rowwise_scale(self) -> torch.Tensor:
        block = MXFP8_BLOCK_SCALING_SIZE
        M = math.prod(self.shape[:-1])
        K = self.shape[-1]
        return self._rowwise_scale_inv[:M, : K // block]

    def _slice_columnwise_scale(self) -> torch.Tensor:
        block = MXFP8_BLOCK_SCALING_SIZE
        M = math.prod(self.shape[:-1])
        K = self.shape[-1]
        return self._columnwise_scale_inv[: M // block, :K]

    def _dequantize_rowwise(self, dtype: torch.dtype) -> torch.Tensor:
        if self._rowwise_data is None or self._rowwise_scale_inv is None:
            raise RuntimeError("Rowwise data/scale_inv not present.")
        data_u8 = self._rowwise_data
        scale_inv = self._slice_rowwise_scale()
        return dequantize_mxfp4(data_u8, scale_inv, block_size=MXFP8_BLOCK_SCALING_SIZE, dtype=dtype)

    def _dequantize_columnwise(self, dtype: torch.dtype) -> torch.Tensor:
        """
        与量化时对转置矩阵操作对偶：
          stored q_col = q_t^T
          stored scale_col = scale_t^T
        恢复:
          q_t = q_col^T
          scale_t = scale_col^T
          x_t_fp = dequantize_mxfp4(q_t, scale_t)
          x_fp = x_t_fp^T
        """
        if self._columnwise_data is None or self._columnwise_scale_inv is None:
            raise RuntimeError("Columnwise data/scale_inv not present.")
        block = MXFP8_BLOCK_SCALING_SIZE
        M = math.prod(self.shape[:-1])
        K = self.shape[-1]

        q_col = self._columnwise_data.view(M, K)
        q_t = q_col.transpose(0, 1).contiguous()  # (K,M)

        scale_col = self._slice_columnwise_scale()          # (M//block, K)
        scale_t = scale_col.transpose(0, 1).contiguous()    # (K, M//block)

        x_t_fp = dequantize_mxfp4(q_t, scale_t, block_size=block, dtype=dtype)
        x_fp = x_t_fp.transpose(0, 1).contiguous().view(*self.shape)
        return x_fp

    # -------------- Public API -------------- #
    def dequantize(
        self,
        *,
        dtype: Optional[torch.dtype] = None,
        prefer: str = "auto",   # "auto" | "rowwise" | "columnwise"
    ) -> torch.Tensor:
        if dtype is None:
            dtype = self.dtype
        if prefer not in ("auto", "rowwise", "columnwise"):
            raise ValueError(f"Invalid prefer={prefer}")

        if prefer == "rowwise":
            return self._dequantize_rowwise(dtype)
        if prefer == "columnwise":
            return self._dequantize_columnwise(dtype)

        # auto
        if self._rowwise_data is not None and self._rowwise_scale_inv is not None:
            return self._dequantize_rowwise(dtype)
        if self._columnwise_data is not None and self._columnwise_scale_inv is not None:
            return self._dequantize_columnwise(dtype)
        raise RuntimeError("No quantized data available (both rowwise and columnwise missing).")



    def quantize_(
        self,
        tensor: torch.Tensor,
        *,
        noop_flag: Optional[torch.Tensor] = None,
    ) -> "MXFP8Tensor":
        if isinstance(tensor, QuantizedTensor):
            return self.quantize_(tensor.dequantize())
        self._get_quantizer().update_quantized(tensor, self, noop_flag=noop_flag)
        return self


    def _get_quantizer(self) -> Quantizer:
        """Get builder for quantized tensor

        Quantizer can be used for in-place operations.

        """
        if self._quantizer is not None:
            return self._quantizer
        return MXFP8Quantizer(
            fp8_dtype=self._fp8_dtype,
        )


    def detach(self) -> MXFP8Tensor:
        # pylint: disable=missing-function-docstring
        # TODO(ksivamani): Fix the detach bug
        return MXFP8Tensor.make_like(self)

    def update_usage(
        self,
        rowwise_usage: Optional[bool] = None,
        columnwise_usage: Optional[bool] = None,
    ):
        """
        For MXFP8, columnwise scaled output is only produced by x2
        scaling kernels, so this function only disables usages.
        """

        # Default usage is based on available data
        if rowwise_usage is None:
            rowwise_usage = self._rowwise_data is not None
        if columnwise_usage is None:
            columnwise_usage = self._columnwise_data is not None

        # Update row-scaled data
        if rowwise_usage:
            if self._rowwise_data is None:
                raise RuntimeError(
                    "Requested row-wise usage, but MXFP8Tensor is missing row-scaled FP8 data"
                )
            if self._rowwise_scale_inv is None:
                raise RuntimeError(
                    "Requested row-wise usage, but MXFP8Tensor is missing row-scaled scale-inverses"
                )
        else:
            self._rowwise_data = None
            self._rowwise_scale_inv = None

        # Update column-scaled data
        if columnwise_usage:
            if self._columnwise_data is None:
                raise RuntimeError(
                    "Requested column-wise usage, but MXFP8Tensor is missing column-scaled FP8 data"
                )
            if self._columnwise_scale_inv is None:
                raise RuntimeError(
                    "Requested column-wise usage, "
                    "but MXFP8Tensor is missing column-scaled scale-inverses"
                )
        else:
            self._columnwise_data = None
            self._columnwise_scale_inv = None

    def clone(self) -> MXFP8Tensor:
        # pylint: disable=missing-function-docstring
        assert self._rowwise_data is not None
        rowwise_data = self._rowwise_data.detach().clone()
        columnwise_data = None
        if self._columnwise_data is not None:
            columnwise_data = self._columnwise_data.detach().clone()
        return _IdentityFunc.apply(
            self,
            {
                "rowwise_data": rowwise_data,
                "columnwise_data": columnwise_data,
            },
        )

    def view(self, *shape: Tuple[int]) -> MXFP8Tensor:
        # pylint: disable=missing-function-docstring
        return _ViewFunc.apply(self, shape)

    def reshape(self, *shape: Tuple[int]) -> MXFP8Tensor:
        # pylint: disable=missing-function-docstring
        return _ReshapeFunc.apply(self, shape)

    def contiguous(
        self,
        memory_format: torch.memory_format = torch.contiguous_format,
    ) -> MXFP8Tensor:
        """Returns tensor with data in provided memory format

        Returns `self` if data is already in correct memory format.

        """
        if self._rowwise_data is not None and self._rowwise_data.is_contiguous(
            memory_format=memory_format
        ):
            return self
        if self._columnwise_data is not None and self._columnwise_data.is_contiguous(
            memory_format=memory_format
        ):
            return self
        raise ValueError("MXFP8Tensor does not support different memory formats!")

    def clear(self):
        """Deallocate this tensor's memory. Typically not needed and must be used carefully."""
        self._rowwise_data = torch.Tensor() if self._rowwise_data is not None else None
        self._columnwise_data = torch.Tensor() if self._columnwise_data is not None else None

    @classmethod
    def __torch_dispatch__(cls, func, types, args, kwargs=None):

        # View op
        if func == aten.view.default:
            tensor = args[0]
            data = tensor._rowwise_data
            out_data = data.__torch_dispatch__(
                func,
                types,
                [data] + list(args[1:]),
                kwargs,
            )
            out_shape = out_data.size()
            return MXFP8Tensor(
                shape=out_shape,
                dtype=tensor.dtype,
                rowwise_data=out_data,
                rowwise_scale_inv=tensor._rowwise_scale_inv,
                columnwise_data=tensor._columnwise_data,
                columnwise_scale_inv=tensor._columnwise_scale_inv,
                quantizer=tensor._quantizer,
                requires_grad=False,
                fp8_dtype=tensor._fp8_dtype,
            )

        # Default case
        return super().__torch_dispatch__(func, types, args, kwargs)

    @classmethod
    def _make_in_reduce_ex(
        cls,
        rowwise_data: torch.Tensor,
        rowwise_scale_inv: torch.Tensor,
        columnwise_data: torch.Tensor,
        columnwise_scale_inv: torch.Tensor,
        fp8_dtype: TE_DType,
        dtype: torch.dtype,
        shape: torch.shape,
    ) -> MXFP8Tensor:
        """Build MXFP8Tensor, for use in __reduce__

        __reduce_ex__ assumes object constructor has positional
        arguments.

        """
        return MXFP8Tensor(
            rowwise_data=rowwise_data,
            rowwise_scale_inv=rowwise_scale_inv,
            fp8_dtype=fp8_dtype,
            columnwise_data=columnwise_data,
            columnwise_scale_inv=columnwise_scale_inv,
            dtype=dtype,
            shape=shape,
        )

    def __reduce_ex__(self, protocol: int) -> tuple:
        """Custom pickling"""
        return (
            MXFP8Tensor._make_in_reduce_ex,
            (
                self._rowwise_data,
                self._rowwise_scale_inv,
                self._columnwise_data,
                self._columnwise_scale_inv,
                self._fp8_dtype,
                self.dtype,
                self.shape,
            ),
        )

    def _get_data(self) -> MXFP8Tensor:
        """Get tensor data property"""
        return super().data

    @torch.no_grad()
    def _set_data(self, tensor: torch.Tensor) -> None:
        """Set tensor data property

        Just takes FP8 data if setting from a MXFP8Tensor. Otherwise
        casts to FP8.

        """

        # Tensor device
        new_device = tensor.device if tensor.is_cuda else self.device
        if not devices_match(new_device, tensor.device):
            tensor = tensor.to(device=new_device)

        # Just copy FP8 data if other tensor is MXFP8Tensor
        if isinstance(tensor, MXFP8Tensor):
            if (  # pylint: disable=too-many-boolean-expressions
                self.size() != tensor.size()
                or self.stride() != tensor.stride()
                or self.storage_offset() != tensor.storage_offset()
                or self.dtype != tensor.dtype
                or self.layout != tensor.layout
                or not devices_match(self.device, new_device)
            ):
                dummy_tensor = torch.Tensor._make_wrapper_subclass(
                    MXFP8Tensor,
                    tensor.size(),
                    strides=tensor.stride(),
                    storage_offset=tensor.storage_offset(),
                    dtype=tensor.dtype,
                    layout=tensor.layout,
                    requires_grad=tensor.requires_grad,
                    device=new_device,
                )
                # pylint: disable=unnecessary-dunder-call
                super(MXFP8Tensor, type(self)).data.__set__(self, dummy_tensor)
            self._rowwise_data = tensor._rowwise_data
            self._columnwise_data = tensor._columnwise_data
            self._quantizer = tensor._quantizer
            self._fp8_dtype = tensor._fp8_dtype
            self._rowwise_scale_inv = tensor._rowwise_scale_inv
            self._columnwise_scale_inv = tensor._columnwise_scale_inv
            return

        # Quantize to FP8
        assert self._quantizer is not None, "Can't quantize without a quantizer"
        self.data = self._quantizer.quantize(tensor)
        if self.requires_grad != tensor.requires_grad:
            self.requires_grad_(requires_grad=tensor.requires_grad)

    # Cast to FP8 when setting MXFP8Tensor.data
    data = property(_get_data, _set_data)


class _ViewFunc(torch.autograd.Function):
    """View function

    View the MXFP8Tensor using the provided shape.

    """

    @staticmethod
    def forward(
        ctx,
        tensor: MXFP8Tensor,
        shape: Optional[list[int]] = None,
    ) -> MXFP8Tensor:
        # pylint: disable=missing-function-docstring

        # Return input tensor if shape is not provided
        ctx.shape = tensor.shape
        if shape is None:
            return tensor

        # Canonicalize shape
        if not isinstance(shape, Iterable):
            shape = [shape]
        elif len(shape) == 1 and isinstance(shape[0], Iterable):
            shape = shape[0]
        if -1 in shape:
            shape = list(shape)
            d_inferred = -math.prod(ctx.shape) // math.prod(shape)
            for i, d in enumerate(shape):
                if d == -1:
                    shape[i] = d_inferred
                    break
        if shape[-1] != ctx.shape[-1]:
            raise RuntimeError(
                "MXFP8Tensor does not support reshaping inner dimension "
                f"(attempted to reshape dims={tuple(tensor.shape)} to {tuple(shape)})"
            )

        # Construct new tensor if shape is provided
        new_rowwise_data = None
        new_columnwise_data = None
        if tensor._rowwise_data is not None:
            new_rowwise_data = tensor._rowwise_data.view(*shape)
        if tensor._columnwise_data is not None:
            columnwise_shape = [shape[-1]] + list(shape[:-1])
            new_columnwise_data = tensor._columnwise_data.view(columnwise_shape)
        return MXFP8Tensor(
            shape,
            tensor.dtype,
            rowwise_data=new_rowwise_data,
            rowwise_scale_inv=tensor._rowwise_scale_inv,
            columnwise_data=new_columnwise_data,
            columnwise_scale_inv=tensor._columnwise_scale_inv,
            fp8_dtype=tensor._fp8_dtype,
            quantizer=tensor._quantizer,
        )

    @staticmethod
    def backward(
        ctx,
        grad: torch.Tensor,
    ) -> Tuple[Optional[torch.Tensor], ...]:
        # pylint: disable=missing-function-docstring

        if isinstance(grad, MXFP8Tensor):
            new_data = (
                grad._rowwise_data.view(*ctx.shape) if grad._rowwise_data is not None else None
            )
            if grad._columnwise_data is not None:
                new_columnwise_data = grad._columnwise_data.view(ctx.shape[-1], -1)
            else:
                new_columnwise_data = None
            dgrad = MXFP8Tensor(
                ctx.shape,
                grad.dtype,
                rowwise_data=new_data,
                rowwise_scale_inv=grad._rowwise_scale_inv,
                columnwise_data=new_columnwise_data,
                columnwise_scale_inv=grad._columnwise_scale_inv,
                fp8_dtype=grad._fp8_dtype,
                quantizer=grad._quantizer,
            )
            return dgrad, None
        return grad.view(ctx.shape), None


class _ReshapeFunc(torch.autograd.Function):
    """Reshape function

    Reshape the MXFP8Tensor using the provided shape.

    """

    @staticmethod
    def forward(
        ctx,
        tensor: MXFP8Tensor,
        shape: Optional[list[int]] = None,
    ) -> MXFP8Tensor:
        # pylint: disable=missing-function-docstring

        # Return input tensor if shape is not provided
        ctx.shape = tensor.shape
        if shape is None:
            return tensor

        # Canonicalize shape
        if not isinstance(shape, Iterable):
            shape = [shape]
        elif len(shape) == 1 and isinstance(shape[0], Iterable):
            shape = shape[0]
        if -1 in shape:
            shape = list(shape)
            d_inferred = -math.prod(ctx.shape) // math.prod(shape)
            for i, d in enumerate(shape):
                if d == -1:
                    shape[i] = d_inferred
                    break
        if shape[-1] != ctx.shape[-1]:
            raise RuntimeError(
                "MXFP8Tensor does not support reshaping inner dimension "
                f"(attempted to reshape dims={tuple(tensor.shape)} to {tuple(shape)})"
            )

        # Construct new tensor if shape is provided
        new_rowwise_data = None
        new_columnwise_data = None
        if tensor._rowwise_data is not None:
            new_rowwise_data = tensor._rowwise_data.reshape(*shape)
        if tensor._columnwise_data is not None:
            columnwise_shape = [shape[-1]] + list(shape[:-1])
            new_columnwise_data = tensor._columnwise_data.view(columnwise_shape)

        return MXFP8Tensor(
            shape,
            tensor.dtype,
            rowwise_data=new_rowwise_data,
            rowwise_scale_inv=tensor._rowwise_scale_inv,
            columnwise_data=new_columnwise_data,
            columnwise_scale_inv=tensor._columnwise_scale_inv,
            fp8_dtype=tensor._fp8_dtype,
            quantizer=tensor._quantizer,
        )

    @staticmethod
    def backward(
        ctx,
        grad: torch.Tensor,
    ) -> Tuple[Optional[torch.Tensor], ...]:
        # pylint: disable=missing-function-docstring

        if isinstance(grad, MXFP8Tensor):
            new_rowwise_data = None
            new_columnwise_data = None
            if grad._rowwise_data is not None:
                new_rowwise_data = grad._rowwise_data.view(*ctx.shape)
            if grad._columnwise_data is not None:
                columnwise_shape = [ctx.shape[-1]] + list(ctx.shape[:-1])
                new_columnwise_data = grad._columnwise_data.view(columnwise_shape)
            dgrad = MXFP8Tensor(
                ctx.shape,
                grad.dtype,
                rowwise_data=new_rowwise_data,
                rowwise_scale_inv=grad._rowwise_scale_inv,
                columnwise_data=new_columnwise_data,
                columnwise_scale_inv=grad._columnwise_scale_inv,
                fp8_dtype=grad._fp8_dtype,
                quantizer=grad._quantizer,
            )
            return dgrad, None
        return grad.view(ctx.shape), None
