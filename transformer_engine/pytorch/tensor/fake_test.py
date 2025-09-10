class FakeQuantizedTensor(QuantizedTensor):
    def __init__(self, dq_tensor, q_u8, s_u8, quantizer, orig_dtype):
        self._rowwise_gemm_tensor = dq_tensor          # 高精度用于 GEMM
        self._columnwise_gemm_tensor = dq_tensor       # 没做列方向就指向同一
        self.q_storage = q_u8
        self.scale_inv_storage = s_u8
        self._quantizer = quantizer
        self._orig_dtype = orig_dtype

    def dequantize(self, *, dtype=None):
        return self._rowwise_gemm_tensor if dtype is None else self._rowwise_gemm_tensor.to(dtype)

    def get_tensor(self, transpose: bool):
        return self._rowwise_gemm_tensor

class FakeQuantizer(Quantizer):
    def __init__(self, compute_dtype=torch.bfloat16):
        super().__init__(rowwise=True, columnwise=False)
        self.compute_dtype = compute_dtype

    def quantize(self, tensor: torch.Tensor, *, out=None, dtype=None):
        x = tensor
        if x.dtype != torch.float32:
            x = x.to(torch.float32)
        q_u8, s_u8 = quantize_mxfp4(x)
        dq = dequantize_mxfp4(q_u8, s_u8, dtype=self.compute_dtype)

        # STE
        dq = dq + (tensor.to(self.compute_dtype) - tensor.to(self.compute_dtype).detach())

        if out is not None:
            # 如果 out 是 FakeQuantizedTensor，更新其内部
            out._rowwise_gemm_tensor.copy_(dq)
            out.q_storage.copy_(q_u8)
            out.scale_inv_storage.copy_(s_u8)
            return out
        return FakeQuantizedTensor(dq, q_u8, s_u8, self, orig_dtype=tensor.dtype)

    def update_quantized(self, src, dst, *, noop_flag=None):
        return self.quantize(src, out=dst)
