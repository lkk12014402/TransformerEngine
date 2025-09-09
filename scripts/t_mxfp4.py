import torch
from transformer_engine.pytorch.tensor import MXFP4Quantizer
import transformer_engine_torch as tex

torch.manual_seed(100)

# inp = torch.randn([128,128])

#fp8_format == "FP8E4M3"
#fp8_max = Format.E4M3.value.max_fwd
#fp8_dtype = tex.DType.kFloat8E4M3
inp = torch.randn(128, 256, device="cuda", dtype=torch.float32)

print(inp)

quantizer = MXFP4Quantizer(fp8_dtype=tex.DType.kFloat8E4M3)

a = quantizer(inp).dequantize()
print(a)



from fp4_utils import fake_quant_fp4

b = fake_quant_fp4(inp)
print(b)


print((a-b).mean())
print((a-b).sum())
