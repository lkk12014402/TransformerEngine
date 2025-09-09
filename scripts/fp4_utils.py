import os
import torch
# import habana_frameworks.torch.core as htcore
from torch.nn import Module
import torch.nn.functional as F
from typing import Optional, Tuple
from torch.autograd import Function
# from experimental.fp4 import fake_quant_fp4


def fp4_121_positive(x:torch.Tensor, stochastic_rounding:bool=False) -> torch.Tensor:
    if stochastic_rounding:
        noise = torch.rand_like(x) - 0.5
        step1 = torch.round(2.0 * x + noise) / 2.0
        step2 = torch.round(x + noise)
        step3 = 2.0 * torch.round(x / 2.0 + noise)
    else:
        step1 = torch.round(2.0 * x) / 2.0
        step2 = torch.round(x)
        step3 = 2.0 * torch.round(x / 2.0)

    mask1 = x < 2.0
    mask2 = x < 4.0

    return step1 * mask1 + step2 * (~mask1) * mask2 + step3 * (~mask1) * (~mask2)


def ue5m3(x:torch.Tensor) -> torch.Tensor:
    # NOTE: Assume that array values are in [0, 114688]. (14*2**13 = 114688)
    mask = x <= 2**(-17)
    x_1 = x * mask
    x_2 = x * (~mask) + torch.ones_like(x) * mask

    x_1 = torch.round(x_1 / 2**(-17)) * (2**(-17))

    e = torch.floor(torch.log2(x_2)) - 3
    s = 2**e
    x_2 = torch.round(x_2 / s) * s

    return x_1 * mask + x_2 * (~mask)


FP8_E4M3_MAX = 448
def fp4_121_scaled(x:torch.Tensor,
                   stochastic_rounding:bool=False,
                   scale_format:str='e8m0') -> torch.Tensor:
    fp4_121_max = 6.0
    sign = x.sign()
    x_abs = x.abs()
    if scale_format == 'e8m0':
        scale = torch.pow(2.0, torch.floor(torch.log2(fp4_121_max / x_abs.max(dim=-1, keepdim=True)[0])))

    elif scale_format == 'e4m3':
        nvfp4_max = fp4_121_max * FP8_E4M3_MAX
        scale_per_t = x_abs.max() / nvfp4_max
        x_abs_scaled = x_abs / scale_per_t

        scale_per_b = x_abs_scaled.max(dim=-1, keepdim=True)[0]
        # down_cast = torch.ops.hpu.cast_to_fp8_v2(fp4_121_max / scale_per_b, 1.0, False, False, torch.float8_e4m3fn)[0]
        # htcore.mark_step()
        down_cast = (fp4_121_max / scale_per_b).to(torch.float8_e4m3fn)
        up_cast = down_cast.to(scale_per_b.dtype)
        scale_per_b = up_cast
        scale_per_b = torch.where((0 < scale_per_b) * (scale_per_b < torch.inf), scale_per_b, 1.0)

        x_fp4_abs = fp4_121_positive(x_abs_scaled * scale_per_b, stochastic_rounding) / scale_per_b

        return sign * x_fp4_abs * scale_per_t

    elif scale_format == 'ue5m3':
        UE5M3_MAX = 114688.0
        nvfp4_max = fp4_121_max * UE5M3_MAX
        scale_per_t = x_abs.max() / nvfp4_max
        x_abs_scaled = x_abs / scale_per_t

        scale_per_b = x_abs_scaled.max(dim=-1, keepdim=True)[0]

        scale_per_b = ue5m3(fp4_121_max / scale_per_b)

        scale_per_b = torch.where((0 < scale_per_b) * (scale_per_b < torch.inf), scale_per_b, 1.0)

        x_fp4_abs = fp4_121_positive(x_abs_scaled * scale_per_b, stochastic_rounding) / scale_per_b

        return sign * x_fp4_abs * scale_per_t


    else: # scale_format == 'bf16'
        scale = fp4_121_max / x_abs.max(dim=-1, keepdim=True)[0]

    scale = torch.where((0 < scale) * (scale < torch.inf), scale, 1.0)
    print("orig scale: ", scale)
    x_fp4_abs = fp4_121_positive(x_abs * scale, stochastic_rounding) / scale
    return sign * x_fp4_abs


def fake_quant_fp4(x:torch.Tensor,
                   stochastic_rounding:bool=False,
                   dim:int=-1,
                   format:str='fp4_e2m1',
                   block_size:int=32,
                   scale_format:str='e8m0',
                   grid:bool=False) -> torch.Tensor:
    # TODO:
    # 1) enable dim
    # 2) enable e3m0
    shape = x.shape
    if grid:
        assert len(shape) == 2, 'grid enabled for 2d tensors only'
        x = x.reshape(shape[0] // block_size, block_size, shape[1] // block_size, block_size).permute(0, 2, 1, 3).reshape(-1, block_size * block_size)
    else:
        x = x.reshape(-1, block_size)

    x = fp4_121_scaled(x, stochastic_rounding, scale_format)

    if grid:
        x = x.reshape(shape[0] // block_size, shape[1] // block_size, block_size, block_size).permute(0, 2, 1, 3).reshape(shape)
    else:
        x = x.reshape(shape)

    return x

class ScaledSwiglu:
    def __init__(self) -> None:
        self.initialized = False
        self.scale = None

    def __call__(self, x:torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.chunk(x, 2, dim=-1)

        if os.getenv('DELAYED_SCALED_SWIGLU', 'false').lower() == 'true':
            tmp = x[1].detach().abs().max(dim=-1, keepdim=True)[0]
            if self.initialized:
                s = self.scale.clone()
                self.scale.zero_()
            else:
                s = tmp
                self.scale = torch.zeros_like(tmp)
                self.initialized = True
            self.scale.add_(tmp)
        else:
            if os.getenv('DETACH_SCALED_SWIGLU', 'false').lower() == 'true':
                s = x[1].detach().abs().max(dim=-1, keepdim=True)[0]
            else:
                s = x[1].abs().max(dim=-1, keepdim=True)[0]

        tmp = x[1] / s
        return F.silu(x[0]) * tmp, s



class FP4LinearF(Function):
    @staticmethod
    def forward(
        ctx,
        input:torch.Tensor,
        weight:torch.Tensor,
        bias:Optional[torch.Tensor] = None,
        first_call:bool=True,
    ) -> torch.Tensor:
        # print_rank_0(f"============================================================bias: {bias}")

        if os.getenv('WEIGHT_FT', 'false').lower() == 'true':
            weight_fp4 = fake_quant_fp4(x=weight,
                                        stochastic_rounding=False,
                                        block_size=int(os.getenv('BLOCK_SIZE')),
                                        scale_format=os.getenv('SCALE_FORMAT'))
            if bias is not None:
                bias_fp4 = fake_quant_fp4(x=bias,
                                        stochastic_rounding=False,
                                        block_size=int(os.getenv('BLOCK_SIZE')),
                                        scale_format=os.getenv('SCALE_FORMAT'))
            input_fp4 = fake_quant_fp4(x=input,
                                       stochastic_rounding=False,
                                       block_size=int(os.getenv('BLOCK_SIZE')),
                                       scale_format=os.getenv('SCALE_FORMAT'))
            if bias is not None:
                out = input_fp4 @ weight_fp4.T + bias_fp4
            else:
                out = input_fp4 @ weight_fp4.T
        else:
            if os.getenv('INPUT_FP4', 'false').lower() == 'true':
                # here....................................
                input_fp4 = fake_quant_fp4(x=input,
                                        stochastic_rounding=False,
                                        block_size=int(os.getenv('BLOCK_SIZE')),
                                        scale_format=os.getenv('SCALE_FORMAT'))
            else:
                input_fp4 = input

            if os.getenv('BIAS_FP4', 'false').lower() == 'true':
                # here....................................
                if bias is not None:
                    bias_fp4 = fake_quant_fp4(x=bias,
                                        stochastic_rounding=False,
                                        block_size=int(os.getenv('BLOCK_SIZE')),
                                        scale_format=os.getenv('SCALE_FORMAT'))
            else:
                bias_fp4 = bias

            if (os.getenv('WEIGHT_GRID', 'false').lower() == 'true') and (os.getenv('WEIGHT_FP4', 'false').lower() == 'true'):
                """
                weight_fp4 = fake_quant_fp4(x=weight,
                                            stochastic_rounding=False,
                                            block_size=int(os.getenv('BLOCK_SIZE')),
                                            scale_format=os.getenv('SCALE_FORMAT'))
                """
                weight_fp4 = fake_quant_fp4(x=weight,
                                        stochastic_rounding=False,
                                        block_size=int(os.getenv('BLOCK_SIZE')),
                                        scale_format=os.getenv('SCALE_FORMAT'),
                                        grid=True)
            else:
                # here ..........................................
                # weight is quant in optimizer
                weight_fp4 = weight
                # bias_fp4 = bias
            if bias is not None:
                out = input_fp4 @ weight_fp4.T + bias_fp4
            else:
                out = input_fp4 @ weight_fp4.T

        ctx.save_for_backward(
            input,
            weight,
            bias,
        )
        ctx.first_call = first_call

        return out


    @staticmethod
    def backward(ctx, grad_output:torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if os.getenv('DEBUG', 'false').lower() == 'true':
            import pydevd
            pydevd.settrace(suspend=False, trace_only_current_thread=True)

        (
            input,
            weight,
            bias
        ) = ctx.saved_tensors

        print("?????????????????????????????????????????????????????? backward here?????????")

        grad_bias = None
        if os.getenv('WEIGHT_FT', 'false').lower() == 'true':
            grad_input = grad_output @ weight
            grad_weight = grad_output.T @ input
            if bias is not None:
                grad_bias = grad_output.sum(dim=0)
        else:
            if os.getenv('GRAD_FP4', 'false').lower() == 'true':
                # here.............................................
                grad_output_fp4 = fake_quant_fp4(x=grad_output,
                                                stochastic_rounding=os.getenv('GRAD_SR', 'false').lower() == 'true',
                                                block_size=int(os.getenv('BLOCK_SIZE')),
                                                scale_format=os.getenv('SCALE_FORMAT'))
            else:
                grad_output_fp4 = grad_output

            if (os.getenv('WEIGHT_GRID', 'false').lower() == 'false') and (os.getenv('WEIGHT_FP4', 'false').lower() == 'true'):
                weight_fp4 = fake_quant_fp4(x=weight.T,
                                            stochastic_rounding=False,
                                            block_size=int(os.getenv('BLOCK_SIZE')),
                                            scale_format=os.getenv('SCALE_FORMAT')).T
            else:
                # here..........................................................
                weight_fp4 = weight

            grad_input = grad_output_fp4 @ weight_fp4


            if os.getenv('GRAD_FP4', 'false').lower() == 'true':
                grad_output_fp4_t = fake_quant_fp4(x=grad_output.T,
                                                stochastic_rounding=os.getenv('GRAD_SR', 'false').lower() == 'true',
                                                block_size=int(os.getenv('BLOCK_SIZE')),
                                                scale_format=os.getenv('SCALE_FORMAT'))
            else:
                grad_output_fp4_t = grad_output.T

            if os.getenv('INPUT_FP4', 'false').lower() == 'true':
                input_fp4 = fake_quant_fp4(x=input.T,
                                        stochastic_rounding=os.getenv('INPUT_SR', 'false').lower() == 'true',
                                        block_size=int(os.getenv('BLOCK_SIZE')),
                                        scale_format=os.getenv('SCALE_FORMAT')).T
            else:
                input_fp4 = input

            grad_weight = grad_output_fp4_t @ input_fp4
            if bias is not None:
                grad_bias = grad_output_fp4_t.T.sum(dim=0)

        return grad_input, grad_weight, grad_bias, None



class FP4Linear(Module):
    def __init__(self) -> None:
        super().__init__()
        self.first_call = True

    def forward(self,
                input:torch.Tensor,
                weight:torch.Tensor,
                bias:Optional[torch.Tensor] = None
                ) -> torch.Tensor:
        # assert bias is None # NOTE: In llama2-7b bias is None.
        # print_rank_0(f"=********************================bias: {bias}")

        A, B, C = input.shape
        out = FP4LinearF.apply(input.reshape(A * B, C), weight, bias, self.first_call)
        self.first_call = False
        return out.reshape(A, B, -1)


first_call = True
def fp4_matmul(in1, in2, bias=None):
    global first_call
    # A, B, C = in1.shape
    # out = FP4LinearF.apply(in1.reshape(A * B, C), in2, bias, first_call)
    out = FP4LinearF.apply(in1, in2, bias, first_call)
    if first_call:
        first_call = False
    # return out.reshape(A, B, -1)
    return out
