from typing import Literal
from peft.utils import _get_submodules
from peft.tuners.lora.layer import LoraLayer
import torch
import time
import sys
from enum import Enum
from typing import Callable, Optional
from torch import Tensor, nn
from torchvision.models.convnext import Permute, partial, StochasticDepth

class ADAPTER_TYPE(Enum):
    LORA = 'lora'
    LORA_ENCODER = 'lora_encoder'
    SIDE = 'side'

class EarlyStopping:
    def early_stop(self, metric):
        raise NotImplementedError('Please implement this method!')

class NoEarlyStopping(EarlyStopping):
    def early_stop(self, metric):
        return False

class MIOUEarlyStopping(EarlyStopping):
    def __init__(self, patience=5, tolerance=1):
        self._patience = patience
        self._tolerance = tolerance
        self._lowest_mIoU = -sys.float_info.max
        self._interval = 0
    
    def early_stop(self, mIoU):
        if mIoU > self._lowest_mIoU + self._tolerance:
            self._lowest_mIoU = mIoU
            self._interval = 0
        else:
            self._interval += 1
        
        if self._interval < self._patience:
            return False
        else:
            return True
class CNBlockConvnext(torch.nn.Module):
    def __init__(
        self,
        dim,
        layer_scale: float,
        stochastic_depth_prob: float,
        multiplier_linear: int = 4,
        norm_layer: Optional[Callable[..., nn.Module]] = None,
    ) -> None:
        super().__init__()
        if norm_layer is None:
            norm_layer = partial(nn.LayerNorm, eps=1e-6)

        self.block = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim, bias=True),
            Permute([0, 2, 3, 1]),
            norm_layer(dim),
            nn.Linear(in_features=dim, out_features=min(16, int(round(multiplier_linear * dim))), bias=True),
            nn.GELU(),
            nn.Linear(in_features=min(16, int(round(multiplier_linear * dim))), out_features=dim, bias=True),
            Permute([0, 3, 1, 2]),
        )
        self.layer_scale = nn.Parameter(torch.ones(dim, 1, 1) * layer_scale)
        self.stochastic_depth = StochasticDepth(stochastic_depth_prob, "row")

        self._init_modules()

    def _init_modules(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.eye_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.dirac_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, input: Tensor) -> Tensor:
        result = self.layer_scale * self.block(input)
        result = self.stochastic_depth(result)
        result += input
        return result


class CNBlock(torch.nn.Module):
    def __init__(
        self,
        dim,
        layer_scale: float,
        stochastic_depth_prob: float,
        multiplier_linear: int = 4,
        norm_layer: Optional[Callable[..., nn.Module]] = None,
    ) -> None:
        super().__init__()
        if norm_layer is None:
            norm_layer = partial(nn.LayerNorm, eps=1e-6)

        self.block = nn.Sequential(
            nn.Conv2d(dim, 16, kernel_size=3, padding=1, bias=False),
            nn.Conv2d(16, dim, kernel_size=3, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim, bias=True),
            Permute([0, 2, 3, 1]),
            norm_layer(dim),
            nn.Linear(in_features=dim, out_features=min(16, int(round(multiplier_linear * dim))), bias=True),
            nn.GELU(),
            nn.Linear(in_features=min(16, int(round(multiplier_linear * dim))), out_features=dim, bias=True),
            Permute([0, 3, 1, 2]),
        )
        self.layer_scale = nn.Parameter(torch.ones(dim, 1, 1) * layer_scale)
        self.stochastic_depth = StochasticDepth(stochastic_depth_prob, "row")

        self._init_modules()

    def _init_modules(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.eye_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.dirac_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, input: Tensor) -> Tensor:
        result = self.layer_scale * self.block(input)
        result = self.stochastic_depth(result)
        result += input
        return result

def hotswap_adapter(self, adapters_names, weights, hotswap_adapter_name, 
                                              combination_type: str ='cat', 
                                              svd_rank: int | None = None,
                                              svd_clamp: int | None = None,
                                              svd_full_matrices: bool = True,
                                              svd_driver: str | None = None,
                                              density: float | None = None,
                                              majority_sign_method: Literal["total", "frequency"] = "total",
                                              removing_threshold=100):
        
    #assert hotswap_adapter_name == self.active_adapter

    ###############
    # Cat strategy, where the adapters are concatenated in the same matrixes, properly scaled using weights
    ##############

    # Removing adapters if number of loaded adapters

    if (len(self.peft_config.keys()) > removing_threshold):
        keys = list(self.peft_config.keys())
        for key in keys:
            if key not in ['default', hotswap_adapter_name] + adapters_names:
                self.delete_adapter(key)

    if combination_type == 'cat':
        # Set the model with the adapter to swap only the first time
        if hotswap_adapter_name not in self.peft_config.keys():
            self.add_weighted_adapter(adapters=adapters_names, weights=weights, adapter_name=hotswap_adapter_name, combination_type='cat')
            self.set_adapter(hotswap_adapter_name)

        # Check if the adapter to swap is compatible with the weighted one 
        #combination_type, new_rank, new_target_modules = self._check_add_weighted_adapter(
        # adapters=adapters_names,
        # combination_type=combination_type,
        # svd_rank=None,
        # )

        #if self.active_peft_config.target_modules != new_target_modules or self.active_peft_config.r != new_rank:
        #    raise Exception('The mounted adapter is not compatible with the new one to hotswap! Please load a compatible adapter first!')
        
        
        modules_list = [module for key, module in self.model.named_modules() if self.prefix not in key and isinstance(module, LoraLayer)]
        for target in modules_list:
            if hotswap_adapter_name in target.lora_A:
                target_lora_A = getattr(target.lora_A, hotswap_adapter_name).weight
                target_lora_B = getattr(target.lora_B, hotswap_adapter_name).weight
            elif hotswap_adapter_name in target.lora_embedding_A:
                target_lora_A = target.lora_embedding_A[hotswap_adapter_name]
                target_lora_B = target.lora_embedding_B[hotswap_adapter_name]
            else:
                continue

            target_lora_A.data = target_lora_A.data * 0.0
            target_lora_B.data = target_lora_B.data * 0.0
            if combination_type == "cat":
                loras_A, loras_B = [], []
                for adapter, weight in zip(adapters_names, weights):
                    if adapter in target.lora_A:
                        current_adapter_lora_A = getattr(target.lora_A, adapter).weight
                        current_adapter_lora_B = getattr(target.lora_B, adapter).weight
                    elif adapter in target.lora_embedding_A:
                        current_adapter_lora_A = target.lora_embedding_A[adapter]
                        current_adapter_lora_B = target.lora_embedding_B[adapter]
                    else:
                        continue
                    loras_A.append(current_adapter_lora_A.data * weight * target.scaling[adapter])
                    loras_B.append(current_adapter_lora_B.data)

                if len(loras_A) == 0:
                    raise ValueError("No matching LoRAs found. Please raise an issue on GitHub.")
                loras_A = torch.cat(loras_A, dim=0)
                loras_B = torch.cat(loras_B, dim=1)
                target_lora_A.data[: loras_A.shape[0], :] = loras_A
                target_lora_B.data[:, : loras_B.shape[1]] = loras_B
            elif combination_type in [
                "svd",
                "ties_svd",
                "dare_linear_svd",
                "dare_ties_svd",
                "magnitude_prune_svd",
            ]:
                target_lora_A.data, target_lora_B.data = self._svd_generalized_task_arithmetic_weighted_adapter(
                    combination_type,
                    adapters_names,
                    weights,
                    new_rank,
                    target,
                    target_lora_A,
                    target_lora_B,
                    density,
                    majority_sign_method,
                    svd_clamp,
                    full_matrices=svd_full_matrices,
                    driver=svd_driver,
                )
            elif combination_type in ["linear", "ties", "dare_linear", "dare_ties", "magnitude_prune"]:
                target_lora_A.data, target_lora_B.data = self._generalized_task_arithmetic_weighted_adapter(
                    combination_type, adapters_names, weights, target, density, majority_sign_method
                )
    else:
        raise NotImplementedError(f"Combination type {combination_type} not implemented yet!")
