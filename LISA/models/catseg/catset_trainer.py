from enum import Enum
import os
import torch
from typing import Any, Dict, List, Set
import itertools
import copy
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
import numpy as np

from detectron2.engine import DefaultTrainer
from detectron2.config import CfgNode, get_cfg
from detectron2.projects.deeplab import add_deeplab_config
from detectron2.solver.build import maybe_add_gradient_clipping
from detectron2.projects.deeplab import build_lr_scheduler
from detectron2.modeling import META_ARCH_REGISTRY
from detectron2.checkpoint import DetectionCheckpointer

from cat_seg.config import add_cat_seg_config
from LISA.datasets.dataset import Dataset
from LISA.models.models_types import CATSEG
from LISA.models.trainer import Trainer


class CatSegTrainer(Trainer):
    # Extension of the default trainer of Detectron2, containing the functionalities to train and evaluate SED

    def __init__(self, cfg: CfgNode, dataset: Dataset):

        self._cfg = cfg

        self._model = META_ARCH_REGISTRY.get(cfg.MODEL.META_ARCHITECTURE)(cfg)

        self._dataset = dataset
    
    def load_model(self):
        DetectionCheckpointer(self._model, save_dir='').resume_or_load(
                            self._cfg.MODEL.WEIGHTS, resume=False
                        )

    # Load the configs based on SED
    @classmethod
    def CREATE_CONFIG(cls, model_type: CATSEG,
                      test_class_json: str,
                      train_class_json: str,
                      num_classes: int,
                      ignore_value: int = -1):

        cfg = get_cfg()
        # for poly lr schedule
        add_deeplab_config(cfg)
        add_cat_seg_config(cfg)

        config_file_path = os.path.dirname(__file__)
        
        if model_type == CATSEG.BIG:
            config_file_path = os.path.join(config_file_path, 'config_files/vitb_384.yaml')
        elif model_type == CATSEG.LARGE:
            config_file_path = os.path.join(config_file_path, 'config_files/vitl_336.yaml')
        else:
            raise ParameterError('Unknown SED_TYPE')
        
        cfg.merge_from_file(config_file_path)

        # Load weights
        model_weights = os.path.dirname(__file__)
        match model_type:
            case CATSEG.BIG:
                model_weights = os.path.join(model_weights, 'checkpoints', 'catseg_big.pth')
            case CATSEG.LARGE:
                model_weights = os.path.join(model_weights, 'checkpoints', 'catseg_large.pth')
        
        cfg.MODEL.WEIGHTS = model_weights

        dataset_parameters = ['MODEL.SEM_SEG_HEAD.IGNORE_VALUE', ignore_value,
                              'MODEL.SEM_SEG_HEAD.TRAIN_CLASS_JSON', train_class_json,
                              'MODEL.SEM_SEG_HEAD.TEST_CLASS_JSON', test_class_json,
                              'MODEL.SEM_SEG_HEAD.NUM_CLASSES', num_classes]

        cfg.merge_from_list(dataset_parameters)

        cfg.TEST.SLIDING_WINDOW = True

        return cfg  
    
    def build_lr_scheduler(self, optimizer):
        """
        It now calls :func:`detectron2.solver.build_lr_scheduler`.
        Overwrite it if you'd like a different scheduler.
        """
        return build_lr_scheduler(self._cfg, optimizer)
    
    
    def build_optimizer(self):
        weight_decay_norm = self._cfg.SOLVER.WEIGHT_DECAY_NORM
        weight_decay_embed = self._cfg.SOLVER.WEIGHT_DECAY_EMBED

        defaults = {}
        defaults["lr"] = self._cfg.SOLVER.BASE_LR
        defaults["weight_decay"] = self._cfg.SOLVER.WEIGHT_DECAY

        norm_module_types = (
            torch.nn.BatchNorm1d,
            torch.nn.BatchNorm2d,
            torch.nn.BatchNorm3d,
            torch.nn.SyncBatchNorm,
            # NaiveSyncBatchNorm inherits from BatchNorm2d
            torch.nn.GroupNorm,
            torch.nn.InstanceNorm1d,
            torch.nn.InstanceNorm2d,
            torch.nn.InstanceNorm3d,
            torch.nn.LayerNorm,
            torch.nn.LocalResponseNorm,
        )

        params: List[Dict[str, Any]] = []
        memo: Set[torch.nn.parameter.Parameter] = set()
        # import ipdb;
        # ipdb.set_trace()
        for module_name, module in self._model.named_modules():
            for module_param_name, value in module.named_parameters(recurse=False):
                if not value.requires_grad:
                    continue
                # Avoid duplicating parameters
                if value in memo:
                    continue
                memo.add(value)
                hyperparams = copy.copy(defaults)
                if "backbone" in module_name:
                    hyperparams["lr"] = hyperparams["lr"] * self._cfg.SOLVER.BACKBONE_MULTIPLIER
                if "clip_model" in module_name:
                    hyperparams["lr"] = hyperparams["lr"] * self._cfg.SOLVER.CLIP_MULTIPLIER
                # for deformable detr

                if (
                    "relative_position_bias_table" in module_param_name
                    or "absolute_pos_embed" in module_param_name
                ):
                    print(module_param_name)
                    hyperparams["weight_decay"] = 0.0
                if isinstance(module, norm_module_types):
                    hyperparams["weight_decay"] = weight_decay_norm
                if isinstance(module, torch.nn.Embedding):
                    hyperparams["weight_decay"] = weight_decay_embed
                params.append({"params": [value], **hyperparams})

        def maybe_add_full_model_gradient_clipping(optim):
            # detectron2 doesn't have full model gradient clipping now
            clip_norm_val = self._cfg.SOLVER.CLIP_GRADIENTS.CLIP_VALUE
            enable = (
                self._cfg.SOLVER.CLIP_GRADIENTS.ENABLED
                and self._cfg.SOLVER.CLIP_GRADIENTS.CLIP_TYPE == "full_model"
                and clip_norm_val > 0.0
            )

            class FullModelGradientClippingOptimizer(optim):
                def step(self, closure=None):
                    all_params = itertools.chain(*[x["params"] for x in self.param_groups])
                    torch.nn.utils.clip_grad_norm_(all_params, clip_norm_val)
                    super().step(closure=closure)

            return FullModelGradientClippingOptimizer if enable else optim

        optimizer_type = self._cfg.SOLVER.OPTIMIZER
        if optimizer_type == "SGD":
            optimizer = maybe_add_full_model_gradient_clipping(torch.optim.SGD)(
                params, self._cfg.SOLVER.BASE_LR, momentum=self._cfg.SOLVER.MOMENTUM
            )
        elif optimizer_type == "ADAMW":
            optimizer = maybe_add_full_model_gradient_clipping(torch.optim.AdamW)(
                params, self._cfg.SOLVER.BASE_LR
            )
        else:
            raise NotImplementedError(f"no optimizer type {optimizer_type}")
        if not self._cfg.SOLVER.CLIP_GRADIENTS.CLIP_TYPE == "full_model":
            optimizer = maybe_add_gradient_clipping(self._cfg, optimizer)
        return optimizer
                
    def train(self, train_dataloader: DataLoader, test_dataloader: DataLoader, epochs: int, batch_size: int, writer: SummaryWriter, do_validation=True, evaluation_step=1):

        optimizer = self.build_optimizer()

        if train_dataloader is None:
            train_dataloader = self._dataset.get_dataloader_train(batch_size=batch_size) 
        
        if test_dataloader is None:
            test_dataloader = self._dataset.get_dataloader_test(batch_size=1) 

        scheduler = self.build_lr_scheduler(optimizer)

        self._model.to('cuda')

        for epoch in tqdm(range(epochs), desc=f'Training on {self._dataset.get_train_domain()}....'):
            self._model.train()
            train_losses_backup = []
            for batch in tqdm(train_dataloader, desc=f'Training on epoch {epoch}...'):
                losses = self._model(batch)
                loss = sum(losses.values())
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()

                train_losses_backup.append(loss.cpu().item())

            writer.add_scalar(tag='loss/train/sem_seg', scalar_value=np.array(train_losses_backup).mean(), global_step=epoch)
            
            if do_validation and (epoch == 0 or epoch % evaluation_step == 0):
                
                self._model.eval()
                evaluator = self._dataset.get_evaluator()
                with torch.no_grad():
                    for gts in tqdm(test_dataloader, desc=f'Evaluation on epoch {epoch}...'):
                        preds = self._model(gts)
                        evaluator.process(gts, preds)
            
                writer.add_scalar(tag='metric/test/mIoU', scalar_value=evaluator.compute_metrics()['mIoU'], global_step=epoch)

        

        