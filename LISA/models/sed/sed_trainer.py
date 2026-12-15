from enum import Enum
import os
import torch
import torch.nn.functional as F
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

from sed.config import add_sed_config
from LISA.datasets.evaluator import Evaluator
from LISA.datasets.dataset import Dataset
from LISA.models.models_types import SED
from LISA.orchestrators.embeddings_orchestrator import EmbeddingsOrchestrator
from LISA.models.models_types import MODEL_TYPES
from LISA.configs import Configs
from LISA.adatpters_managers.adapter_manager import AdapterManager
from LISA.domain_shift_detectors.domain_shift_detector import DomainShiftDetector
from LISA.models.utils import EarlyStopping
from LISA.models.trainer import Trainer


class SedTrainer(Trainer):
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
    def CREATE_CONFIG(cls, model_type: SED, 
                      test_class_json: str,
                      train_class_json: str,
                      num_classes: int,
                      ignore_value: int = -1,
                      ):

        cfg = get_cfg()
        # for poly lr schedule
        add_deeplab_config(cfg)
        add_sed_config(cfg)

        config_file_path = os.path.dirname(__file__)
        
        if model_type == SED.BIG or model_type == SED.BIG_FAST:
            config_file_path = os.path.join(config_file_path, 'config_files/convnextB_768.yaml')
        elif model_type == SED.LARGE or model_type == SED.LARGE_FAST:
            config_file_path = os.path.join(config_file_path, 'config_files/convnextL_768.yaml')
        else:
            raise ParameterError('Unknown SED_TYPE')
        
        cfg.merge_from_file(config_file_path)

        if model_type == SED.BIG_FAST or model_type == SED.LARGE_FAST:
            cfg.TEST.FAST_INFERENCE = True

        # Load weights
        model_weights = os.path.dirname(__file__)
        match model_type:
            case SED.BIG:
                model_weights = os.path.join(model_weights, 'checkpoints', 'sed_big.pth')
            case SED.BIG_FAST:
                model_weights = os.path.join(model_weights, 'checkpoints', 'sed_big_fast.pth')
            case SED.LARGE:
                model_weights = os.path.join(model_weights, 'checkpoints', 'sed_large.pth')
            case SED.LARGE_FAST:
                model_weights = os.path.join(model_weights, 'checkpoints', 'sed_large_fast.pth')
        
        cfg.MODEL.WEIGHTS = model_weights

        dataset_parameters = ['MODEL.SEM_SEG_HEAD.IGNORE_VALUE', ignore_value,
                              'MODEL.SEM_SEG_HEAD.TRAIN_CLASS_JSON', train_class_json,
                              'MODEL.SEM_SEG_HEAD.TEST_CLASS_JSON', test_class_json,
                              'MODEL.SEM_SEG_HEAD.NUM_CLASSES', num_classes]
        cfg.merge_from_list(dataset_parameters)

        return cfg  
    
    def build_lr_scheduler(self, optimizer):
        """
        It now calls :func:`detectron2.solver.build_lr_scheduler`.
        Overwrite it if you'd like a different scheduler.
        """
        #return torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9)  # type: ignore[return]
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
                if 'side_adapters' in module_name:
                    hyperparams["lr"] = self._cfg.SOLVER.BASE_LR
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
        
        #return torch.optim.AdamW(self._model.parameters(), lr=1e-3, weight_decay=0.1)
        return optimizer

    def evaluate_image_adaptation(self, orchestrator: EmbeddingsOrchestrator, images_path: List, embeddings: List, adapter_manager: AdapterManager, dataloader: DataLoader, device='cuda'):
        
        evaluator = self._dataset.get_evaluator()

        self._model.to(device)
        self._model.eval()

        if dataloader is None:
            dataloader = self._dataset.get_dataloader_test(batch_size=1)

        images_adapters_weights = []
        
        # Load adapters in GPU and retrieve embeddings and weights for each image 
        for embedding in tqdm(embeddings, total=len(embeddings), desc='Computing weighted embeddings'):

            # Ger all the adapters needed during testing and their weights
            top_k_embeddings = orchestrator.get_top_k_embeddings(key_embedding=embedding, current_domain_name=self._dataset.get_test_domain())
            weights = orchestrator.get_embeddings_weights(key_embedding=embedding, embeddings=top_k_embeddings)

            # Load the adapters in the model (skip if already loaded)
            adapters_names = []
            for embedding_name, _ in top_k_embeddings:
                adapter_name = adapter_manager.get_adapter_name(embedding_name=embedding_name)
                adapters_names.append(adapter_name)
                # Load adapter if not already loaded
                if adapter_name not in self._model.peft_config.keys():
                    path = adapter_manager.get_adapter_path(embedding_name=embedding_name)
                    self._model.load_adapter(path, adapter_name=adapter_name, is_trainable=False)

            assert len(adapters_names) == len(weights)
            images_adapters_weights.append((adapters_names, weights.tolist()))

        predictions = []
        inference_adapters = []        
        
        assert len(dataloader) == len(images_path) and len(embeddings) == len(images_adapters_weights) and len(dataloader) == len(images_adapters_weights)

        with torch.no_grad():
            for gts, image_path, (adapters_names, weights) in tqdm(zip(dataloader, images_path, images_adapters_weights), desc='Testing...', total=len(dataloader)):
                # Check if image_path is correct
                assert image_path.split('/')[-1].split('.')[0] == gts[0]['image_name']

                # Hotswap the previously created adapter with the new weights computed using the selected adapters and weights
                self._model.hotswap_adapter(adapters_names=adapters_names, hotswap_adapter_name='hotswap_adapter', weights=weights, combination_type='cat')

                preds, clip_features = self._model(gts)
                
                evaluator.process(gts, preds)

                for gt, pred in zip(gts, preds):
                    predictions.append({
                        'image_name': gt['image_name'],
                        'image': gt['image'].cpu().numpy().transpose(1, 2, 0).astype(np.uint8),
                        'pred': pred["sem_seg"].argmax(dim=0).cpu().numpy().astype(np.int16),
                        'gt': gt["sem_seg"].cpu().numpy().astype(np.int16),
                        'visualization_shape': gt['visualization_shape']
                    })

        results = evaluator.compute_metrics()
        
        return results, predictions, images_adapters_weights

    def train_side_adapter(self, train_dataloader: DataLoader, test_dataloader: DataLoader, epochs: int, batch_size: int, writer: SummaryWriter, early_stopping: EarlyStopping, do_validation=True, evaluation_step=1, resume=False, checkpoint=None):

        optimizer = self.build_optimizer()

        if train_dataloader is None:
            train_dataloader = self._dataset.get_dataloader_train(batch_size=batch_size) 
        
        if test_dataloader is None:
            test_dataloader = self._dataset.get_dataloader_test(batch_size=1) 

        scheduler = self.build_lr_scheduler(optimizer)

        self._model.to('cuda')
        
        if resume and checkpoint != None:
            print('Loading optimizer and schedules state dict!')
            optimizer.load_state_dict(checkpoint['optimizer'])
            scheduler.load_state_dict(checkpoint['lr_scheduler'])

        current_epoch = 0
        for epoch in tqdm(range(epochs), desc=f'Training on {self._dataset.get_train_domain()}....'):
            current_epoch += 1
            self._model.train()
            train_losses_backup = []
            for batch in tqdm(train_dataloader, desc=f'Training on epoch {epoch}...'):
                losses, combined_adapted_features = self._model(batch)

                clip_vis_dense = combined_adapted_features['clip_vis_dense']  # [B, C, H, W]
                targets = torch.stack([x['sem_seg'].to('cuda') for x in batch], dim=0)  # [B, H_img, W_img]

                # text_features: [num_classes, num_templates, feature_dim] average over templates -> [num_classes, feature_dim]
                text_embeddings = self._model.sem_seg_head.predictor.text_features.mean(dim=1)  # [num_classes, embed_dim]

                #loss = self._contrastive_loss(clip_vis_dense, targets, text_embeddings, ignore_label=self._cfg.MODEL.SEM_SEG_HEAD.IGNORE_VALUE)
                alpha = 0.1
                #loss = alpha * loss + (1-alpha) * sum(losses.values())
                loss = losses['loss_sem_seg'] 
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
                        preds, clip_features = self._model(gts)
                        evaluator.process(gts, preds)

                mIoU = evaluator.compute_metrics()['mIoU']
                writer.add_scalar(tag='metric/test/mIoU', scalar_value=mIoU, global_step=epoch)
                if early_stopping.early_stop(mIoU):
                    return current_epoch, optimizer, scheduler

        return current_epoch, optimizer, scheduler

    @staticmethod
    def _contrastive_loss(features: torch.Tensor, labels: torch.Tensor, text_embeddings: torch.Tensor, temperature: float = 0.07, num_samples: int = 512, ignore_label: int = -1) -> torch.Tensor:
        """
        Patch-aware pixel-to-text contrastive loss (soft InfoNCE) using SED's class text embeddings.

        Each feature vector covers a patch of GT label pixels that may contain multiple classes.
        Rather than assigning a single hard label via nearest-neighbor downsampling, we compute
        the empirical class distribution inside each patch (fraction of valid pixels per class)
        and use it as a soft target distribution.  The loss is a soft cross-entropy between the
        cosine-similarity logits and the patch class distribution, so features are pulled toward
        all text embeddings proportionally to how much each class occupies the patch.

        Args:
            features:        [B, C, H_f, W_f] dense CLIP visual features (clip_vis_dense).
            labels:          [B, H, W]         integer semantic GT labels.
            text_embeddings: [num_classes, embed_dim] class text prototypes averaged over
                             prompt templates (already L2-normalised per class).
            temperature:     softmax temperature (default 0.07).
            num_samples:     maximum number of feature locations to sample per step.
            ignore_label:    label value to exclude from the distribution computation.

        Returns:
            Scalar contrastive loss.
        """
        #breakpoint()
        B, C, H_f, W_f = features.shape
        num_classes, embed_dim = text_embeddings.shape

        # --- Build per-patch soft class distributions ----------------------------

        # Valid mask: ignore pixels with ignore_label or out-of-range labels
        valid_mask = (labels != ignore_label) & (labels >= 0) & (labels < num_classes)  # [B, H, W]

        # One-hot encode; clamp to avoid index errors on ignored positions
        labels_clamped = labels.clamp(min=0, max=num_classes - 1)
        labels_onehot = F.one_hot(labels_clamped, num_classes=num_classes).float()  # [B, H, W, num_classes]

        # Zero out ignored positions so they don't contribute to any class count
        labels_onehot = labels_onehot * valid_mask.unsqueeze(-1).float()            # [B, H, W, num_classes]
        labels_onehot = labels_onehot.permute(0, 3, 1, 2)                           # [B, num_classes, H, W]

        # Average-pool to feature resolution:
        #   soft_labels[b, c, i, j] = (# pixels in patch with class c, excl. ignored) / patch_size
        #   valid_frac [b, 0, i, j] = (# valid pixels in patch) / patch_size
        soft_labels = F.adaptive_avg_pool2d(labels_onehot, (H_f, W_f))              # [B, num_classes, H_f, W_f]
        valid_frac  = F.adaptive_avg_pool2d(valid_mask.float().unsqueeze(1), (H_f, W_f))  # [B, 1, H_f, W_f]

        # Normalise: fraction of VALID pixels that belong to each class (sums to 1 per patch)
        soft_labels = soft_labels / valid_frac.clamp(min=1e-6)                      # [B, num_classes, H_f, W_f]

        # --- Flatten and filter patches with no valid pixels ---------------------

        features_flat   = features.permute(0, 2, 3, 1).reshape(B * H_f * W_f, C)             # [N, C]
        soft_labels_flat = soft_labels.permute(0, 2, 3, 1).reshape(B * H_f * W_f, num_classes)  # [N, num_classes]
        valid_frac_flat  = valid_frac.reshape(B * H_f * W_f)                                   # [N]

        valid_patches = valid_frac_flat > 0
        features_flat    = features_flat[valid_patches]
        soft_labels_flat = soft_labels_flat[valid_patches]

        N = features_flat.shape[0]
        if N == 0:
            return features_flat.sum() * 0.0

        # Random sub-sampling for memory efficiency
        if N > num_samples:
            idx = torch.randperm(N, device=features_flat.device)[:num_samples]
            features_flat    = features_flat[idx]
            soft_labels_flat = soft_labels_flat[idx]

        # --- Contrastive loss ----------------------------------------------------

        # L2-normalise visual features
        features_norm = F.normalize(features_flat, dim=1)  # [N, C]

        # L2-normalise text embeddings (may not be unit-norm after template averaging)
        text_norm = F.normalize(text_embeddings.to(features_norm.device), dim=1)  # [num_classes, embed_dim]

        # Cosine-similarity logits scaled by temperature: [N, num_classes]
        sim = torch.matmul(features_norm, text_norm.T) / temperature

        # Soft cross-entropy: -sum_c( p(c|patch) * log softmax(sim)[c] )
        log_softmax_sim = F.log_softmax(sim, dim=1)                                 # [N, num_classes]
        loss = -(soft_labels_flat * log_softmax_sim).sum(dim=1).mean()
        return loss
