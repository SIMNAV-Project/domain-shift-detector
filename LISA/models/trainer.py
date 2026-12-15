import os
import copy
from typing import List
import numpy as np
import torch
from tqdm import tqdm
from detectron2.config import CfgNode
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader

from LISA.datasets.dataset import Dataset
from LISA.datasets.evaluator import Evaluator
from LISA.models.models_types import MODEL_TYPES
from LISA.models.utils import EarlyStopping
from LISA.adatpters_managers.adapter_manager import AdapterManager
from LISA.domain_shift_detectors.domain_shift_detector import DomainShiftDetector
from LISA.orchestrators.embeddings_orchestrator import EmbeddingsOrchestrator


class Trainer:
    # Base class for SedTrainer and CatSegTrainer

    def __init__(self, cfg: CfgNode, dataset: Dataset):
        raise NotImplementedError

    def load_model(self):
        raise NotImplementedError

    def get_model(self):
        return self._model
    
    def set_model(self, model, model_type: MODEL_TYPES):
        self._model = model
        self._model._type = model_type

    def set_model_zeroshot(self, model, model_type: MODEL_TYPES):
        self._model_zeroshot = model
        self._model_zeroshot._type = model_type

    @classmethod
    def CREATE_CONFIG(cls, model_type: MODEL_TYPES,
                      test_class_json: str,
                      train_class_json: str,
                      num_classes: int,
                      ignore_value: int = -1):
        raise NotImplementedError

    def build_lr_scheduler(self, optimizer):
        raise NotImplementedError

    def build_optimizer(self):
        raise NotImplementedError
    
    def evaluate(self, dataloader: DataLoader, batch_size, device='cuda'):
        
        evaluator = self._dataset.get_evaluator()

        self._model.to(device)
        self._model.eval()

        if dataloader is None:
            dataloader = self._dataset.get_dataloader_test(batch_size=batch_size)


        predictions = []

        with torch.no_grad():
            for gts in tqdm(dataloader, desc='Testing...'):
                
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
        
        return results, predictions

    def train_lora(self, train_dataloader: DataLoader, test_dataloader: DataLoader, epochs: int, batch_size: int, writer: SummaryWriter, early_stopping: EarlyStopping, do_validation=True, evaluation_step=1, resume=False, checkpoint=None):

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
                losses, _ = self._model(batch)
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

    def evaluate_tf_ctta(self, datasets: List[Dataset], mappings: List[dict], evaluator: Evaluator, evaluators: List[Evaluator], adapter_manager: AdapterManager, domain_shift_detector: DomainShiftDetector, embeddings_orchestrator: EmbeddingsOrchestrator, list_images_path: List, list_embeddings: List, device='cuda', store_predictions=True):

        self._model.to(device)
        self._model.eval()

        images_adapters_weights = []
        predictions = []
        results_per_split = []
        cumulative_results = []

        never_adapted = True
        # Iterate over datasets
        with torch.no_grad():
            for i, (dataset, mapping, embeddings, images_path, current_evaluator) in enumerate(zip(datasets, mappings, list_embeddings, list_images_path, evaluators)):
                print(f'{i+1} of {len(datasets)} -- Dataset {dataset.get_dataset_name()} with domain {dataset.get_test_domain()}')
                
                domain_shift_detector.new_dataset()

                
                dataloader = dataset.get_dataloader_test(batch_size=1, additional_mapping=mapping)

                assert len(dataloader) == len(images_path) == len(embeddings), 'Failed!!!!'

                adapter_info = []

                for gts, image_path, image_embedding in tqdm(zip(dataloader, images_path, embeddings), desc='Testing...', total=len(dataloader)):
                    # Check if image_path is correct
                    assert image_path.split('/')[-1].split('.')[0] == gts[0]['image_name'].split('.')[0]

                    # If a domain shift is detected, trigger the adaptation using LoRAs
                    domain_shift_detector.process_image_embedding(image_embedding=image_embedding)
                    if domain_shift_detector.is_domain_shift_detected():
                        if never_adapted:
                            never_adapted = False

                        embedding_for_indexing = domain_shift_detector.get_embedding_for_indexing()
                        top_k_embeddings = embeddings_orchestrator.get_top_k_embeddings(key_embedding=embedding_for_indexing, current_domain_name=os.path.join(dataset.get_dataset_name(), dataset.get_test_domain()))
                        weights = embeddings_orchestrator.get_embeddings_weights(key_embedding=embedding_for_indexing, embeddings=top_k_embeddings)

                        # Load the adapters in the model (skip if already loaded)
                        adapters_names = []
                        for embedding_name, _ in top_k_embeddings:
                            adapter_name = adapter_manager.get_adapter_name(embedding_name=embedding_name)
                            adapters_names.append(adapter_name)
                            # Load adapter if not already loaded
                            adapter_path = adapter_manager.get_adapter_path(embedding_name=embedding_name)

                            adapter_manager.load_adapter(model=self._model, adapter_name=adapter_name, adapter_path=adapter_path)

                        assert len(adapters_names) == len(weights)

                        # Hotswap the previously created adapter with the new weights computed using the selected adapters and weights
                        #self._model.hotswap_adapter(adapters_names=adapters_names, hotswap_adapter_name='hotswap_adapter', weights=weights, combination_type='cat')
                        adapter_manager.merge_adapters(model=self._model, adapters_names=adapters_names, weights=weights)
                        domain_shift_detector.on_adaptation(top_k_embeddings, weights)
                        adapter_info.append((f'{dataset.get_dataset_name()}', dataset.get_test_domain(), ':'.join([gt['image_name'] for gt in gts]), adapters_names))
                    else:
                        adapter_info.append(())  # No adaptation performed for this image
                    
                    if never_adapted:
                        with self._model.disable_adapter():
                            preds, clip_features = self._model(gts)
                    else:
                        preds, clip_features = self._model(gts)
                        domain_shift_detector.on_prediction(preds)

                    evaluator.process(gts, preds)
                    current_evaluator.process(gts, preds)

                    if store_predictions:
                        for gt, pred in zip(gts, preds):
                            predictions.append({
                                'image_name': gt['image_name'],
                                'image': gt['image'].cpu().numpy().transpose(1, 2, 0).astype(np.uint8),
                                'pred': pred["sem_seg"].argmax(dim=0).cpu().numpy().astype(np.int16),
                                'gt': gt["sem_seg"].cpu().numpy().astype(np.int16),
                                'visualization_shape': gt['visualization_shape']
                            })
                    
                    domain_shift_detector.step() # Reset domain shift detector
                
                images_adapters_weights.append(adapter_info)
                results_per_split.append(current_evaluator.compute_metrics())
                cumulative_results.append(copy.deepcopy(evaluator).compute_metrics())


        results = evaluator.compute_metrics()
        
        return results, results_per_split, cumulative_results, predictions, images_adapters_weights

    def evaluate_tf_ctta_zeroshot_adapted(self, datasets: List[Dataset], mappings: List[dict], evaluator: Evaluator, evaluators: List[Evaluator], adapter_manager: AdapterManager, domain_shift_detector: DomainShiftDetector, embeddings_orchestrator: EmbeddingsOrchestrator, list_images_path: List, list_embeddings: List, device='cuda', store_predictions=True):

        self._model.to(device)
        self._model_zeroshot.to(device)
        self._model.eval()

        images_adapters_weights = []
        predictions = []
        results_per_split = []
        cumulative_results = []

        never_adapted = True
        # Iterate over datasets
        with torch.no_grad():
            for i, (dataset, mapping, embeddings, images_path, current_evaluator) in enumerate(zip(datasets, mappings, list_embeddings, list_images_path, evaluators)):
                print(f'{i+1} of {len(datasets)} -- Dataset {dataset.get_dataset_name()} with domain {dataset.get_test_domain()}')
                
                domain_shift_detector.new_dataset()

                
                dataloader = dataset.get_dataloader_test(batch_size=1, additional_mapping=mapping)

                assert len(dataloader) == len(images_path) == len(embeddings), 'Failed!!!!'

                adapter_info = []

                for gts, image_path, image_embedding in tqdm(zip(dataloader, images_path, embeddings), desc='Testing...', total=len(dataloader)):
                    # Check if image_path is correct
                    assert image_path.split('/')[-1].split('.')[0] == gts[0]['image_name'].split('.')[0]

                    # If a domain shift is detected, trigger the adaptation using LoRAs
                    domain_shift_detector.process_image_embedding(image_embedding=image_embedding)
                    if domain_shift_detector.is_domain_shift_detected():
                        if never_adapted:
                            never_adapted = False

                        embedding_for_indexing = domain_shift_detector.get_embedding_for_indexing()
                        top_k_embeddings = embeddings_orchestrator.get_top_k_embeddings(key_embedding=embedding_for_indexing, current_domain_name=os.path.join(dataset.get_dataset_name(), dataset.get_test_domain()))
                        weights = embeddings_orchestrator.get_embeddings_weights(key_embedding=embedding_for_indexing, embeddings=top_k_embeddings)

                        # Load the adapters in the model (skip if already loaded)
                        adapters_names = []
                        for embedding_name, _ in top_k_embeddings:
                            adapter_name = adapter_manager.get_adapter_name(embedding_name=embedding_name)
                            adapters_names.append(adapter_name)
                            # Load adapter if not already loaded
                            adapter_path = adapter_manager.get_adapter_path(embedding_name=embedding_name)

                            adapter_manager.load_adapter(model=self._model, adapter_name=adapter_name, adapter_path=adapter_path)

                        assert len(adapters_names) == len(weights)

                        # Hotswap the previously created adapter with the new weights computed using the selected adapters and weights
                        #self._model.hotswap_adapter(adapters_names=adapters_names, hotswap_adapter_name='hotswap_adapter', weights=weights, combination_type='cat')
                        adapter_manager.merge_adapters(model=self._model, adapters_names=adapters_names, weights=weights)
                        domain_shift_detector.on_adaptation(top_k_embeddings, weights)
                        adapter_info.append((f'{dataset.get_dataset_name()}', dataset.get_test_domain(), ':'.join([gt['image_name'] for gt in gts]), adapters_names))
                    else:
                        adapter_info.append(())  # No adaptation performed for this image
                    
                    if never_adapted:
                        with self._model.disable_adapter():
                            preds, clip_features = self._model(gts)
                    else:
                        clip_vis_dense_adapted, fusion_features_adapted = self._model.inference_encoder(gts)
                        clip_vis_dense_zeroshot, fusion_features_zeroshot = self._model_zeroshot.inference_encoder(gts)

                        # Do something magic
                        preds = self._model.inference_decoder(clip_vis_dense_adapted, fusion_features_adapted)
                        domain_shift_detector.on_prediction(preds)

                    evaluator.process(gts, preds)
                    current_evaluator.process(gts, preds)

                    if store_predictions:
                        for gt, pred in zip(gts, preds):
                            predictions.append({
                                'image_name': gt['image_name'],
                                'image': gt['image'].cpu().numpy().transpose(1, 2, 0).astype(np.uint8),
                                'pred': pred["sem_seg"].argmax(dim=0).cpu().numpy().astype(np.int16),
                                'gt': gt["sem_seg"].cpu().numpy().astype(np.int16),
                                'visualization_shape': gt['visualization_shape']
                            })
                    
                    domain_shift_detector.step() # Reset domain shift detector
                
                images_adapters_weights.append(adapter_info)
                results_per_split.append(current_evaluator.compute_metrics())
                cumulative_results.append(copy.deepcopy(evaluator).compute_metrics())


        results = evaluator.compute_metrics()
        
        return results, results_per_split, cumulative_results, predictions, images_adapters_weights
