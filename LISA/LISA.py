import os
import peft
import numpy as np
import cv2
import json
from torch.utils.tensorboard import SummaryWriter
from typing import List
from peft import PeftModel
import subprocess
from transformers import CLIPModel, CLIPProcessor
from PIL import Image
from tqdm import tqdm
import moviepy
from typing import Type
import re
import shutil
import matplotlib.animation as animation
import hashlib
import copy

from LISA.adatpters_managers.adapter_manager import AdapterManager
from LISA.datasets.evaluator import Evaluator, SemSegEvaluator
from LISA.domain_shift_detectors.domain_shift_detector import DomainShiftDetector
from LISA.datasets.dataset import Dataset
from LISA.models.models_types import MODEL_TYPES, SED, CATSEG, CLIP
from LISA.models.sed.sed_trainer import SedTrainer
from LISA.models.catseg.catset_trainer import CatSegTrainer
from LISA.datasets.object_categories import ObjectCategories, OCWrapper
from cat_seg.config import get_lora_modules
from LISA.configs_orchestrator import MERGING_STRATEGY
from LISA.orchestrators.semla_embeddings_orchestrator import EmbeddingsOrchestrator
from LISA.models.utils import EarlyStopping
from LISA.configs import Configs
from LISA.models.utils import ADAPTER_TYPE

import torch
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D

class LISA:
    def __init__(self, adapters_path, results_path, embeddings_path):
        self._adapters_path = adapters_path
        self._results_path = results_path
        self._embeddings_path = embeddings_path

    def evaluate(self, model_type: MODEL_TYPES, dataset: Dataset,  adapter_type: ADAPTER_TYPE = ADAPTER_TYPE.LORA, adapter_path: str = '', batch_size: int=1, save_predictions=False, make_video=False, save_subpath='', save_raw_predictions=False):
        """
        Evaluating the model for WITH or WITHOUT adapters. 
        This method can be used to implement to the ORACLE and ZERO-SHOT baselines, where:
            * oracles means where the testing is performed with an adapted trained on the same environment
            * zero-shot means where the model is tested as pre-trained, without any adapted attached
        the results are saved in a json file in the following path: 
        {Configs.RESULTS_PATH}/{model_type}/{dataset_name}/{test_domain}/{adapter_path}/{test_categories}/{save_subpath}/metrics.json
        
        :param self: Description
        :param model_type: Description
        :type model_type: MODEL_TYPES
        :param dataset: Description
        :type dataset: Dataset
        :param adapter_path: Description
        :type adapter_path: str
        :param batch_size: Description
        :type batch_size: int
        :param save_predictions: Description
        :param make_video: Description
        :param save_subpath: Description
        :param save_raw_predictions: Description
        """

        if type(model_type) == type(SED.LARGE):
            cfg = SedTrainer.CREATE_CONFIG(model_type=model_type,
                                           train_class_json=dataset.get_train_class_json(),
                                           test_class_json=dataset.get_test_class_json(),
                                           num_classes=dataset.get_train_num_classes(),
                                           ignore_value=-1)

            trainer = SedTrainer(cfg=cfg, dataset=dataset)
            trainer.load_model()

        elif type(model_type) == type(CATSEG.BIG):
            cfg = CatSegTrainer.CREATE_CONFIG(model_type=model_type,
                                              train_class_json=dataset.get_train_class_json(),
                                           test_class_json=dataset.get_test_class_json(),
                                           num_classes=dataset.get_train_num_classes(),
                                           ignore_value=-1)

            trainer = CatSegTrainer(cfg=cfg, dataset=dataset)
            trainer.load_model()

        else:
            raise ValueError('Architecture not found!!')

        if adapter_path != '':
            if adapter_type == ADAPTER_TYPE.LORA:
                adapted_model = PeftModel.from_pretrained(trainer.get_model(), 
                                                        os.path.join(self._adapters_path, model_type.value, adapter_path),
                                                        is_trainable=False)
            elif adapter_type == ADAPTER_TYPE.SIDE:
                adapter_name = f'{dataset.get_dataset_name()}/{dataset.get_train_domain()}'
                adapted_model = trainer.get_model()
                adapted_model.add_side_adapter(adapter_name=adapter_name,trainable=False)
                adapted_model.load_side_adapter(save_path=os.path.join(self._adapters_path, model_type.value, adapter_path), adapter_name=adapter_name)
                adapted_model.activate_side_adapters(adapters_names=[adapter_name], weights=[1.0])
            else:
                raise ValueError('Unknown adapter type!!')
                
            trainer.set_model(adapted_model, model_type=model_type)
        
        dataloader = dataset.get_dataloader_test(batch_size=batch_size)
        results, predictions = trainer.evaluate(dataloader=dataloader, batch_size=batch_size)
        save_path = os.path.join(self._results_path, model_type.value, dataset.get_dataset_name(), dataset.get_test_domain(), adapter_path, dataset.get_categories().value['name'], save_subpath)
        os.makedirs(save_path, exist_ok=True)

        with open(os.path.join(save_path, 'metrics.json'), 'w') as f:
            json.dump(results, f)
        
        if save_predictions or make_video:
            LISA.SAVE_PREDICTIONS(save_path=save_path, predictions=predictions, object_categories=dataset.get_categories(), test_domain=dataset.get_test_domain(), fps=dataset.get_fps(), make_video=make_video, save_predictions=save_predictions, save_raw_predictions=save_raw_predictions)


        return results, predictions

    def evaluate_image_adaptation(self, model_type: MODEL_TYPES, clip_type: MODEL_TYPES, orchestrator: EmbeddingsOrchestrator, adapter_path: str, dataset: Dataset, adapter_manager: AdapterManager, save_predictions=False, make_video=False, save_subpath=''):
        """
        This method evaluates the model for image-adaptation (like SemLA), 
        where the model is adapted for each image by using the similarity between the CLIP embedding of the image and the CLIP embedding of the training images.
        The results are saved in a json file in the following path: 
        {Configs.RESULTS_PATH}/{model_type}/{dataset_name}/{test_domain}/{name of the orchestrator}/{clip_type}/{test_categories}/{save_subpath}/metrics.json

        :param self: Description
        :param model_type: Description
        :type model_type: MODEL_TYPES
        :param clip_type: Description
        :type clip_type: MODEL_TYPES
        :param orchestrator: Description
        :type orchestrator: EmbeddingsOrchestrator
        :param adapter_path: Description
        :type adapter_path: str
        :param dataset: Description
        :type dataset: Dataset
        :param save_predictions: Description
        :param make_video: Description
        :param save_subpath: Description
        """
        if type(model_type) == type(SED.LARGE):
            cfg = SedTrainer.CREATE_CONFIG(model_type=model_type,
                                           train_class_json=dataset.get_train_class_json(),
                                           test_class_json=dataset.get_test_class_json(),
                                           num_classes=dataset.get_train_num_classes(),
                                           ignore_value=-1)

            trainer = SedTrainer(cfg=cfg, dataset=dataset)
            trainer.load_model()

        elif type(model_type) == type(CATSEG.BIG):
            cfg = CatSegTrainer.CREATE_CONFIG(model_type=model_type,
                                              train_class_json=dataset.get_train_class_json(),
                                              test_class_json=dataset.get_test_class_json(),
                                              num_classes=dataset.get_train_num_classes(),
                                              ignore_value=-1)

            trainer = CatSegTrainer(cfg=cfg, dataset=dataset)
            trainer.load_model()
                
        else:
            raise ValueError('Architecture not found!!')
        
        if adapter_path == '':
            raise ValueError('adapter_path cannot be empty, please give a valid path to load "default" adapter')
        
        peft_model = PeftModel.from_pretrained(trainer.get_model(), 
                                                os.path.join(self._adapters_path, model_type.value, adapter_path),
                                                is_trainable=False)
        trainer.set_model(peft_model, model_type=model_type)

        # Compute embeddings for all images
        embeddings = orchestrator.CALCULATE_EMBEDDINGS_INFERENCE(clip_type=clip_type,
                                          images_path=dataset.get_test_images_path(), dataset=dataset, dataloader=dataset.get_dataloader_test(batch_size=1))
        
        dataloader = dataset.get_dataloader_test(batch_size=1)
        results, predictions, inference_adapters = trainer.evaluate_image_adaptation(images_path=dataset.get_test_images_path(), embeddings=embeddings, orchestrator=orchestrator, adapter_manager=adapter_manager, dataloader=dataloader)

        save_path = os.path.join(self._results_path, model_type.value, dataset.get_dataset_name(), dataset.get_test_domain(), 
                                 orchestrator.get_name(), 
                                 clip_type.name,
                                 dataset.get_categories().value['name'],
                                 save_subpath)
        
        os.makedirs(save_path, exist_ok=True)

        with open(os.path.join(save_path, 'metrics.json'), 'w') as f:
            json.dump(results, f)

        with open(os.path.join(save_path, 'inference_adapters.json'), 'w') as f:
            json.dump(inference_adapters, f, indent=4)
        
        if save_predictions or make_video:
            LISA.SAVE_PREDICTIONS(save_path=save_path, predictions=predictions, object_categories=dataset.get_categories(), test_domain=dataset.get_test_domain(), fps=dataset.get_fps(), make_video=make_video, save_predictions=save_predictions)

        return results, predictions
    
    def train_adapter(self, model_type: MODEL_TYPES, dataset: Dataset, epochs: int, batch_size: int, early_stopping: EarlyStopping, adapter_type: ADAPTER_TYPE = ADAPTER_TYPE.LORA, do_validation=True, evaluation_step=1, resume: bool = False, save_subpath: str = '', skip_existing: bool=False):
        """
        This method trains new LoRAs adapters for the given model and dataset. 
        The new adapters are saved in the following path:
        {Configs.ADAPTERS_PATH}/{model_type}/{dataset_name}/{train_domain}/{train_categories}/{save_subpath}
        
        
        :param self: Description
        :param model_type: Description
        :type model_type: MODEL_TYPES
        :param dataset: Description
        :type dataset: Dataset
        :param epochs: Description
        :type epochs: int
        :param batch_size: Description
        :type batch_size: int
        :param do_validation: Description
        :param evaluation_step: Description
        :param save_subpath: Description
        :type save_subpath: str
        :param skip_existing: Description
        :type skip_existing: bool
        """
        save_path=os.path.join(self._adapters_path, model_type.value, dataset.get_dataset_name(), dataset.get_train_domain(), dataset.get_categories().value['name'], adapter_type.value, save_subpath)
        
        if skip_existing and not resume and (os.path.exists(os.path.join(save_path, 'adapter_config.json')) or os.path.exists(os.path.join(save_path, 'side_adapter.pth'))):
            print(f'Skipping training for {dataset.get_train_domain()}')
            return
        
        checkpoint = None
        
        if resume:
            print('Trying to resume training...')
            if not os.path.exists(os.path.join(save_path, 'checkpoint.pth')):
                    
                    print('Some file are missing, train from scratch!')
                    # Start training from scratch, so resume must be false
                    resume = False
            else:

                checkpoint = torch.load(os.path.join(save_path, 'checkpoint.pth'))

                assert checkpoint['epochs'] < epochs, 'The number of epochs must be greather than the epochs previously trained in the checkpoint!'
                epochs = epochs - checkpoint['epochs']
                print(f'All file found, resume training for {epochs} epochs!')
        
        if type(model_type) == type(SED.LARGE):
            cfg = SedTrainer.CREATE_CONFIG(model_type=model_type, 
                                           train_class_json=dataset.get_train_class_json(),
                                           test_class_json=dataset.get_test_class_json(),
                                           num_classes=dataset.get_train_num_classes(),
                                           ignore_value=-1)

            trainer = SedTrainer(cfg=cfg, dataset=dataset)
            trainer.load_model()
            model = trainer.get_model()

            # Set the adapter
            # LoRA adapter
            if adapter_type == ADAPTER_TYPE.LORA or adapter_type == ADAPTER_TYPE.LORA_ENCODER:
                if adapter_type == ADAPTER_TYPE.LORA:
                    target_modules = [n for n, p in model.named_modules() if 'clip_model.transformer' not in n and type(p) == torch.nn.Linear]
                elif adapter_type == ADAPTER_TYPE.LORA_ENCODER:
                    target_modules = [n for n, p in model.named_modules() if 'clip_model.visual' in n and type(p) == torch.nn.Linear]

                # Train from scratch
                if not resume:

                    lora_config = peft.LoraConfig(r=8, lora_alpha=16, target_modules=target_modules)
                    adapted_model = peft.get_peft_model(model, lora_config)
                    adapted_model.print_trainable_parameters()
                
                # Resume
                else:
                    adapted_model = PeftModel.from_pretrained(model, save_path, is_trainable=True)
                    adapted_model.print_trainable_parameters()
            
            # SIDE adapter
            elif adapter_type == ADAPTER_TYPE.LORA_ENCODER:
                raise NotImplementedError('LORA_ENCODER adapter type is not supported for training!!')
                adapter_name = f'{dataset.get_dataset_name()}/{dataset.get_train_domain()}'
                adapted_model = model
                adapted_model.freeze_entire_model()
                adapted_model.add_side_adapter(adapter_name=adapter_name, trainable=True)
                
                if resume:
                    adapted_model.load_side_adapter(save_path=save_path, adapter_name=adapter_name)
                
                adapted_model.activate_side_adapters(adapters_names=[adapter_name], weights=[1.0])
                adapted_model.print_trainable_parameters()
                
        elif type(model_type) == type(CATSEG.LARGE):
            cfg = CatSegTrainer.CREATE_CONFIG(model_type=model_type, 
                                            train_class_json=dataset.get_train_class_json(),
                                            test_class_json=dataset.get_test_class_json(),
                                            num_classes=dataset.get_train_num_classes(),
                                            ignore_value=-1)

            trainer = CatSegTrainer(cfg=cfg, dataset=dataset)
            trainer.load_model()
            model = trainer.get_model()

            if adapter_type == ADAPTER_TYPE.LORA or adapter_type == ADAPTER_TYPE.LORA_ENCODER:
                if adapter_type == ADAPTER_TYPE.LORA:
                    target_modules = [n for n, p in model.named_modules() if 'clip_model.transformer' not in n and type(p) == torch.nn.Linear]
                elif adapter_type == ADAPTER_TYPE.LORA_ENCODER:
                    target_modules = [n for n, p in model.named_modules() if 'clip_model.visual' in n and type(p) == torch.nn.Linear]

                # Train from scratch
                if not resume:

                    lora_config = peft.LoraConfig(r=8, lora_alpha=16, target_modules=target_modules)
                    adapted_model = peft.get_peft_model(model, lora_config)
                    adapted_model.print_trainable_parameters()
                
                # Resume
                else:
                    adapted_model = PeftModel.from_pretrained(model, save_path, is_trainable=True)
                    adapted_model.print_trainable_parameters()
            
                # Train from scratch
                if not resume:

                    lora_config = peft.LoraConfig(r=8, lora_alpha=16, target_modules=target_modules)
                    adapted_model = peft.get_peft_model(model, lora_config)
                    adapted_model.print_trainable_parameters()
                
                # Resume
                else:
                    adapted_model = PeftModel.from_pretrained(model, save_path, is_trainable=True)
                    adapted_model.print_trainable_parameters()
            else:
                raise ValueError('Unknown adapter type!!')

        else:
            raise ValueError('Unknown model architecture!')


        trainer.set_model(adapted_model, model_type=model_type)
                
        train_dataloader = dataset.get_dataloader_train(batch_size=batch_size)
        test_dataloader = dataset.get_dataloader_test(batch_size=1)

        os.makedirs(save_path, exist_ok=True)

        writer = SummaryWriter(log_dir=save_path)

        if adapter_type == ADAPTER_TYPE.LORA or adapter_type == ADAPTER_TYPE.LORA_ENCODER:
            trained_epochs, optimizer, scheduler = trainer.train_lora(train_dataloader=train_dataloader,
                                        test_dataloader=test_dataloader,
                                        epochs=epochs, batch_size=batch_size,
                                        writer=writer,
                                        do_validation=do_validation,
                                        evaluation_step=evaluation_step,
                                        resume=resume,
                                        checkpoint=checkpoint,
                                        early_stopping=early_stopping)
            adapted_model.save_pretrained(save_directory=save_path)

        elif adapter_type == ADAPTER_TYPE.SIDE:
            raise NotImplementedError('SIDE adapter type is not supported for training!!')
            trained_epochs, optimizer, scheduler = trainer.train_side_adapter(train_dataloader=train_dataloader,
                                        test_dataloader=test_dataloader,
                                        epochs=epochs, batch_size=batch_size,
                                        writer=writer,
                                        do_validation=do_validation,
                                        evaluation_step=evaluation_step,
                                        resume=resume,
                                        checkpoint=checkpoint,
                                        early_stopping=early_stopping)
            adapted_model.save_side_adapter(save_path=save_path, adapter_name=f'{dataset.get_dataset_name()}/{dataset.get_train_domain()}')       

        # Save optimizer, scheduler, and number of epochs
        checkpoint = {
            'epochs': trained_epochs if not resume else trained_epochs + checkpoint['epochs'], 
            'optimizer': optimizer.state_dict(),
            'lr_scheduler': scheduler.state_dict()
        }
        torch.save(checkpoint, os.path.join(save_path, 'checkpoint.pth'))

    
    def compute_embeddings(self, model_type: MODEL_TYPES, dataset: Dataset, embeddings_orchestrator_cls: Type[EmbeddingsOrchestrator], save_subpath=''):
        """
        Method for computinh the embeddings using for adapter indexing.
        The aggregated embedding (obtained by averaging all the embeddings of the training images in the dataset) is saved in the following path:
        {Configs.EMBEDDINGS_PATH}/{model_type}/{dataset_name}/{train_domain}/{save_subpath}/embeddings.npz

        :param self: Description
        :param model_type: Description
        :type model_type: MODEL_TYPES
        :param dataset: Description
        :type dataset: Dataset
        :param embeddings_orchestrator_cls: Description
        :type embeddings_orchestrator_cls: Type[EmbeddingsOrchestrator]
        :param save_subpath: Description
        """
        save_path=os.path.join(self._embeddings_path, model_type.value, dataset.get_dataset_name(), dataset.get_train_domain(), embeddings_orchestrator_cls.ORCHESTRATOR_TYPE(), save_subpath)

        embeddings = embeddings_orchestrator_cls.CALCULATE_EMBEDDINGS(clip_type=model_type,
                                          images_path=dataset.get_train_images_path(), dataset=dataset, dataloader=dataset.get_dataloader_train(batch_size=1))
        os.makedirs(save_path, exist_ok=True)

        if isinstance(embeddings, np.ndarray):
            np.savez(os.path.join(save_path, 'embeddings.npz'), embeddings)
        elif isinstance(embeddings, dict):
            for key, value in embeddings.items():
                np.savez(os.path.join(save_path, f'{key}.npz'), value)
        return embeddings
    
    def evaluate_tf_ctta(self, model_type: MODEL_TYPES, adapter_type: ADAPTER_TYPE, object_categories: OCWrapper, datasets: List[Dataset], adapter_manager: AdapterManager, domain_shift_detector: DomainShiftDetector, clip_type: MODEL_TYPES, embeddings_orchestrator: EmbeddingsOrchestrator, default_adapter_path: str = '', batch_size: int=1, embeddings=None, save_predictions=False, make_video=False, trainer=None, save_subpath='', skip_existing=False, plot_object_embeddings: bool = False, save_raw_predictions: bool = False):
        """
        Evaluating the model for training-free continual test-time adaptation.
        This method takes in inputs a list of datasets, the object categories to be used during testing/adaptation, a domain shift detector, and an embedding orchestrator.
        The results are saved folder in {Configs.RESULTS_PATH}/{model_type}/tf_ctta/{embedding_orchestrator_name}/{domain_shift_detector_name}/{save_subpath}
        
        :param self: Description
        :param model_type: Description
        :type model_type: MODEL_TYPES
        :param adapter_type: Description
        :type adapter_type: ADAPTER_TYPE
        :param dataset: Description
        :type dataset: Dataset
        :param adapter_path: Description
        :type adapter_path: str
        :param batch_size: Description
        :type batch_size: int
        :param save_predictions: Description
        :param make_video: Description
        :param save_subpath: Description
        """
        
        
        # This list will contain all the unique labels across all datasets
        unique_labels = []
        # This list will contain all the unique colors across all datasets
        unique_colors = []
        # This list will contain all the mappings for the dataloaders for each dataset
        mappings = []

        if type(object_categories) == type(ObjectCategories.UNION):
            
            # Select the labels for the model
            categories = [d.get_categories() for d in datasets]

            # Setup the values in the object categories
            for category in categories:
                mapping = {}
                for index, label in enumerate(category.value['categories']):
                    if label not in unique_labels:
                        unique_labels.append(label)
                        unique_colors.append(category.value['colors'][category.value['categories'].index(label)])
                    mapping[index] = unique_labels.index(label)
                mappings.append(mapping)
            
            # Insert the new label space in the object categories UNION
            object_categories.UNION.value['categories'] = unique_labels
            object_categories.UNION.value['colors'] = unique_colors
            object_categories.UNION.value['mappings'] = mappings

            # Save json with labels on disk
            # The path is content-addressed (hash of the labels), so concurrent jobs with the
            # same label set share this file. Skip if already present, and write atomically
            # (temp file + rename) so a concurrent reader never sees a truncated/empty file.
            json_path_categories = os.path.join(os.path.dirname(__file__), 'datasets', 'object_categories_files', 'dynamically_created', f'{hashlib.md5(" ".join(unique_labels).encode()).hexdigest()}.json' )
            if not os.path.exists(json_path_categories):
                tmp_path = f'{json_path_categories}.{os.getpid()}.tmp'
                with open(tmp_path, 'w') as f:
                    json.dump(unique_labels, f)
                os.replace(tmp_path, json_path_categories)
        
        #elif type(object_categories) == type(ObjectCategories.SEPARATELY):
            # In this case we don't need to create a new label space, because each dataset will be tested with its own label space, without merging the labels of the different datasets together.
            
        else:
            raise ValueError('Invalid object categories for tf-ctta!!')
        
        if trainer == None:
            if type(model_type) == type(SED.LARGE):
                cfg = SedTrainer.CREATE_CONFIG(model_type=model_type, 
                                            train_class_json=json_path_categories,
                                            test_class_json=json_path_categories,
                                            num_classes=len(unique_labels),
                                            ignore_value=-1)

                trainer = SedTrainer(cfg=cfg, dataset=None)
                trainer.load_model()

            elif type(model_type) == type(CATSEG.BIG):
                cfg = CatSegTrainer.CREATE_CONFIG(model_type=model_type,
                train_class_json=json_path_categories,
                                            test_class_json=json_path_categories,
                                            num_classes=len(unique_labels),
                                            ignore_value=-1)

                trainer = CatSegTrainer(cfg=cfg, dataset=None)
                trainer.load_model()

            else:
                raise ValueError('Architecture not found!!')
                    
            if adapter_type == ADAPTER_TYPE.LORA:
                if default_adapter_path == '':
                    raise ValueError('default_adapter_path cannot be empty, please give a valid path to load "default" adapter')
                
                adapted_model = PeftModel.from_pretrained(trainer.get_model(), 
                                                        os.path.join(self._adapters_path, model_type.value, default_adapter_path),
                                                        is_trainable=False)
                
                
            elif adapter_type == ADAPTER_TYPE.SIDE:
                adapted_model = trainer.get_model()
            else:
                raise ValueError('Unknown adapter type!!')
            
            trainer.set_model(adapted_model, model_type=model_type)

        save_path = os.path.join(self._results_path, model_type.value, 'tf_ctta', 
                                 embeddings_orchestrator.get_name(), 
                                 domain_shift_detector.get_name(),
                                 object_categories.value['name'],
                                 save_subpath)
        
        if skip_existing and os.path.exists(os.path.join(save_path, 'metrics.json')):
            print('Skipped testing tf_ctta!!')
            return {}, {}, trainer, None

        images_path = [d.get_test_images_path() for d in datasets]

        # Compute embeddings for all images
        if embeddings is None:
            assert len(datasets) == len(images_path), 'The number of datasets must be equal to the number of images path lists!!'
            embeddings = [embeddings_orchestrator.CALCULATE_EMBEDDINGS_INFERENCE(clip_type=clip_type, images_path=imgs, dataset=dataset, dataloader=dataloader) for imgs, dataset, dataloader in zip(images_path, datasets, [d.get_dataloader_test(batch_size=1) for d in datasets])]

        if plot_object_embeddings:
            for dataset, embs, dataloader in zip(datasets, embeddings, [d.get_dataloader_test(batch_size=1) for d in datasets]):
                LISA.PLOT_OBJECT_EMBEDDINGS(embeddings=embs, dataloader=dataloader, dataset=dataset)

        # Evaluator for the entire sequence
        evaluator = SemSegEvaluator(categories=unique_labels, ignore_label=-1)

        # Evaluators for each split
        evaluators = [SemSegEvaluator(categories=unique_labels, ignore_label=-1) for _ in datasets]
        
        results, results_per_split, cumulative_results, predictions, inference_adapters = trainer.evaluate_tf_ctta(
            datasets=datasets, 
            mappings=mappings, 
            evaluator=evaluator,
            adapter_manager=adapter_manager,
            evaluators=evaluators,
            list_images_path=images_path, 
            domain_shift_detector=domain_shift_detector,
            list_embeddings=embeddings, 
            embeddings_orchestrator=embeddings_orchestrator,
            store_predictions=(make_video or save_predictions or save_raw_predictions),
        )

        
        
        os.makedirs(save_path, exist_ok=True)

        with open(os.path.join(save_path, 'metrics.json'), 'w') as f:
            json.dump(results, f)
        
        for i, (dataset, r_split) in enumerate(zip(datasets, results_per_split)):
            with open(os.path.join(save_path, f'{i:03d}_metrics_{dataset.get_dataset_name()}.json'), 'w') as f:
                json.dump(r_split, f)
        
        for i, (dataset, r_split) in enumerate(zip(datasets, cumulative_results)):
            with open(os.path.join(save_path, f'{i:03d}_metrics_{dataset.get_dataset_name()}_cumulative.json'), 'w') as f:
                json.dump(r_split, f)

        with open(os.path.join(save_path, 'info.json'), 'w') as f:
            json.dump({
                "inference_adapters": inference_adapters,
                'datasets': [(d.get_dataset_name(), d.get_test_domain()) for d in datasets],
            }, f, indent=4)
        
        # Save per-frame signal log if the detector supports it
        if hasattr(domain_shift_detector, 'get_signal_log'):
            signal_log = domain_shift_detector.get_signal_log()
            if signal_log:
                with open(os.path.join(save_path, 'signals.json'), 'w') as f:
                    json.dump(signal_log, f)

        # Save semantic class log if S4 is active
        for signal in getattr(domain_shift_detector, '_signals', []):
            if hasattr(signal, 'get_semantic_log'):
                semantic_log = signal.get_semantic_log()
                if semantic_log:
                    with open(os.path.join(save_path, 'semantic_log.json'), 'w') as f:
                        json.dump(semantic_log, f)
        
        with open(os.path.join(save_path, 'datasets.json'), 'w') as f:
            json.dump([(d.get_dataset_name(), d.get_test_domain(), d.get_categories().value['name']) for d in datasets], f, indent=4)
        
        if save_predictions or make_video or save_raw_predictions:
            LISA.SAVE_PREDICTIONS(save_path=save_path, predictions=predictions, object_categories=object_categories, test_domain=f'{object_categories.value["name"]}', fps=5, make_video=make_video, save_predictions=save_predictions, save_raw_predictions=save_raw_predictions)

        return results, predictions, trainer, embeddings

    def evaluate_tf_ctta_zeroshot_adapted(self, model_type: MODEL_TYPES, adapter_type: ADAPTER_TYPE, object_categories: OCWrapper, datasets: List[Dataset], adapter_manager: AdapterManager, domain_shift_detector: DomainShiftDetector, clip_type: MODEL_TYPES, embeddings_orchestrator: EmbeddingsOrchestrator, default_adapter_path: str = '', batch_size: int=1, embeddings=None, save_predictions=False, make_video=False, trainer=None, save_subpath='', skip_existing=False, plot_object_embeddings: bool = False, save_raw_predictions: bool = False):
        """
        Evaluating the model for training-free continual test-time adaptation.
        This method takes in inputs a list of datasets, the object categories to be used during testing/adaptation, a domain shift detector, and an embedding orchestrator.
        The results are saved folder in {Configs.RESULTS_PATH}/{model_type}/tf_ctta_zeroshot_adapted/{embedding_orchestrator_name}/{domain_shift_detector_name}/{save_subpath}
        
        :param self: Description
        :param model_type: Description
        :type model_type: MODEL_TYPES
        :param adapter_type: Description
        :type adapter_type: ADAPTER_TYPE
        :param dataset: Description
        :type dataset: Dataset
        :param adapter_path: Description
        :type adapter_path: str
        :param batch_size: Description
        :type batch_size: int
        :param save_predictions: Description
        :param make_video: Description
        :param save_subpath: Description
        """
        
        
        # This list will contain all the unique labels across all datasets
        unique_labels = []
        # This list will contain all the unique colors across all datasets
        unique_colors = []
        # This list will contain all the mappings for the dataloaders for each dataset
        mappings = []

        if type(object_categories) == type(ObjectCategories.UNION):
            
            # Select the labels for the model
            categories = [d.get_categories() for d in datasets]

            # Setup the values in the object categories
            for category in categories:
                mapping = {}
                for index, label in enumerate(category.value['categories']):
                    if label not in unique_labels:
                        unique_labels.append(label)
                        unique_colors.append(category.value['colors'][category.value['categories'].index(label)])
                    mapping[index] = unique_labels.index(label)
                mappings.append(mapping)
            
            # Insert the new label space in the object categories UNION
            object_categories.UNION.value['categories'] = unique_labels
            object_categories.UNION.value['colors'] = unique_colors
            object_categories.UNION.value['mappings'] = mappings

            # Save json with labels on disk
            # The path is content-addressed (hash of the labels), so concurrent jobs with the
            # same label set share this file. Skip if already present, and write atomically
            # (temp file + rename) so a concurrent reader never sees a truncated/empty file.
            json_path_categories = os.path.join(os.path.dirname(__file__), 'datasets', 'object_categories_files', 'dynamically_created', f'{hashlib.md5(" ".join(unique_labels).encode()).hexdigest()}.json' )
            if not os.path.exists(json_path_categories):
                tmp_path = f'{json_path_categories}.{os.getpid()}.tmp'
                with open(tmp_path, 'w') as f:
                    json.dump(unique_labels, f)
                os.replace(tmp_path, json_path_categories)
        
        #elif type(object_categories) == type(ObjectCategories.SEPARATELY):
            # In this case we don't need to create a new label space, because each dataset will be tested with its own label space, without merging the labels of the different datasets together.
            
        else:
            raise ValueError('Invalid object categories for tf-ctta!!')
        
        if trainer == None:
            if type(model_type) == type(SED.LARGE):
                cfg = SedTrainer.CREATE_CONFIG(model_type=model_type, 
                                            train_class_json=json_path_categories,
                                            test_class_json=json_path_categories,
                                            num_classes=len(unique_labels),
                                            ignore_value=-1)

                trainer = SedTrainer(cfg=cfg, dataset=None)
                trainer.load_model()

            elif type(model_type) == type(CATSEG.BIG):
                cfg = CatSegTrainer.CREATE_CONFIG(model_type=model_type,
                train_class_json=json_path_categories,
                                            test_class_json=json_path_categories,
                                            num_classes=len(unique_labels),
                                            ignore_value=-1)

                trainer = CatSegTrainer(cfg=cfg, dataset=None)
                trainer.load_model()

            else:
                raise ValueError('Architecture not found!!')
                    
            if adapter_type == ADAPTER_TYPE.LORA:
                if default_adapter_path == '':
                    raise ValueError('default_adapter_path cannot be empty, please give a valid path to load "default" adapter')
                
                zeroshot_model = copy.deepcopy(trainer.get_model())
                adapted_model = PeftModel.from_pretrained(trainer.get_model(), 
                                                        os.path.join(self._adapters_path, model_type.value, default_adapter_path),
                                                        is_trainable=False)
                
                
            elif adapter_type == ADAPTER_TYPE.SIDE:
                adapted_model = trainer.get_model()
            else:
                raise ValueError('Unknown adapter type!!')
            
            trainer.set_model_zeroshot(zeroshot_model, model_type=model_type)
            trainer.set_model(adapted_model, model_type=model_type)

        save_path = os.path.join(self._results_path, model_type.value, 'tf_ctta_zeroshot_adapted', 
                                 embeddings_orchestrator.get_name(), 
                                 domain_shift_detector.get_name(),
                                 object_categories.value['name'],
                                 save_subpath)
        
        if skip_existing and os.path.exists(os.path.join(save_path, 'metrics.json')):
            print('Skipped testing tf_ctta!!')
            return {}, {}, trainer, None

        images_path = [d.get_test_images_path() for d in datasets]

        # Compute embeddings for all images
        if embeddings is None:
            assert len(datasets) == len(images_path), 'The number of datasets must be equal to the number of images path lists!!'
            embeddings = [embeddings_orchestrator.CALCULATE_EMBEDDINGS_INFERENCE(clip_type=clip_type, images_path=imgs, dataset=dataset, dataloader=dataloader) for imgs, dataset, dataloader in zip(images_path, datasets, [d.get_dataloader_test(batch_size=1) for d in datasets])]

        if plot_object_embeddings:
            for dataset, embs, dataloader in zip(datasets, embeddings, [d.get_dataloader_test(batch_size=1) for d in datasets]):
                LISA.PLOT_OBJECT_EMBEDDINGS(embeddings=embs, dataloader=dataloader, dataset=dataset)

        # Evaluator for the entire sequence
        evaluator = SemSegEvaluator(categories=unique_labels, ignore_label=-1)

        # Evaluators for each split
        evaluators = [SemSegEvaluator(categories=unique_labels, ignore_label=-1) for _ in datasets]
        
        results, results_per_split, cumulative_results, predictions, inference_adapters = trainer.evaluate_tf_ctta_zeroshot_adapted(
            datasets=datasets, 
            mappings=mappings, 
            evaluator=evaluator,
            adapter_manager=adapter_manager,
            evaluators=evaluators,
            list_images_path=images_path, 
            domain_shift_detector=domain_shift_detector,
            list_embeddings=embeddings, 
            embeddings_orchestrator=embeddings_orchestrator,
            store_predictions=(make_video or save_predictions or save_raw_predictions),
        )

        
        
        os.makedirs(save_path, exist_ok=True)

        with open(os.path.join(save_path, 'metrics.json'), 'w') as f:
            json.dump(results, f)
        
        for i, (dataset, r_split) in enumerate(zip(datasets, results_per_split)):
            with open(os.path.join(save_path, f'{i:03d}_metrics_{dataset.get_dataset_name()}.json'), 'w') as f:
                json.dump(r_split, f)
        
        for i, (dataset, r_split) in enumerate(zip(datasets, cumulative_results)):
            with open(os.path.join(save_path, f'{i:03d}_metrics_{dataset.get_dataset_name()}_cumulative.json'), 'w') as f:
                json.dump(r_split, f)

        with open(os.path.join(save_path, 'info.json'), 'w') as f:
            json.dump({
                "inference_adapters": inference_adapters,
                'datasets': [(d.get_dataset_name(), d.get_test_domain()) for d in datasets],
            }, f, indent=4)
        
        # Save per-frame signal log if the detector supports it
        if hasattr(domain_shift_detector, 'get_signal_log'):
            signal_log = domain_shift_detector.get_signal_log()
            if signal_log:
                with open(os.path.join(save_path, 'signals.json'), 'w') as f:
                    json.dump(signal_log, f)

        # Save semantic class log if S4 is active
        for signal in getattr(domain_shift_detector, '_signals', []):
            if hasattr(signal, 'get_semantic_log'):
                semantic_log = signal.get_semantic_log()
                if semantic_log:
                    with open(os.path.join(save_path, 'semantic_log.json'), 'w') as f:
                        json.dump(semantic_log, f)
        
        with open(os.path.join(save_path, 'datasets.json'), 'w') as f:
            json.dump([(d.get_dataset_name(), d.get_test_domain(), d.get_categories().value['name']) for d in datasets], f, indent=4)
        
        if save_predictions or make_video or save_raw_predictions:
            LISA.SAVE_PREDICTIONS(save_path=save_path, predictions=predictions, object_categories=object_categories, test_domain=f'{object_categories.value["name"]}', fps=5, make_video=make_video, save_predictions=save_predictions, save_raw_predictions=save_raw_predictions)

        return results, predictions, trainer, embeddings
        
    def monitor_domain_shift_detector(self, datasets: List[Dataset], domain_shift_detector: DomainShiftDetector, embeddings_orchestrator: EmbeddingsOrchestrator, indicators_number=1, interval=50, save_subpath='', file_name='video', make_video=True):
        
        save_path = os.path.join(Configs.DOMAIN_SHIFT_DETECTION_VIDEOS_PATH, save_subpath)
        os.makedirs(save_path, exist_ok=True)
        
        datasets_embeddings = [embeddings_orchestrator.CALCULATE_EMBEDDINGS_INFERENCE(clip_type=CLIP.OPENAI_ViTL, images_path=d.get_test_images_path(), dataset=d, dataloader=d.get_dataloader_test(batch_size=1)) for d in datasets]
        
        fig, axs = plt.subplots(1 + indicators_number, gridspec_kw={'height_ratios': [4] + [1 for _ in range(indicators_number)]})
        #fig.suptitle('Vertically stacked subplots')
        colors = list(mcolors.CSS4_COLORS.values())[5:]
        
        axs[0].xaxis.set_visible(False)
        axs[0].yaxis.set_visible(False)

        acc = 0
        lines = []
        for d_num, dataset in enumerate(datasets):
            for i in range(indicators_number):
                axs[1+i].axvline(x=acc, color=colors[d_num], ls='--', lw=1)
            lines.append(Line2D([0], [0], color=colors[d_num], lw=1, ls='--'))
            acc += len(dataset.get_test_images_path())
            
        lines.append(Line2D([0], [0], color='red', lw=1, ls='dashdot'))    
        fig.legend(lines, [f'{dataset.get_dataset_name()} - {dataset.get_test_domain()}' for dataset in datasets] + ['Triggered adaptation'])


        

        
        accumulated_containers = []
        accumulated_indicators = []
        shifts = []
        for dataset, embeddings in zip(datasets, datasets_embeddings):
            domain_shift_detector.new_dataset()

            images_path = dataset.get_test_images_path()
            assert len(embeddings) == len(images_path)

            for embedding, image_path in tqdm(list(zip(embeddings, images_path)), total=len(embeddings), desc=f'Inferencing in {dataset.get_dataset_name()} - {dataset.get_test_domain()}'):
                domain_shift_detector.process_image_embedding(image_embedding=embedding)

                
                indicators = domain_shift_detector.get_indicators()
                if make_video:
                    art = axs[0].imshow(cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB))
                    containers = [art]

                accumulated_indicators.append(indicators)

                np_indicatoros = np.array(accumulated_indicators)

                if domain_shift_detector.is_domain_shift_detected():
                    shifts.append(np_indicatoros.shape[0])

                if make_video:
                    for i in range(indicators_number):
                        
                        art, = axs[1+i].plot(range(np_indicatoros.shape[0]), np_indicatoros.T[i], color=colors[len(datasets)+i])
                        containers.append(art)

                        if len(shifts) > 0:
                            for shift in shifts:
                                art = axs[1+i].axvline(x=shift, color='red', ls='dashdot', lw=1, animated=True)
                                containers.append(art)
                
                    accumulated_containers.append(containers)
                
            
            domain_shift_detector.step() 
        
        if make_video:
            print('Generating video...')
            ani = animation.ArtistAnimation(fig=fig, artists=accumulated_containers, interval=interval, blit=True)
            ani.save(filename=os.path.join(save_path, f'{file_name}.mp4'), writer="ffmpeg")
        
        else:
            
            for i in range(indicators_number):
                plt.close()
                fig, ax = plt.subplots(figsize=(6, 2))
                colors = list(mcolors.CSS4_COLORS.values())[5:]
    
                acc = 0
                lines = []
                if len(datasets) > 1:
                    for d_num, dataset in enumerate(datasets):
                        for i in range(indicators_number):
                            ax.axvline(x=acc, color=colors[d_num], ls='--', lw=1)
                            lines.append(Line2D([0], [0], color=colors[d_num], lw=1, ls='--'))
                            acc += len(dataset.get_test_images_path())

                lines.append(Line2D([0], [0], color='blue', lw=1))     
                lines.append(Line2D([0], [0], color='red', lw=1, ls='dashdot'))  
                 
                    
                ax.plot(range(0, 1500), np_indicatoros.T[i][0:1500], color='blue')

                if len(shifts) > 0:
                    for shift in shifts:
                        if shift <= 0 or shift > 1500:
                            continue
                        ax.axvline(x=shift, color='red', ls='dashdot', lw=1, animated=True)
                
                if len(datasets) > 1:
                    fig.legend(lines, [f'{dataset.get_dataset_name()} - {dataset.get_test_domain()}' for dataset in datasets] + ['Cosine similarity', 'Triggered adaptation'])
                else:
                    pass
                    #fig.legend(lines, ['Cosine similarity', 'Adaptation'])
                ax.set_yticks([])
                plt.xlabel('Frames')
                fig.tight_layout()

                plt.savefig(os.path.join(save_path, f'indicator_{i}.png'), dpi=600)
                print(shifts)

    
    @staticmethod
    def PLOT_OBJECT_EMBEDDINGS(embeddings: List, dataloader: torch.utils.data.DataLoader, dataset: Dataset, output_base_dir: str = None):
        """
        Saves to disk the RGB image, colorized GT segmentation map, and per-label binary masks
        for each image processed by ObjectEmbeddingsOrchestrator.CALCULATE_EMBEDDINGS_INFERENCE.

        The output tree is::

            <output_base_dir>/<image_stem>/
                image.png                    - original RGB image
                gt.png                       - colorized semantic segmentation GT
                mask_<id:03d>_<label>.png    - binary mask for each label present in the GT

        :param embeddings: per-image list returned by CALCULATE_EMBEDDINGS_INFERENCE (one entry per image)
        :param dataloader: test dataloader (batch_size=1) used to retrieve images and ground truths
        :param dataset: the Dataset object, used for category names, colors, and the test domain name
        :param output_base_dir: root folder; defaults to ``<LISA.py dir>/<test_domain>/``
        """
        if output_base_dir is None:
            output_base_dir = os.path.join(os.path.dirname(__file__), dataset.get_test_domain())

        class_names = dataset.get_categories().value['categories']
        colors = dataset.get_categories().value['colors']  # list of (R, G, B) tuples

        for batch_idx, gts in enumerate(tqdm(dataloader, desc=f'Plotting object embeddings [{dataset.get_test_domain()}]')):
            gt = gts[0]  # gts is a list of dicts, one per sample; batch_size=1 so index 0
            image_name = gt['image_name']
            image_stem = os.path.splitext(image_name)[0]
            image_dir = os.path.join(output_base_dir, image_stem)
            os.makedirs(image_dir, exist_ok=True)

            # RGB image: tensor [C, H, W] uint8 -> numpy [H, W, C]
            image_np = gt['image'].permute(1, 2, 0).cpu().numpy().astype(np.uint8)
            Image.fromarray(image_np).save(os.path.join(image_dir, 'image.png'))

            # Colorized GT segmentation map
            sem_seg = gt['sem_seg'].cpu().numpy()  # [H, W]
            gt_colored = np.zeros((*sem_seg.shape, 3), dtype=np.uint8)
            for label_idx, color in enumerate(colors):
                pixel_mask = sem_seg == label_idx
                if pixel_mask.any():
                    gt_colored[pixel_mask] = color
            Image.fromarray(gt_colored).save(os.path.join(image_dir, 'gt.png'))

            # Per-label binary masks from the embeddings
            emb_entry = embeddings[batch_idx]
            for label_idx, label_data in emb_entry['embeddings'].items():
                if label_data['mask'] is not None:
                    mask_np = label_data['mask'].cpu().numpy().astype(np.uint8) * 255  # [H, W]
                    label_name = class_names[label_idx].replace('/', '_').replace(' ', '_')
                    Image.fromarray(mask_np).save(
                        os.path.join(image_dir, f'mask_{label_idx:03d}_{label_name}.png')
                    )

    @classmethod
    def SAVE_PREDICTIONS(cls, save_path, predictions, object_categories, test_domain, fps, make_video, save_predictions, save_raw_predictions=False):
        save_frames = make_video or save_predictions

        frames_path = os.path.join(save_path, 'predictions')
        raw_predictions_path = os.path.join(save_path, 'raw_predictions')

        if save_frames:
            if os.path.exists(frames_path):
                shutil.rmtree(frames_path)
            os.makedirs(frames_path, exist_ok=True)

        if save_raw_predictions:
            if os.path.exists(raw_predictions_path):
                shutil.rmtree(raw_predictions_path)
            os.makedirs(raw_predictions_path, exist_ok=True)

        max_width = 0
        max_height = 0

        if save_frames:
            for prediction in predictions:
                max_width, max_height = prediction['visualization_shape']

            max_width *= 3  # Because we concatenate 3 images horizontally

        for count, prediction in enumerate(predictions):

            image = prediction['image'][:, : , ::-1]
            gt = prediction['gt']
            pred = prediction['pred']
            image_name = prediction['image_name']

            if save_raw_predictions:
                Image.fromarray(pred.astype(np.uint16), mode='I;16').save(
                    os.path.join(raw_predictions_path, f'{count:07d}_{image_name}.png')
                )

            if not save_frames:
                continue

            colored_gt = np.zeros((*gt.shape, 3))
            for id in np.unique(gt):
                if id == -1:
                    colored_gt[gt == id, :] = (0, 0, 0)
                else:
                    colored_gt[gt == id, :] = object_categories.value['colors'][id][::-1]
            fancy_gt = cv2.addWeighted(image.astype(np.int16), 0.2 , colored_gt.astype(np.int16), 0.8, 0)

            colored_pred = np.zeros((*pred.shape, 3))
            for id in np.unique(pred):
                if id == -1:
                    colored_pred[pred == id, :] = (0, 0, 0)
                else:
                    colored_pred[pred == id, :] = object_categories.value['colors'][id][::-1]
            
            fancy_pred = cv2.addWeighted(image.astype(np.int16), 0.2 , colored_pred.astype(np.int16), 0.8, 0)

            final_image = np.concatenate([image, fancy_pred, fancy_gt], axis=1)
            final_image = cv2.resize(final_image, (prediction['visualization_shape'][0] * 3, prediction['visualization_shape'][1]), interpolation=cv2.INTER_NEAREST)

            # Rescale and pad image

            h, w = final_image.shape[:2]

            # Scale factor to fit inside target size
            scale = min(max_width / w, max_height / h)
            new_w = int(w * scale)
            new_h = int(h * scale)

            final_image = final_image.astype(np.uint8)
            
            final_image = cv2.resize(
                final_image,
                (new_w, new_h),
                interpolation=cv2.INTER_AREA
            )

            # Create padded frame
            final_image = cv2.copyMakeBorder(
                final_image,
                top=(max_height - new_h) // 2,
                bottom=(max_height - new_h + 1) // 2,
                left=(max_width - new_w) // 2,
                right=(max_width - new_w + 1) // 2,
                borderType=cv2.BORDER_CONSTANT,
                value=(255, 255, 255)
            )


            cv2.imwrite(img=final_image,
                        filename=os.path.join(frames_path, f'{count:07d}_{image_name}.jpg'))

        if not save_frames:
            return

        if make_video:
            filenames = sorted([os.path.join(frames_path, i) for i in os.listdir(frames_path) if '.jpg' in i])
            clip = moviepy.video.io.ImageSequenceClip.ImageSequenceClip(filenames, fps=fps)
            clip.write_videofile(os.path.join(frames_path, f'{test_domain.replace("/", "-")}.mp4'))

        if not save_predictions:
            command = f'cd {frames_path} && rm *.jpg'
            process = subprocess.Popen(command, shell=True, stdin=subprocess.PIPE)

            process.wait()

            if process.returncode == 0:
                print(f"All frames removed!")
            else:
                print(f"Frame delete fails!")
                
            

            
        
            

                
