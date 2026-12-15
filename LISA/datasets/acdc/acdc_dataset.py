import os
import csv
from torch.utils.data import DataLoader
from typing import List, Tuple
import tarfile
import cv2
import shutil
from typing import Literal
import numpy as np

from detectron2.data import DatasetCatalog
from detectron2.data.datasets import load_sem_seg
from detectron2.config import CfgNode
from detectron2.data import MetadataCatalog
from detectron2.evaluation import DatasetEvaluators

from LISA.datasets.dataset import Dataset
from LISA.datasets.object_categories import ObjectCategories, OCWrapper
from LISA.datasets.evaluator import Evaluator, SemSegEvaluator
from LISA.configs import Configs
from LISA.datasets.acdc.acdc_torch_datasets import ACDCTorchDataset

def strip_first_dir(members):
    for member in members:
        # Split the path
        parts = member.name.split(os.sep, 1)
        if len(parts) > 1:
            member.name = parts[1]
            yield member


class ACDCDataset(Dataset):
    def __init__(self, train_weather_condition: str, test_weather_condition: str, train_split: Literal['train', 'val'], test_split: Literal['train', 'val'], categories: OCWrapper, image_size=(768, 768)):

        self._train_domain = f'{train_weather_condition}/{train_split}'
        self._test_domain = f'{test_weather_condition}/{test_split}'
        self._categories = categories
        self._image_size = image_size

        # Untar files in temp directory!
        print(f'Extracting {self.get_dataset_name()} dataset, domains {self._train_domain} and {self._test_domain}...')
        for label, weather_condition, split in [('train', train_weather_condition, train_split), ('test', test_weather_condition, test_split)]:
            print(f'Untar {label} RGB and labels...')

            if weather_condition in ['night', 'fog', 'snow', 'rain']:
                new_path = os.path.join(Configs.SCRATCH_PATH, Configs.ACDC_PATH[1:], weather_condition, split)

                os.makedirs(os.path.join(new_path, 'rgb'), exist_ok=True)
                os.makedirs(os.path.join(new_path, 'semantics'), exist_ok=True)
                with tarfile.open(os.path.join(Configs.ACDC_PATH, 'rgb_anon', weather_condition, f'{split}.tar'), 'r') as f:
                    f.extractall(
                    path=os.path.join(new_path, 'rgb'),
                    members=strip_first_dir(f.getmembers()))
                
                with tarfile.open(os.path.join(Configs.ACDC_PATH, 'gt', weather_condition, f'{split}.tar'), 'r') as f:
                    f.extractall(
                    path=os.path.join(new_path, 'semantics'),
                    members=strip_first_dir(f.getmembers()))
                
            elif weather_condition == 'clear':
                new_path = os.path.join(Configs.SCRATCH_PATH, Configs.ACDC_PATH[1:], 'clear', split)

                os.makedirs(os.path.join(new_path, 'rgb'), exist_ok=True)
                os.makedirs(os.path.join(new_path, 'semantics'), exist_ok=True)

                # Untar all {split}_ref folders for all conditions
                for condition in ['night', 'fog', 'snow', 'rain']:
                    with tarfile.open(os.path.join(Configs.ACDC_PATH, 'rgb_anon', condition, f'{split}_ref.tar'), 'r') as f:
                        f.extractall(
                            path=os.path.join(new_path, 'rgb'),
                            members=strip_first_dir(f.getmembers()))
                    
                    with tarfile.open(os.path.join(Configs.ACDC_PATH, 'gt', condition, f'{split}_ref.tar'), 'r') as f:
                        f.extractall(
                            path=os.path.join(new_path, 'semantics'),
                            members=strip_first_dir(f.getmembers()))
            
            else:
                raise ValueError(f'Weather condition {weather_condition} not recognized for ACDC dataset!')
        
        match self._categories.object_categories_type:
            case ObjectCategories.CITYSPACES:
                self._mapping = self._mapping_cityspaces()
            case _:
                raise ValueError('Object category is undefined or not permitted for this dataset!')
        
        super(ACDCDataset, self).__init__()


    def _mapping_cityspaces(self):
        mapping = {}
        
        for id, name in ObjectCategories.CITYSPACES.value['cityspaces_labels_mapping'].items():
            if name in ObjectCategories.CITYSPACES.value['categories']:
                mapping[id] = ObjectCategories.CITYSPACES.value['categories'].index(name)
            else:
                mapping[id] = -1
        return mapping

    def get_dataloader_test(self, batch_size: int, additional_mapping=None):
        dataset = ACDCTorchDataset(path=os.path.join(Configs.SCRATCH_PATH, Configs.ACDC_PATH[1:], self._test_domain),
                                      is_train=False,
                                      mapping=self._mapping,
                                      additional_mapping=additional_mapping,
                                      image_size=self._image_size)
        return DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=lambda data: data, num_workers=8, prefetch_factor=8)

    def get_dataloader_train(self, batch_size: int, additional_mapping=None):
        dataset = ACDCTorchDataset(path=os.path.join(Configs.SCRATCH_PATH, Configs.ACDC_PATH[1:], self._train_domain),
                                      is_train=True,
                                      mapping=self._mapping,
                                      additional_mapping=additional_mapping,
                                      image_size=self._image_size)
        return DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=lambda data: data, num_workers=8, prefetch_factor=8)

    def get_dataset_name(self):
        return 'acdc'
    
    def get_train_images_path(self):
        base_path = os.path.join(Configs.SCRATCH_PATH, Configs.ACDC_PATH[1:], self._train_domain, 'semantics')
        return sorted([os.path.join(base_path, f, i).replace("gt", "rgb").replace("labelIds", "anon").replace('semantics', 'rgb')
                        for f in os.listdir(base_path) for i in os.listdir(os.path.join(base_path, f))  if 'labelIds' in i])

    def get_test_images_path(self):
        base_path = os.path.join(Configs.SCRATCH_PATH, Configs.ACDC_PATH[1:], self._test_domain, 'semantics')
        return sorted([os.path.join(base_path, f, i).replace("gt", "rgb").replace("labelIds", "anon").replace('semantics', 'rgb')
                        for f in os.listdir(base_path) for i in os.listdir(os.path.join(base_path, f)) if 'labelIds' in i])
    
    def get_fps(self):
        return 2