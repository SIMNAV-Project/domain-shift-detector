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
from LISA.datasets.muses.muses_torch_datasets import MUSESTorchDataset


class MUSESDataset(Dataset):
    def __init__(self, train_weather_condition: str, train_time: Literal['day', 'night'], test_weather_condition: str, test_time: Literal['day', 'night'], train_split: Literal['train', 'val'], test_split: Literal['train', 'val'], categories: OCWrapper, image_size=(768, 768)):

        self._train_domain = f'{train_weather_condition}/{train_time}/{train_split}'
        self._test_domain = f'{test_weather_condition}/{test_time}/{test_split}'
        self._categories = categories
        self._image_size = image_size

        # Untar files in temp directory!
        print(f'Extracting {self.get_dataset_name()} dataset, domains {self._train_domain} and {self._test_domain}...')
        for label, weather_condition, split, time in [('train', train_weather_condition, train_split, train_time), ('test', test_weather_condition, test_split, test_time)]:
            print(f'Untar {label} RGB and labels...')

            if weather_condition in ['clear', 'fog', 'snow', 'rain']:
                new_path = os.path.join(Configs.SCRATCH_PATH, Configs.MUSES_PATH[1:], weather_condition, time, split)
                os.makedirs(os.path.join(new_path, 'rgb'), exist_ok=True)
                os.makedirs(os.path.join(new_path, 'semantics'), exist_ok=True)
                MUSESDataset._EXTRACT(os.path.join(Configs.MUSES_PATH, 'frame_camera', split), weather_condition, time, os.path.join(new_path, 'rgb'))
                MUSESDataset._EXTRACT(os.path.join(Configs.MUSES_PATH, 'gt_semantic', split), weather_condition, time, os.path.join(new_path, 'semantics'))
                
            else:
                raise ValueError(f'Weather condition {weather_condition} not recognized for ACDC dataset!')

        match self._categories.object_categories_type:
            case ObjectCategories.CITYSPACES:
                self._mapping = self._mapping_cityspaces()
            case _:
                raise ValueError('Object category is undefined or not permitted for this dataset!')
        
        super(MUSESDataset, self).__init__()


    @staticmethod
    def _EXTRACT(base_path: str, weather_condition: str, time: str, destination: str):
        """
        Extract the images of one weather condition and time of day into destination. Two layouts are supported:
        * {base_path}/{weather_condition}/{time}.tar, with the images at the archive root
        * {base_path}/{weather_condition}.tar, with the images inside a '{time}/' folder
        """
        per_time_tar = os.path.join(base_path, weather_condition, f'{time}.tar')
        if os.path.exists(per_time_tar):
            with tarfile.open(per_time_tar, 'r') as f:
                f.extractall(path=destination)
            return

        prefix = f'{time}/'
        with tarfile.open(os.path.join(base_path, f'{weather_condition}.tar'), 'r') as f:
            members = []
            for member in f.getmembers():
                if member.isfile() and member.name.startswith(prefix):
                    member.name = member.name[len(prefix):]
                    members.append(member)
            f.extractall(path=destination, members=members)

    def _mapping_cityspaces(self):
        mapping = {}
        
        for id, name in ObjectCategories.CITYSPACES.value['cityspaces_labels_mapping'].items():
            if name in ObjectCategories.CITYSPACES.value['categories']:
                mapping[id] = ObjectCategories.CITYSPACES.value['categories'].index(name)
            else:
                mapping[id] = -1
        return mapping

    def get_dataloader_test(self, batch_size: int, additional_mapping=None):
        dataset = MUSESTorchDataset(path=os.path.join(Configs.SCRATCH_PATH, Configs.MUSES_PATH[1:], self._test_domain),
                                      is_train=False,
                                      mapping=self._mapping,
                                      additional_mapping=additional_mapping,
                                      image_size=self._image_size)
        return DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=lambda data: data, num_workers=8, prefetch_factor=8)

    def get_dataloader_train(self, batch_size, additional_mapping=None):
        dataset = MUSESTorchDataset(path=os.path.join(Configs.SCRATCH_PATH, Configs.MUSES_PATH[1:], self._train_domain),
                                      is_train=True,
                                      mapping=self._mapping,
                                      additional_mapping=additional_mapping,
                                      image_size=self._image_size)
        return DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=lambda data: data, num_workers=8, prefetch_factor=8)

    def get_dataset_name(self):
        return 'muses'
    
    def get_train_images_path(self):
        base_path = os.path.join(Configs.SCRATCH_PATH, Configs.MUSES_PATH[1:], self._train_domain, 'rgb')
        return [os.path.join(base_path, i) 
                for i in sorted(os.listdir(base_path))]

    def get_test_images_path(self):
        base_path = os.path.join(Configs.SCRATCH_PATH, Configs.MUSES_PATH[1:], self._test_domain, 'rgb')
        return [os.path.join(base_path, i) 
                for i in sorted(os.listdir(base_path))]
    
    def get_fps(self):
        return 2