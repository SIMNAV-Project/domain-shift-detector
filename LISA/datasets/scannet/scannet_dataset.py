import os
import csv
from torch.utils.data import DataLoader
from typing import List, Tuple
import tarfile
import numpy as np
import json
import hashlib

from detectron2.data.datasets import load_sem_seg
from detectron2.config import CfgNode
from detectron2.evaluation import DatasetEvaluators

from LISA.datasets.object_categories_files.colors.scannet_all import ORDERED_DICT_SCANNET_ALL
from LISA.datasets.object_categories_files.scannet200_constants import VALID_CLASS_IDS_200
from LISA.datasets.dataset import Dataset
from LISA.datasets.object_categories import ObjectCategories, OCWrapper
from LISA.datasets.evaluator import Evaluator, SemSegEvaluator
from LISA.configs import Configs
from LISA.datasets.scannet.scannet_torch_datasets import ScannetTorchDataset

class ScannetDataset(Dataset):

    def __init__(self, train_env: str, test_env: str, categories: OCWrapper, subsample_factor_train=1, subsample_factor_test=1, offset_test=None, max_samples_test=None, image_size=(768, 768)):

        self._train_domain = train_env
        self._test_domain = test_env
        self._categories = categories
        self._subsample_factor_train = subsample_factor_train
        self._subsample_factor_test = subsample_factor_test
        self._offset_test = offset_test
        self._max_samples_test = max_samples_test
        self._image_size = image_size
        
        # Untar files in temp directory!
        print(f'Extracting {self.get_dataset_name()} dataset, domains {self._train_domain} and {self._test_domain}...')
        for label, env in [('train', self._train_domain), ('test', self._test_domain)]:
            print(f'Untar {label} RGB and labels...')
            
            new_path = os.path.join(Configs.SCRATCH_PATH, Configs.SCANNET_PATH[1:], 'scans', env)
            os.makedirs(os.path.join(new_path, 'color'), exist_ok=True)
            os.makedirs(os.path.join(new_path, 'label-filt'), exist_ok=True)
            with tarfile.open(os.path.join(Configs.SCANNET_PATH, 'scans', env, 'color.tar'), 'r') as f:
                f.extractall(path=os.path.join(new_path, 'color'))
            
            with tarfile.open(os.path.join(Configs.SCANNET_PATH, 'scans', env, 'label-filt.tar'), 'r') as f:
                f.extractall(path=os.path.join(new_path, 'label-filt'))
            
        match self._categories.object_categories_type:
            case ObjectCategories.NYU_40:
                self._mapping = self._get_mapping_from_csv(index=4)
            case ObjectCategories.SCANNET_200:
                self._mapping = self._get_scannet200_mapping()
            case ObjectCategories.OPEN_VOCAB:

                # Set a identity mapping to load gts
                class IdentityMapping:
                    def __getitem__(self, key):
                        return key
                self._mapping = IdentityMapping()

                print('Computing labels and colors for open vocabulary...')
                unique_labels = set()

                # Reset parameters
                old_subsample_factor_train = self._subsample_factor_train
                self._subsample_factor_train = 1
        
                old_subsample_factor_test = self._subsample_factor_test
                self._subsample_factor_test = 1
                
                old_offset_test = self._offset_test
                self._offset_test = 1
                
                old_max_samples_test = self._max_samples_test
                self._max_samples_test = None

                for data in self.get_dataloader_train(batch_size=1):
                    sem_seg = data[0]['sem_seg'].numpy().astype(int).flatten() + 1
                    unique_labels.update(np.unique(sem_seg).tolist())
                
                for data in self.get_dataloader_test(batch_size=1):
                    sem_seg = data[0]['sem_seg'].numpy().astype(int).flatten() + 1
                    unique_labels.update(np.unique(sem_seg).tolist())
                
                # Restore
                self._subsample_factor_train = old_subsample_factor_train
        
                self._subsample_factor_test = old_subsample_factor_test
                
                self._offset_test = old_offset_test
                
                self._max_samples_test = old_max_samples_test

                unique_labels = sorted([l for l in list(unique_labels) if l > 0])

                key_to_name_mapping = self._get_mapping_from_csv(index=2)
                object_categories = [key_to_name_mapping[i] for i in unique_labels if i > 0]

                colors = [ORDERED_DICT_SCANNET_ALL[name] for name in object_categories]

                assert len(object_categories) == len(colors) == len(unique_labels), 'The number of categories, colors and unique labels must be the same!'

                self._categories.value['categories'] = object_categories
                self._categories.value['colors'] = colors

                # Set mapping from labels to continous
                self._mapping = {label: idx + 1 for idx, label in enumerate(unique_labels)}

                # Save the json file with categories names
                json_path_categories = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'object_categories_files', 'dynamically_created', f'{hashlib.md5(" ".join(object_categories).encode()).hexdigest()}.json' )
                with open(json_path_categories, 'w') as f:
                    json.dump(object_categories, f)
                
                self._categories.value['file'] = json_path_categories
                
            case _:
                raise ValueError('Object category is undefined or not permitted for this dataset!')
        
        
            
        # Initialize superclass
        super(ScannetDataset, self).__init__()
    
    # Index 4 is for nyu40 mapping
    def _get_mapping_from_csv(self, index: int = 4):
        mapping = {}
        with open(os.path.join(Configs.SCANNET_PATH, 'scannetv2-labels.combined.tsv')) as csvfile:
            csvreader = csv.reader(csvfile, delimiter='\t')
            for i, line in enumerate(csvreader):
                if i == 0:
                    continue
                key, value  = int(line[0]), line[index]
                
                # Try to convert value to int, if possible (for nyu40 mapping)
                try:
                    value = int(value)
                except ValueError: 
                    pass
                
                # Remove object categories for close set semantic segmentation (otherobject, otherstructure, otherprop)
                #if nyu40id in [38, 39, 40]:
                 #   nyu40id = 0
                    
                mapping[key] = value

        return mapping

    # Maps raw scan label ids to the 1..200 class indexes of the ScanNet200 benchmark (VALID_CLASS_IDS_200),
    # any raw id not part of the 200 classes is mapped to 0 (becomes the ignore label after the "gt -= 1" shift)
    def _get_scannet200_mapping(self):
        id_to_class_idx = {class_id: idx + 1 for idx, class_id in enumerate(VALID_CLASS_IDS_200)}

        mapping = {}
        with open(os.path.join(Configs.SCANNET_PATH, 'scannetv2-labels.combined.tsv')) as csvfile:
            csvreader = csv.reader(csvfile, delimiter='\t')
            for i, line in enumerate(csvreader):
                if i == 0:
                    continue
                key = int(line[0])
                mapping[key] = id_to_class_idx.get(key, 0)

        return mapping

    def get_dataset_name(self):
        return 'scannet'

    def get_dataloader_test(self, batch_size: int, additional_mapping=None):
        dataset = ScannetTorchDataset(path=os.path.join(Configs.SCRATCH_PATH, Configs.SCANNET_PATH[1:], 'scans', self._test_domain),
                                      is_train=False,
                                      mapping=self._mapping,
                                      additional_mapping=additional_mapping,
                                      offset=self._offset_test,
                                      subsample_factor=self._subsample_factor_test,
                                      max_samples=self._max_samples_test,
                                      image_size=self._image_size)

        return DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=lambda data: data, num_workers=8, prefetch_factor=8)

    def get_dataloader_train(self, batch_size: int, additional_mapping=None):
        dataset = ScannetTorchDataset(path=os.path.join(Configs.SCRATCH_PATH, Configs.SCANNET_PATH[1:], 'scans', self._train_domain),
                                      is_train=True,
                                      mapping=self._mapping,
                                      additional_mapping=additional_mapping,
                                      offset=0,
                                      subsample_factor=self._subsample_factor_train,
                                      max_samples=None,
                                      image_size=self._image_size)
        
        return DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=lambda data: data, num_workers=8, prefetch_factor=8)
    
    def get_train_images_path(self):
        base_path = os.path.join(Configs.SCRATCH_PATH, Configs.SCANNET_PATH[1:], 'scans', self._train_domain, 'color')
        return [os.path.join(base_path, i) 
                for i in sorted(os.listdir(base_path), key=lambda v: int(v.split('.')[0]))][::self._subsample_factor_train]

    def get_test_images_path(self):
        base_path = os.path.join(Configs.SCRATCH_PATH, Configs.SCANNET_PATH[1:], 'scans', self._test_domain, 'color')
        images_path = [os.path.join(base_path, i) 
                for i in sorted(os.listdir(base_path), key=lambda v: int(v.split('.')[0]))][self._offset_test::self._subsample_factor_test]
        return images_path
    
    def get_fps(self):
        return 20