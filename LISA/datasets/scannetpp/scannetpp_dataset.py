import os
import csv
from torch.utils.data import DataLoader
from typing import List, Tuple
import tarfile
import cv2
import shutil
import numpy as np
import json

from detectron2.data import DatasetCatalog
from detectron2.data.datasets import load_sem_seg
from detectron2.config import CfgNode
from detectron2.data import MetadataCatalog
from detectron2.evaluation import DatasetEvaluators

from LISA.datasets.dataset import Dataset
from LISA.datasets.object_categories import ObjectCategories, OCWrapper
from LISA.datasets.evaluator import Evaluator, SemSegEvaluator
from LISA.configs import Configs
from LISA.datasets.scannetpp.scannetpp_torch_datasets import ScannetppTorchDataset
from LISA.datasets.object_categories_files.colors.scannetpp_all import ORDERED_DICT_SCANNETPP_ALL
import hashlib

class ScannetppDataset(Dataset):
    def __init__(self, env: str, train_sensor_type: str, test_sensor_type: str, categories: OCWrapper, subsample_factor_train = None, subsample_factor_test = None, max_samples_test = None, image_size=(768, 768)):


        self._categories = categories
        self._subsample_factor_train = subsample_factor_train
        self._max_samples_test = max_samples_test
        self._subsample_factor_test = subsample_factor_test
        self._image_size = image_size

        # Setup of the domains for training and testing. These are important because will be used as path for saving results, adapters, etc....
        #* Modify
        self._train_domain = f'{env}/{train_sensor_type}' 
        self._test_domain = f'{env}/{test_sensor_type}'
        #* Modify

        # Code to untar the dataset in the /scratch/local folder
        #* Modify
        print(f'Extracting {self.get_dataset_name()} dataset, domains {self._train_domain} and {self._test_domain}...')
        for label, env in [('train', self._train_domain), ('test', self._test_domain)]:
            print(f'Untar {label} RGB and labels...')
            
            new_path = os.path.join(Configs.SCRATCH_PATH, Configs.SCANNETPP_PATH[1:], 'data', env)

            if 'iphone' in env:
                os.makedirs(os.path.join(new_path, 'rgb'), exist_ok=True)
                os.makedirs(os.path.join(new_path, 'semantics'), exist_ok=True)
                
                # Extract mkv video
                video = cv2.VideoCapture(os.path.join(Configs.SCANNETPP_PATH, 'data', env, 'rgb.mkv')) 

                frame_number = 0
                success = True
                while success:
                    success, frame = video.read()
                    
                    # Not all frames are needed
                    if success and frame_number % 10 == 0:
                        cv2.imwrite(filename=os.path.join(os.path.join(new_path, 'rgb', f'frame_{frame_number:06d}.jpg')), img=frame)
                    frame_number += 1
                
                video.release()

                with tarfile.open(os.path.join(Configs.SCANNETPP_PATH, 'data', env, 'semantics.tar'), 'r') as f:
                    f.extractall(path=os.path.join(new_path, 'semantics'))
            
            elif 'dslr' in env:
                os.makedirs(os.path.join(new_path, 'rgb'), exist_ok=True)
                os.makedirs(os.path.join(new_path, 'semantics'), exist_ok=True)
                # Copy all the RGB images
                shutil.copytree(os.path.join(Configs.SCANNETPP_PATH, 'data', env, 'resized_undistorted_images'), os.path.join(new_path, 'rgb'), dirs_exist_ok=True)
                with tarfile.open(os.path.join(Configs.SCANNETPP_PATH, 'data', env, 'semantics.tar'), 'r') as f:
                    f.extractall(path=os.path.join(new_path, 'semantics'))
    
        #* Modify

        # Definition of the mapping for object categories needed by the dataloader to convert the gts to the object categories for training inference.
        # The field selg._mapping is a dict int -> int, for mapping of the raw indexes of the gts files to the indexes of the object categories.
        # If your dataset don't need to be mapped, please create a simple dictionary with identity mapping i -> i for all the categories
        # NB: please insert only the categories supported by the dataset!!
        #* Modify
        match self._categories.object_categories_type:
            case ObjectCategories.SCANNETPP_TOP_100:
                self._mapping = self._mapping_scannetpp_top_100()
            
            case ObjectCategories.OPEN_VOCAB:
                print('Computing labels and colors for open vocabulary...')

                # Set a identity mapping to load gts
                class IdentityMapping:
                    def __getitem__(self, key):
                        return key
                self._mapping = IdentityMapping()

                unique_labels = set()

                # Reset parameters
                old_subsample_factor_train = self._subsample_factor_train
                self._subsample_factor_train = None

                old_max_samples_test = self._max_samples_test
                self._max_samples_test = None

                for data in self.get_dataloader_train(batch_size=1):
                    sem_seg = data[0]['sem_seg'].numpy().astype(int).flatten()
                    unique_labels.update(np.unique(sem_seg).tolist())
                
                for data in self.get_dataloader_test(batch_size=1):
                    sem_seg = data[0]['sem_seg'].numpy().astype(int).flatten()
                    unique_labels.update(np.unique(sem_seg).tolist())

                # Restore variables
                self._subsample_factor_train = old_subsample_factor_train
                self._max_samples_test = old_max_samples_test
                
                unique_labels = sorted([l for l in list(unique_labels) if l >= 0])

                all_object_categories = list(ORDERED_DICT_SCANNETPP_ALL.keys())

                object_categories = [all_object_categories[i] for i in unique_labels]

                colors = [ORDERED_DICT_SCANNETPP_ALL[name] for name in object_categories]

                assert len(object_categories) == len(colors) == len(unique_labels), 'The number of categories, colors and unique labels must be the same!'

                self._categories.value['categories'] = object_categories
                self._categories.value['colors'] = colors
                
                # Set mapping from labels to continous indexes
                self._mapping = {label: idx for idx, label in enumerate(unique_labels)}
                
                # Save the json file with categories names
                json_path_categories = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'object_categories_files', 'dynamically_created', f'{hashlib.md5(" ".join(object_categories).encode()).hexdigest()}.json' )
                with open(json_path_categories, 'w') as f:
                    json.dump(object_categories, f)
                
                self._categories.value['file'] = json_path_categories

            case _:
                raise ValueError('Object category is undefined or not permitted for this dataset!')
        #* Modify



        # Initialize superclass
        super(ScannetppDataset, self).__init__()

    # A utility function for mapping object categories from the GT masks to the continous idnexes
    #* Modify
    def _mapping_scannetpp_top_100(self):
        mapping = {}
        
        for i_cat, category in enumerate(ObjectCategories.SCANNETPP_ALL.value['categories']):
            if category in ObjectCategories.SCANNETPP_TOP_100.value['categories']:
                mapping[i_cat] = ObjectCategories.SCANNETPP_TOP_100.value['categories'].index(category)
            else:
                mapping[i_cat] = -1

        return mapping
    #* Modify


    def get_dataloader_test(self, batch_size: int, additional_mapping=None):
        #* Modify
        dataset = ScannetppTorchDataset(path=os.path.join(Configs.SCRATCH_PATH, Configs.SCANNETPP_PATH[1:], 'data', self._test_domain),
                                      is_train=False,
                                      mapping=self._mapping,
                                      additional_mapping=additional_mapping,
                                      subsampling_factor=self._subsample_factor_test,
                                      max_samples=self._max_samples_test,
                                      image_size=self._image_size)
        #* Modify
        return DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=lambda data: data, num_workers=8, prefetch_factor=8)

    def get_dataloader_train(self, batch_size, additional_mapping=None):
        #* Modify
        dataset = ScannetppTorchDataset(path=os.path.join(Configs.SCRATCH_PATH, Configs.SCANNETPP_PATH[1:], 'data', self._train_domain),
                                      is_train=True,
                                      mapping=self._mapping,
                                      additional_mapping=additional_mapping,
                                      subsampling_factor=self._subsample_factor_train,
                                      image_size=self._image_size)
        #* Modify
        return DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=lambda data: data, num_workers=8, prefetch_factor=8)

    def get_dataset_name(self):
        #* Modify
        return 'scannetpp'
        #* Modify
    
    def get_train_images_path(self):
        """
        Returs an odered list containing the path of all the training images, used by LISA.py for embeddings computation
        
        :param self: Description
        """
        #* Modify
        rgb_extension = '.JPG' if 'dslr' in self._train_domain else '.jpg'
        base_path = os.path.join(Configs.SCRATCH_PATH, Configs.SCANNETPP_PATH[1:], 'data', self._train_domain, 'semantics')
        images_path =  [os.path.join(base_path, f'{i.split(".")[0]}{rgb_extension}').replace('semantics', 'rgb')
                for i in sorted(os.listdir(base_path))]
        
        if self._subsample_factor_train != None:
            images_path = images_path[::self._subsample_factor_train]
        
        return images_path
        #* Modify
    
    def get_test_images_path(self):
        #* Modify
        rgb_extension = '.JPG' if 'dslr' in self._test_domain else '.jpg'
        base_path = os.path.join(Configs.SCRATCH_PATH, Configs.SCANNETPP_PATH[1:], 'data', self._test_domain, 'semantics')
        images_path =[os.path.join(base_path, f'{i.split(".")[0]}{rgb_extension}').replace('semantics', 'rgb')
                for i in sorted(os.listdir(base_path))]
        
        if self._subsample_factor_test != None:
            images_path = images_path[::self._subsample_factor_test]
        
        return images_path
    
        #* Modify
    
    def get_fps(self):
        #* Modify
        return 6
        #* Modify