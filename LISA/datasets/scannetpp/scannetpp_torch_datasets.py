from torch.utils.data import Dataset
import os
import cv2
from detectron2.data import transforms as T
import copy
import numpy as np
import tarfile
import torch
import random

class ScannetppTorchDataset(Dataset):

    def __init__(self, path: str, is_train: bool, mapping, additional_mapping=None, max_samples=None, subsampling_factor=None, image_size=(768, 768)):
        super().__init__()

        self._path = path
        self._is_train = is_train
        self._image_size = image_size
        
        # This is a list containing all the file names of the gts for the current dataset, important because it is used subsequently to get the path of the rgb images
        #* Modify   
        self._file_names = sorted(file for file in os.listdir(os.path.join(self._path, 'semantics')))
        #* Modify
        
        # Here the sample are filtered for training and testing (if the corresponding variable are not None, otherwise all the examples are used)
        #* Modify 

        # Extract from the list with the file names a certain number of examples
        if max_samples != None and max_samples < len(self._file_names):
            self._file_names = sorted(random.sample(self._file_names, max_samples))
        elif subsampling_factor != None:
             self._file_names = self._file_names[::subsampling_factor]
        #* Modify 
       
        
        # This is the shape used for visualization purposes (w, h). In this case, it is set to the original dimensions of tgr GT, but you can simply put a custom value, e.g., (640, 480)
        #* Modify
        self._visualization_shape = cv2.imread(filename=os.path.join(os.path.join(self._path, 'semantics', self._file_names[0]))).shape[:2][::-1]
        #* Modify

        # Data augmentation for training and testing
        if self._is_train:
            self._augs = [
                T.ResizeShortestEdge(short_edge_length=(min(self._image_size),),
                                     sample_style="choice"),
                T.RandomCrop_CategoryAreaConstraint(
                    crop_type='absolute',
                    crop_size=self._image_size,
                    ignored_category=-1),
                T.RandomFlip(),
            ]
        else:
            self._augs = [T.Resize(shape=self._image_size)]

        self._mapping = mapping

        # This additional mapping can be used to set another mapping to the gts, like for example a mapping to a categories set automatically generated
        self._additional_mapping = additional_mapping

    def __len__(self):
        return len(self._file_names)
    
    def __getitem__(self, idx):
        """
        Utility function to read data based on index idx, applied on the self._file_names list
        
        :param self: Description
        :param idx: Description
        """
        # Data read (RGB and semantic mask)
        #* Modify
        rgb_extension = '.JPG' if 'dslr' in self._path else '.jpg'
        # Read data
        image = cv2.imread(os.path.join(self._path, 'rgb', f'{self._file_names[idx].split(".")[0]}{rgb_extension}'))[:, :, ::-1]
        
        gt = cv2.imread(os.path.join(self._path, 'semantics', f'{self._file_names[idx]}'), cv2.IMREAD_UNCHANGED).astype("double")

        # GT and the RGB must have the same dimension, so rescale the gt if necessary
        if gt.shape[:2] != image.shape[:2]:
            image = cv2.resize(image, gt.shape[:2][::-1], interpolation=cv2.INTER_AREA)
        #* Modify
    
        
        # Apply transforms (RGB mand semantic must have the same dimension)
        aug_input = T.AugInput(image, sem_seg=gt)
        aug_input, _ = T.apply_transform_gens(self._augs, aug_input)

        image = aug_input.image
        gt = np.array(aug_input.sem_seg)

        # Convert to the desided categories using _mapping. The output must be in the range [0, num_categories-1], where -1 is used for the ignored categories (if any)
        #* Modify
        gt -= 1
        semantic_copy = copy.deepcopy(gt)
        
        for scan_id in np.unique(gt):
            if scan_id == -1:
                continue
            gt[semantic_copy == scan_id] = float(self._mapping[int(scan_id)])
        #* Modify

        #* Don't touch, code for additional mapping needed by LISA.py for the TF-CTTA inference (the labels of all the datasets are translated to the same set of categories)
        if self._additional_mapping is not None:
            semantic_copy = copy.deepcopy(gt)
        
            for category_id in np.unique(gt):
                if category_id == -1:
                    continue
                gt[semantic_copy == category_id] = float(self._additional_mapping[int(category_id)])
        #* Don't touch!
        return {
            'image_name': str(self._file_names[idx]),
            'image': torch.as_tensor(np.ascontiguousarray(image.transpose(2, 0, 1))),
            'sem_seg': torch.as_tensor(gt).long(),
            'width': self._image_size[1],
            'height': self._image_size[0],
            'visualization_shape': self._visualization_shape
        }
    

