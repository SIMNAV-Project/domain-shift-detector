from torch.utils.data import Dataset
import os
import cv2
from detectron2.data import transforms as T
import copy
import numpy as np
import torch
import tarfile
import random

class ScannetTorchDataset(Dataset):

    def __init__(self, path: str, is_train: bool, mapping, additional_mapping=None, offset=0, subsample_factor=1, max_samples=None, image_size=(768, 768)):
        super().__init__()

        self._path = path
        self._is_train = is_train
        self._image_size = image_size

        self._visualization_shape = (480, 351)
        
        self._file_names = sorted(int(file.split('.')[0]) for file in os.listdir(os.path.join(self._path, 'label-filt')))

        self._file_names = self._file_names[offset::subsample_factor]

        if max_samples != None and max_samples < len(self._file_names):
            self._file_names = sorted(random.sample(self._file_names, max_samples))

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
        
        # Read data
        image = cv2.imread(os.path.join(self._path, 'color', f'{self._file_names[idx]}.jpg'))[:, :, ::-1]
        
        gt = cv2.imread(os.path.join(self._path, 'label-filt', f'{self._file_names[idx]}.png'), cv2.IMREAD_UNCHANGED).astype("double")

        # Apply transforms
        aug_input = T.AugInput(image, sem_seg=gt)
        aug_input, transforms = T.apply_transform_gens(self._augs, aug_input)

        image = aug_input.image
        gt = np.array(aug_input.sem_seg)

        # Convert in nyu40 
        semantic_copy = copy.deepcopy(gt)
        
        for scan_id in np.unique(gt):
            if scan_id == 0:
                continue
            gt[semantic_copy == scan_id] = float(self._mapping[int(scan_id)])
        
        gt -= 1

        if self._additional_mapping is not None:
            semantic_copy = copy.deepcopy(gt)
        
            for category_id in np.unique(gt):
                if category_id == -1:
                    continue
                gt[semantic_copy == category_id] = float(self._additional_mapping[int(category_id)])

        return {
            'image_name': str(self._file_names[idx]),
            'image': torch.as_tensor(np.ascontiguousarray(image.transpose(2, 0, 1))),
            'sem_seg': torch.as_tensor(gt).long(),
            'width': self._image_size[1],
            'height': self._image_size[0],
            'visualization_shape': self._visualization_shape
        }
    

