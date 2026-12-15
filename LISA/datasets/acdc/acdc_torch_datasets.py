from torch.utils.data import Dataset
import os
import cv2
from detectron2.data import transforms as T
import copy
import numpy as np
import torch
import tarfile

class ACDCTorchDataset(Dataset):

    def __init__(self, path: str, is_train: bool, mapping, additional_mapping=None, image_size=(768, 768)):
        super().__init__()

        self._path = path
        self._is_train = is_train
        self._image_size = image_size

        self._visualization_shape = (480, 270)
        
        files = [[os.path.join(seq, f) for f in os.listdir(os.path.join(self._path, 'semantics', seq)) if 'labelIds' in f] for seq in os.listdir(os.path.join(self._path, 'semantics'))]
        self._file_names = []
        for seq_files in files:
            self._file_names.extend(seq_files)
        
        self._file_names.sort()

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
        rgb_image_name = os.path.join(self._path, 'rgb', f'{self._file_names[idx].replace("gt", "rgb").replace("labelIds", "anon")}')
        image = cv2.imread(rgb_image_name)[:, :, ::-1]
        
        gt = cv2.imread(os.path.join(self._path, 'semantics', f'{self._file_names[idx]}'), cv2.IMREAD_UNCHANGED).astype("double")

        # Rescale the rgb image to have the same dimension of the semantic image
        #image = cv2.resize(image, self._image_dim[::-1], interpolation=cv2.INTER_AREA)

        # Apply transforms
        aug_input = T.AugInput(image, sem_seg=gt)
        aug_input, transforms = T.apply_transform_gens(self._augs, aug_input)

        image = aug_input.image
        gt = np.array(aug_input.sem_seg)

        # Convert to ACDC categories
        semantic_copy = copy.deepcopy(gt)
        
        for scan_id in np.unique(gt):
            gt[semantic_copy == scan_id] = float(self._mapping[int(scan_id)]) if scan_id in self._mapping else -1
        
        if self._additional_mapping is not None:
            semantic_copy = copy.deepcopy(gt)
        
            for category_id in np.unique(gt):
                if category_id == -1:
                    continue
                gt[semantic_copy == category_id] = float(self._additional_mapping[int(category_id)])

        return {
            'image_name': str(rgb_image_name.split('/')[-1]),
            'image': torch.as_tensor(np.ascontiguousarray(image.transpose(2, 0, 1))),
            'sem_seg': torch.as_tensor(gt).long(),
            'width': self._image_size[1],
            'height': self._image_size[0],
            'visualization_shape': self._visualization_shape
        }
    

