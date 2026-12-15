import json
import itertools
from LISA.datasets.evaluator import Evaluator
from LISA.datasets.object_categories import ObjectCategories
from LISA.datasets.evaluator import Evaluator, SemSegEvaluator

class Dataset:
    """
    A generic class implementing the Dataset interface, it is used by LISA.py for training and inference!
    All datasets must have a name, and a training and test domains, which depend on the dataset, so be carefull while implementing a new dataset!
    NB: the datasets need to be in a compact format, like .tar without compression (for example Scannet has .tar archives for RGB and labels for each env). 
        When creating a new dataset, write also the code for extract the needed file for training and testing in a folder /scratch/local/
    To add a new dataset, simply extend this class and implement the following methods (then create a new dataloader class):
    * get_dataset_name: returns the name of the dataset, used for saving the results, embeddings, adapters, etc...
    * get_dataloader_test: returns the dataloader for the test set, used for evaluation
    * get_dataloader_train: returns the dataloader for the train set, used for training
    * get_fps: returns the frames per second for the creation of the video during ecvaluation (just for evaluation)
    * get_train_images_path: returns the path of the training images, used for calculating the CLIP embeddings by LISA.py
    * get_test_images_path: returns the path of the test images, used for calculating the CLIP embeddings by LISA.py

    """

    def __init__(self):
            
        # Setting the path of the json files with the labels
        self._train_class_json = self._categories.value['file']
        self._test_class_json = self._categories.value['file']

        with open(self._train_class_json) as f:
            self._train_class = json.load(f)

        with open(self._test_class_json) as f:
            self._test_class = json.load(f)
        
        self._parameters_dict = {
            'MODEL.SEM_SEG_HEAD.IGNORE_VALUE': -1,
            'MODEL.SEM_SEG_HEAD.TRAIN_CLASS_JSON': self.get_train_class_json(),
            'MODEL.SEM_SEG_HEAD.TEST_CLASS_JSON': self.get_test_class_json(),
            'MODEL.SEM_SEG_HEAD.NUM_CLASSES': self.get_train_num_classes()
        }
        
        self._parameters_dict = {}

    def get_dataset_name(self):
        raise NotImplementedError()
    
    def get_dataloader_test(self, batch_size, additional_mapping=None):
        raise NotImplementedError("Please Implement this method")
    
    def get_dataloader_train(self, batch_size, additional_mapping=None):
        raise NotImplementedError("Please Implement this method")
    
    def get_fps():
        raise NotImplementedError()
    
    def get_train_images_path(self):
        return NotImplementedError('This method is not implemented!')
    
    def get_test_images_path(self):
        return NotImplementedError('This method is not implemented!')
    
    def get_evaluator(self) -> Evaluator:
        return SemSegEvaluator(categories=self._categories.value['categories'], ignore_label=-1)
    
    def get_train_class_json(self):
        return self._train_class_json
    
    def get_test_class_json(self):
        return self._test_class_json
    
    def get_train_classes(self):
        return self._train_class
    
    def get_test_classes(self):
        return self._test_class
    
    def get_train_num_classes(self):
        return len(self._train_class)
    
    def get_test_num_classes(self):
        return len(self._test_class)
    
    def get_parameters_dict(self):
        return self._parameters_dict
    
    def get_categories(self) -> ObjectCategories:
        return self._categories
    
    def get_test_domain(self):
        return self._test_domain

    def get_train_domain(self):
        return self._train_domain