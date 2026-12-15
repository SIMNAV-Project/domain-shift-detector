import numpy as np
import os
import torch

from typing import List, Tuple
from LISA.datasets.dataset import Dataset
from LISA.models.models_types import MODEL_TYPES
from LISA.datasets.object_categories import ObjectCategories

class EmbeddingsOrchestrator:
    """
    This class is responsible for creating, loading, and managing the adapters for domain adaptation.
    For a custom orchstrator, just extend this class and implement the following methods:
    * get_name: returns the name of the orchestrator, used for saving the results. Please insert more information as possibiel inside
    * CALCULATE_EMBEDDINGS: this method is responsible for calculating the CLIP embeddings for the given images. It is used by LISA.py to calculate/save the embeddings 
    * get_top_k_embeddings: returns the top k embeddings based on a distance function, it is used during the evaluation of the training-free continual test-time adaptation 
    * get_embeddings_weights: returns the weights to be used for merging the adapters, it is used during the evaluation of the training-free continual test-time adaptation
    """

    def __init__(self, embeddings_path: str):
        self._embeddings_path = embeddings_path

    def load_embeddings(self, clip_type: MODEL_TYPES, datasets: List[Dataset]):
        raise NotImplementedError()
    
    def get_name(self):
        raise NotImplementedError()
    
    def get_top_k_embeddings(self, key_embedding, current_domain_name: str = None):
        raise NotImplementedError()
    
    def reset(self):
        pass
    
    def get_embeddings_weights(self, key_embedding, embeddings):
        raise NotImplementedError()
    
    @classmethod
    def CALCULATE_EMBEDDINGS(cls, clip_type: MODEL_TYPES, images_path: List[str], dataset: Dataset, dataloader: torch.utils.data.DataLoader):
        raise NotImplementedError()
    
    @classmethod
    def CALCULATE_EMBEDDINGS_INFERENCE(cls, clip_type: MODEL_TYPES, images_path: List[str], dataset: Dataset, dataloader: torch.utils.data.DataLoader):
        raise NotImplementedError()
    
    @classmethod
    def ORCHESTRATOR_TYPE(cls):
        raise NotImplementedError()