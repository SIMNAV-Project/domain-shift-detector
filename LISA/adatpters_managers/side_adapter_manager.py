import os
from LISA.adatpters_managers.adapter_manager import AdapterManager
from typing import List
from LISA.datasets.dataset import Dataset
from LISA.datasets.object_categories import ObjectCategories, OCWrapper
from LISA.configs import Configs
from LISA.models.models_types import MODEL_TYPES
from LISA.models.utils import ADAPTER_TYPE
from enum import Enum

class SideAdapterMergingStrategy(Enum):
    SINGLE = 'SINGLE'
    UNIFORM_INTERMEDIATE_CLIP_FEATURES = 'UNIFORM_INTERMEDIATE_CLIP_FEATURES'
    UNIFORM_INTERMEDIATE_ADAPTED_FEATURES = 'UNIFORM_INTERMEDIATE_ADAPTED_FEATURES'
    SOFTMAX_INTERMEDIATE_CLIP_FEATURES = 'SOFTMAX_INTERMEDIATE_CLIP_FEATURES'
    MIX_CLIP_ADAPTED = 'MIX_CLIP_ADAPTED'

class SideAdapterManager(AdapterManager):
    """
    A simple adapter manager that laods adapters based on the domain.
    """
    def __init__(self, model_type: MODEL_TYPES, datasets: List[Dataset], object_categories_list: List[OCWrapper], merging_strategy: SideAdapterMergingStrategy = SideAdapterMergingStrategy.SINGLE):
        super(SideAdapterManager, self).__init__(model_type, datasets, object_categories_list)
        self._merging_strategy = merging_strategy
        self._datasets_categories = {d.get_dataset_name(): o.value['name'] for d, o in zip(datasets, object_categories_list)}
    
    def get_adapter_path(self, embedding_name: str) -> str:
        """
        Load the adapter in the given embedding name.
        
        :param self: Description
        :param embedding_name: Description
        """
        return os.path.join(Configs.ADAPTERS_PATH, self._model_type.value, embedding_name, self._datasets_categories[embedding_name.split('/')[0]], ADAPTER_TYPE.SIDE.value, 'intermediate_clip_detatched')
    
    def get_adapter_name(self, embedding_name: str) -> str:
        """
        Get the adapter name in the given embedding name.
        
        :param self: Description
        :param embedding_name: Description
        """
        return os.path.join(embedding_name, self._datasets_categories[embedding_name.split('/')[0]], ADAPTER_TYPE.SIDE.value) 
    
    def load_adapter(self, model, adapter_name: str, adapter_path: str):
        model.add_side_adapter(adapter_name=adapter_name, trainable=False)
        model.load_side_adapter(save_path=adapter_path, adapter_name=adapter_name)
    
    def merge_adapters(self, model, adapters_names: List[str], weights: List):

        model.activate_side_adapters(adapters_names=adapters_names, 
                                     weights={adapter_name: weight for adapter_name, weight in zip(adapters_names, weights)},
                                     merging_strategy=self._merging_strategy)
