import os
from LISA.adatpters_managers.adapter_manager import AdapterManager
from typing import List
from LISA.datasets.dataset import Dataset
from LISA.datasets.object_categories import ObjectCategories, OCWrapper
from LISA.configs import Configs
from LISA.models.models_types import MODEL_TYPES
from LISA.models.utils import ADAPTER_TYPE


class LoraAdapterManager(AdapterManager):
    """
    A simple adapter manager that laods adapters based on the domain.
    """
    def __init__(self, model_type: MODEL_TYPES, datasets: List[Dataset], object_categories_list: List[OCWrapper], subpath=''):
        super(LoraAdapterManager, self).__init__(model_type, datasets, object_categories_list)
        
        self._datasets_categories = {d.get_dataset_name(): o.value['name'] for d, o in zip(datasets, object_categories_list)}

        self._subpath = subpath
    
    def get_adapter_path(self, embedding_name: str) -> str:
        """
        Load the adapter in the given embedding name.
        
        :param self: Description
        :param embedding_name: Description
        """
        return os.path.join(Configs.ADAPTERS_PATH, self._model_type.value, embedding_name, self._datasets_categories[embedding_name.split('/')[0]], ADAPTER_TYPE.LORA.value, self._subpath)
    
    def get_adapter_name(self, embedding_name: str) -> str:
        """
        Get the adapter name in the given embedding name.
        
        :param self: Description
        :param embedding_name: Description
        """
        return os.path.join(embedding_name, self._datasets_categories[embedding_name.split('/')[0]], ADAPTER_TYPE.LORA.value, self._subpath) 
    
    def load_adapter(self, model, adapter_name: str, adapter_path: str):
        if adapter_name not in model.peft_config.keys():
            model.load_adapter(adapter_path, adapter_name=adapter_name, is_trainable=False)
    
    def merge_adapters(self, model, adapters_names: List[str], weights: List[float]):
        model.hotswap_adapter(adapters_names=adapters_names, hotswap_adapter_name='hotswap_adapter', weights=weights, combination_type='cat')
