from typing import List
from LISA.datasets.dataset import Dataset
from LISA.datasets.object_categories import ObjectCategories, OCWrapper
from LISA.models.models_types import MODEL_TYPES

class AdapterManager:
    """
    This class is responsible for managing the adapters, in particular for managing the path in which the adapters are store and compute the proper path to load them.
    It is also responsible for providing the user with the list of available adapters and their corresponding datasets.
    """
    def __init__(self, model_type: MODEL_TYPES, datasets: List[Dataset], object_categories_list: List[OCWrapper]):

        assert len(datasets) == len(object_categories_list)
        self._model_type = model_type
        self._datasets = datasets
        self._object_categories_list = object_categories_list

    def get_adapter_path(self, embedding_name: str) -> str:
        """
        Get the path of the adapter for the given embedding name.
        
        :param self: Description
        :param embedding_name: Description
        """
        raise NotImplementedError()

    def get_adapter_name(self, embedding_name: str) -> str:
        """
        Get the adapter name for the given embedding name.
        
        :param self: Description
        :param domain: Description
        """
        raise NotImplementedError()

    def load_adapter(self, model, adapter_name: str, adapter_path: str):
        raise NotImplementedError()
    
    def merge_adapters(self, model, adapters_names: List[str], weights: List[float]):
        raise NotImplementedError()