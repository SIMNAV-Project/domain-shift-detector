import os
import numpy as np
from transformers import CLIPModel, CLIPProcessor
from typing import List
from PIL import Image
from tqdm import tqdm
from typing import Literal
import torch

from LISA.datasets.dataset import Dataset
from LISA.models.models_types import MODEL_TYPES, CLIP, SED
from LISA.configs_orchestrator import MERGING_STRATEGY, DISTANCE_FUNCTION
from LISA.orchestrators.embeddings_orchestrator import EmbeddingsOrchestrator
import heapq
from LISA.models.sed.sed_trainer import SedTrainer



class SemLAEmbeddingsOrchestrator(EmbeddingsOrchestrator):
    """
    Embeddings orchestrator implementing the same strategy of SemLA!
    """
    def __init__(self, embeddings_path: str, environments_to_exclude: List[str] =[], consider_only_dataset_name=True):

        self._environments_to_exclude = environments_to_exclude

        super(SemLAEmbeddingsOrchestrator, self).__init__(embeddings_path)

        # These fields have getters/setters
        self._merging_strategy = None
        self._top_k = None
        self._distance_function = None

        # These fields are set in load_embeddings
        # Dictionary with key -> "environments names" and values -> "embeddings values"
        self._embeddings = {}
        self._dataset = None
        self._allow_same_dataset = True
        self._consider_only_dataset_name_and_environment_name = consider_only_dataset_name
    
    @classmethod
    def ORCHESTRATOR_TYPE(cls):
        return 'semla'
    
    @classmethod
    def CALCULATE_EMBEDDINGS_INFERENCE(cls, clip_type: MODEL_TYPES, images_path: List[str], dataset: Dataset, dataloader: torch.utils.data.DataLoader):
        if type(clip_type) == type(CLIP.OPENAI_ViTL):
            embedding_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to("cuda")
            embedding_processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")

            embeddings = np.zeros((len(images_path), 768))
            
            for i, image_path in tqdm(enumerate(images_path), total=len(images_path), desc='Computing embeddings...'):
                image = Image.open(image_path).convert("RGB")
                inputs = embedding_processor(images=image, return_tensors="pt").to("cuda")
                with torch.no_grad():
                    embeddings[i, :] = embedding_model.get_image_features(**inputs).detach().cpu().numpy()
            
            return embeddings
        elif type(clip_type) == type(SED.LARGE) or type(clip_type) == type(SED.BIG):
            cfg = SedTrainer.CREATE_CONFIG(model_type=clip_type,
                                            train_class_json=dataset.get_train_class_json(),
                                            test_class_json=dataset.get_test_class_json(),
                                            num_classes=dataset.get_train_num_classes(),
                                            ignore_value=-1)

            trainer = SedTrainer(cfg=cfg, dataset=dataset)
            trainer.load_model()
            model = trainer.get_model()
            model.to("cuda")
            model.eval()

            with torch.no_grad():
                embeddings = np.zeros((len(images_path), 768))
                for i, gt in tqdm(enumerate(dataloader), total=len(dataloader), desc='Computing embeddings...'):
                    _, clip_features = model(gt)
                    embedding = clip_features["clip_vis_dense"]
                    embeddings[i, :] = embedding.squeeze().flatten(1).mean(axis=1).detach().cpu().numpy()
            return embeddings
        else:
            raise NotImplementedError()

    @classmethod
    def CALCULATE_EMBEDDINGS(cls, clip_type: MODEL_TYPES, images_path: List[str], dataset: Dataset, dataloader: torch.utils.data.DataLoader):
        if type(clip_type) == type(CLIP.OPENAI_ViTL):
            embeddings = cls.CALCULATE_EMBEDDINGS_INFERENCE(clip_type, images_path, dataset, dataloader)
            
            return embeddings.mean(axis=0)  # Average embeddings across all images
        elif type(clip_type) == type(SED.LARGE) or type(clip_type) == type(SED.BIG):
            embeddings = cls.CALCULATE_EMBEDDINGS_INFERENCE(clip_type, images_path, dataset, dataloader)
            
            return embeddings.mean(axis=0)  # Average embeddings across all images
        else:
            raise NotImplementedError()
        
    def load_embeddings(self, clip_type: MODEL_TYPES, datasets: List[Dataset], scannetpp_sensor_types: List[Literal['iphone', 'dslr']] = ['iphone']):
        """
        Load the embeddings of the given datasets and clip type.
        The embeddings are stored in a dictionary in which
        * the key is a string indicating the dataset and the domain from which they were been extracted (e.g. 'scannet/scene0009_00')
        * the value is a numpy array containing the embedding

        :param scannetpp_sensor_types: Only relevant for the scannetpp dataset, which stores embeddings
            under a per-sensor subtree (e.g. 'scannetpp/<env>/iphone/...' and 'scannetpp/<env>/dslr/...').
            Controls which of these sensor subtrees are loaded; ignored for every other dataset.
        """

        self._embeddings = {}

        for dataset in datasets:
            embeddings_path = os.path.join(self._embeddings_path, clip_type.value, dataset.get_dataset_name())
            is_scannetpp = dataset.get_dataset_name() == 'scannetpp'
            for root, dirs, files in os.walk(embeddings_path):
                for file in files:
                    if file.endswith('.npz') and self.__class__.ORCHESTRATOR_TYPE() in root:
                        embedding_key = os.path.join(dataset.get_dataset_name(), root.replace(embeddings_path, '')[1:])

                        if is_scannetpp and embedding_key.split('/')[2] not in scannetpp_sensor_types:
                            continue

                        if embedding_key.split('/')[1] not in self._environments_to_exclude:
                            self._embeddings[embedding_key.replace(f'/{self.__class__.ORCHESTRATOR_TYPE()}', '')] = np.load(os.path.join(root, file))['arr_0']
    
    
    def set_top_k(self, top_k):
        self._top_k = top_k

    def set_allow_same_dataset(self, allow):
        self._allow_same_dataset = allow

    def get_name(self):
        if self._allow_same_dataset:
            return f"SemLA_{self._merging_strategy.name}_{self._distance_function.name}_top{self._top_k}"
        else:
            return f"SemLA_{self._merging_strategy.name}_{self._distance_function.name}_top{self._top_k}_DIFF_DATASET"
    
    def get_dataset(self):
        return self._dataset
    
    def get_top_k(self):
        return self._top_k
    
    def set_merging_strategy(self, merging_strategy: MERGING_STRATEGY):
        self._merging_strategy = merging_strategy
    
    def get_merging_strategy(self):
        return self._merging_strategy
    
    def set_distance_function(self, distance_function: DISTANCE_FUNCTION):
        self._distance_function = distance_function
    
    def get_distance_function(self):
        return self._distance_function
    
    def get_top_k_embeddings(self, key_embedding, current_domain_name: str = None):
        """
        Returns the firts k embeddings based on distance function, expressed as a tuple (env_name, embedding_value). Always discard the first one because is the same as key_embeddings.
        
        :param self: Description
        :param key_embedding: Description
        :param distance_function: Description
        :type distance_function: DISTANCE_FUNCTION
        :param top_k: Description
        :type top_k: int
        """
        # Remove train/val from domain name
        current_domain_name = current_domain_name.replace('/train', '').replace('/val', '')
        if self._allow_same_dataset:
            # Select the firsts k + 1 adapters and then remove (if present) the adapter of the current environment
            
            # In this case, remove any other information from the current domain but consider only dataset_name/env_name
            if self._consider_only_dataset_name_and_environment_name:
                current_domain_name = '/'.join(current_domain_name.split('/')[:2])
            firsts_k = heapq.nsmallest(n=self._top_k+1, iterable=self._embeddings.items(), key=self._distance_function.value(key_embedding))
        else:
            # Remove embeddings current dataset first, then select firsts k
            embeddings_other_dataset = [(k,v) for k, v in self._embeddings.items() if current_domain_name.split('/')[0] != k.split('/')[0]]
            firsts_k = heapq.nsmallest(n=self._top_k+1, iterable=embeddings_other_dataset, key=self._distance_function.value(key_embedding))
        return [(k, v) for k, v in firsts_k if current_domain_name not in k][:self._top_k]
    
    def get_embeddings_weights(self, key_embedding, embeddings):
        return self._merging_strategy.value(embeddings=embeddings, key_embedding=key_embedding)  