class DomainShiftDetector:
    """
    This class is responsible for detecting domain shifts.
    TO create a new method for detecting domain shift during continual test time adaptation, simply extend this class and implement the following methods:
    * process_image_embedding: process the image embeddings to detect domain shifts.
    * new_dataset: notify the detector that a new dataset is being processed.
    * is_get_embedding_for_indexing: get the embedding to be used for indexing the adapters.
    * get_name: get the name of the domain shift detector.
    * step: reset the detector after computation (after inference).
    """
    def __init__(self):
        self._domain_shift_detected = False   

    def process_image_embedding(self, image_embedding):
        """
        Process the image embeddings to detect domain shifts.
        
        :param self: Description
        :param image_embeddings: Description
        """
        raise NotImplementedError()
    
    def new_dataset(self):
        """
        Notify the detector that a new dataset is being processed.
        
        :param self: Description
        """
        raise NotImplementedError()
    
    def get_embedding_for_indexing(self):
        """
        Get the embedding to be used for indexing the adapters.
        
        :param self: Description
        """
        raise NotImplementedError()
    
    def step(self):
        """
        Reset the detector after computation.
        
        :param self: Description
        """
        raise NotImplementedError()
    
    def get_name(self) -> str:
        """
        Get the name of the domain shift detector.
        
        :param self: Description
        :return: Description
        """
        raise NotImplementedError()
    
    def is_domain_shift_detected(self) -> bool:
        """
        Return whether a domain shift has been detected.
        
        :param self: Description
        :return: Description
        """
        return self._domain_shift_detected
    
    def get_indicators(self):
        raise NotImplementedError()
    
    def get_adapters_names(self):
        return None

    def on_adaptation(self, top_k_embeddings=None, weights=None):
        """
        Called after an adaptation (hotswap) happens. Override to react to adapter changes.
        
        :param self: Description
        :param top_k_embeddings: Description
        :param weights: Description
        """
        pass

    def should_swap(self, embedding_for_indexing, top_k_embeddings, weights):
        """
        Called after retrieval, before hotswap. Return False to veto the swap.
        Default: always swap.
        """
        return True
    
    def on_prediction(self, preds):
        """
        Called after inference. Override to react to model predictions (e.g. entropy).
        
        :param self: Description
        :param preds: Description
        """
        pass