from LISA.domain_shift_detectors.domain_shift_detector import DomainShiftDetector
from scipy.ndimage import gaussian_filter1d, sobel
import collections

import numpy as np

class PeriodicDomainShiftDetector(DomainShiftDetector):
    def __init__(self, window: int=10, use_last_embedding=True):
        super(PeriodicDomainShiftDetector, self).__init__()
        self._use_last_embedding = use_last_embedding
        self._last_embedding = None

        self._window = window

        self._count_increasing = 0

        self._image_embeddings = collections.deque()




    def get_name(self) -> str:
        return f"PERIODIC_DSD_LAST_EMBEDDING_{self._window}" if self._use_last_embedding else f"PERIODIC_DSD_MEAN_{self._window}"

    def process_image_embedding(self, image_embedding):
        # Reset domain adaptation
        self._domain_shift_detected = False

        self._last_embedding = image_embedding
        self._image_embeddings.append(image_embedding)
        if len(self._image_embeddings) > self._window:
            self._image_embeddings.popleft()


        if self._count_increasing % self._window == 0:
            
            self._domain_shift_detected = True
        
        self._count_increasing += 1
    
    def new_dataset(self):
        self._domain_shift_detected = True
    
    def get_embedding_for_indexing(self):
        if self._use_last_embedding:
            return self._last_embedding
        return np.mean(np.array(self._image_embeddings[-self._window:]), axis=0)
    
    def step(self):
        self._domain_shift_detected = False
    
    def get_indicators(self):
        return [0]
        