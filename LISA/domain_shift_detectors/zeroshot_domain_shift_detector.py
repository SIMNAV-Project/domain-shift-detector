from LISA.domain_shift_detectors.domain_shift_detector import DomainShiftDetector
from scipy.ndimage import gaussian_filter1d, sobel
import collections

import numpy as np

class ZeroShotDomainShiftDetector(DomainShiftDetector):
    def __init__(self):
        super(ZeroShotDomainShiftDetector, self).__init__()


    def get_name(self) -> str:
        return f"ZEROSHOT_DSD"

    def process_image_embedding(self, image_embedding):
        pass
            
    
    def new_dataset(self):
        pass
    
    def get_embedding_for_indexing(self):
        pass
    
    def step(self):
        pass
    
    def get_indicators(self):
        return [0]
        