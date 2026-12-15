from LISA.domain_shift_detectors.domain_shift_detector import DomainShiftDetector
class SemLADomainShiftDetector(DomainShiftDetector):
    def __init__(self):
        super(SemLADomainShiftDetector, self).__init__()
        self._last_embedding = None

    def get_name(self) -> str:
        return "SemLA_DSD"

    def process_image_embedding(self, image_embedding):
        self._last_embedding = image_embedding
        self._domain_shift_detected = True
    
    def new_dataset(self):
        self._domain_shift_detected = True
    
    def get_embedding_for_indexing(self):
        return self._last_embedding
    
    def step(self):
        self._domain_shift_detected = False
    
    def get_indicators(self):
        return [1, 2]