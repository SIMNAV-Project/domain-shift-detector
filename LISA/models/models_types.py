from enum import Enum

class MODEL_TYPES(Enum):
    pass


class SED(MODEL_TYPES):
    BIG = 'sed_big'
    BIG_FAST = 'sed_big_fast'
    
    LARGE = 'sed_large'
    LARGE_FAST = 'sed_large_fast'

class CATSEG(MODEL_TYPES):
    BIG = 'catseg_big'
    LARGE = 'catseg_large'

class CLIP(MODEL_TYPES):
    OPENAI_ViTL = 'openai_vit_l'