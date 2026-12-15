from peft.peft_model import PeftModel
from LISA.models.utils import hotswap_adapter

PeftModel.hotswap_adapter = hotswap_adapter

