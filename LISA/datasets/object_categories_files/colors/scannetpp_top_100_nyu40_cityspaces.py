from collections import OrderedDict
import json
import os
from LISA.datasets.object_categories_files.colors.scannetpp_top_100 import ORDERED_DICT_SCANNETPP_TOP_100
from LISA.datasets.object_categories_files.colors.nyu40 import ORDERED_DICT_NYU40
from LISA.datasets.object_categories_files.colors.cityspaces import ORDERED_DICT_CITYSPACES
import copy


with open(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'scannetpp_top_100_nyu40_cityspaces.json')) as f:
    scannetpp_top_100_nyu40_cityspaces = json.load(f)

combined_dict = copy.deepcopy(ORDERED_DICT_SCANNETPP_TOP_100)

for k, v in ORDERED_DICT_NYU40.items():
    if k not in combined_dict:
        combined_dict[k] = v

for k, v in ORDERED_DICT_CITYSPACES.items():
    if k not in combined_dict:
        combined_dict[k] = v

ORDERED_DICT_SCANNETPP_TOP_100_NYU40_CITYSPACES = combined_dict
