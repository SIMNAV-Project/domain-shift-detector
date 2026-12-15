from collections import OrderedDict
import json
import os
from LISA.datasets.object_categories_files.colors.scannetpp_all import ORDERED_DICT_SCANNETPP_ALL

with open(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'scannetpp_top_100.json')) as f:
    scannetpp_top_100 = json.load(f)

ORDERED_DICT_SCANNETPP_TOP_100 = OrderedDict([(k, ORDERED_DICT_SCANNETPP_ALL[k]) for k in scannetpp_top_100])