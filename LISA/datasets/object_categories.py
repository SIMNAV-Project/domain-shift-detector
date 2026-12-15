import os 
from enum import Enum
from copy import deepcopy

from LISA.datasets.object_categories_files.colors.nyu40 import ORDERED_DICT_NYU40
from LISA.datasets.object_categories_files.colors.scannet200 import ORDERED_DICT_SCANNET_200
from LISA.datasets.object_categories_files.colors.scannetpp_top_100 import ORDERED_DICT_SCANNETPP_TOP_100
from LISA.datasets.object_categories_files.colors.scannetpp_all import ORDERED_DICT_SCANNETPP_ALL
from LISA.datasets.object_categories_files.colors.cityspaces import ORDERED_DICT_CITYSPACES, CITYSPACES_LABELS_MAPPING
from LISA.datasets.object_categories_files.colors.scannetpp_top_100_cityspaces import ORDERED_DICT_SCANNETPP_TOP_100_CITISPACES
from LISA.datasets.object_categories_files.colors.scannetpp_top_100_nyu40_cityspaces import ORDERED_DICT_SCANNETPP_TOP_100_NYU40_CITYSPACES
from LISA.datasets.object_categories_files.colors.generic_labels_small import ORDERED_DICT_GENERIC_LABELS_SMALL
from LISA.datasets.object_categories_files.colors.apartment_simulated import ORDERED_DICT_APARTMENT_SIMULATED

class ObjectCategories(Enum):
    """
    ENUM containg all the object categories used in the datasets of this project.
    To create a new object category, first add a new json in the "object_categories_files" folder containing a list of the categories' names.
    Then, create a new files in the "object_categories_files/colors" containig an ordered dict with the labels names and the relative colors.
        NB: the order of the categories in the json and in the color files must be the same.
    Then, add a new entry here with the following fields:
    * file: the path to the json file containing the categories and colors information, used by LISA.py for model's initialization
    * categories: the list of the categories names, obtained using the ordered dict in the color file
    * colors: the list of the categories colors, obtained using the ordered dict in the color file
    * name: the name of the category set, used for save results and adapters
    """

    NYU_40 = {
        'file': os.path.join(os.path.dirname(__file__), 'object_categories_files', 'nyu40.json'),
        'categories': [n for n in ORDERED_DICT_NYU40.keys()],
        'colors': [v for v in ORDERED_DICT_NYU40.values()],
        'name': 'NYU40'
    }

    SCANNET_200 = {
        'file': os.path.join(os.path.dirname(__file__), 'object_categories_files', 'scannet200.json'),
        'categories': [n for n in ORDERED_DICT_SCANNET_200.keys()],
        'colors': [v for v in ORDERED_DICT_SCANNET_200.values()],
        'name': 'SCANNET_200'
    }

    SCANNETPP_ALL = {
        'file': os.path.join(os.path.dirname(__file__), 'object_categories_files', 'scannetpp_all.json'),
        'categories': [n for n in ORDERED_DICT_SCANNETPP_ALL.keys()],
        'colors': [v for v in ORDERED_DICT_SCANNETPP_ALL.values()],
        'name': 'SCANNETPP_ALL'
    }

    SCANNETPP_TOP_100 = {
        'file': os.path.join(os.path.dirname(__file__), 'object_categories_files', 'scannetpp_top_100.json'),
        'categories': [n for n in ORDERED_DICT_SCANNETPP_TOP_100.keys()],
        'colors': [v for v in ORDERED_DICT_SCANNETPP_TOP_100.values()],
        'name': 'SCANNETPP_TOP_100'
    }

    CITYSPACES = {
        'file': os.path.join(os.path.dirname(__file__), 'object_categories_files', 'cityspaces.json'),
        'categories': [n for n in ORDERED_DICT_CITYSPACES.keys()],
        'colors': [v for v in ORDERED_DICT_CITYSPACES.values()],
        'cityspaces_labels_mapping': CITYSPACES_LABELS_MAPPING,
        'name': 'CITYSPACES'
    }

    SCANNETPP_TOP_100_CITYSPACES = {
        'file': os.path.join(os.path.dirname(__file__), 'object_categories_files', 'scannetpp_top_100_cityspaces.json'),
        'categories': [n for n in ORDERED_DICT_SCANNETPP_TOP_100_CITISPACES.keys()],
        'colors': [v for v in ORDERED_DICT_SCANNETPP_TOP_100_CITISPACES.values()],
        'name': 'SCANNETPP_TOP_100_CITYSPACES'
    }

    SCANNETPP_TOP_100_NYU40_CITYSPACES = {
        'file': os.path.join(os.path.dirname(__file__), 'object_categories_files', 'scannetpp_top_100_nyu40_cityspaces.json'),
        'categories': [n for n in ORDERED_DICT_SCANNETPP_TOP_100_NYU40_CITYSPACES.keys()],
        'colors': [v for v in ORDERED_DICT_SCANNETPP_TOP_100_NYU40_CITYSPACES.values()],
        'name': 'SCANNETPP_TOP_100_NYU40_CITYSPACES'
    }

    GENERIC_LABELS_SMALL = {
        'file': os.path.join(os.path.dirname(__file__), 'object_categories_files', 'generic_labels_small.json'),
        'categories': [n for n in ORDERED_DICT_GENERIC_LABELS_SMALL.keys()],
        'colors': [v for v in ORDERED_DICT_GENERIC_LABELS_SMALL.values()],
        'name': 'GENERIC_LABELS_SMALL'
    }
    
    APARTMENT_SIMULATED = {
        'file': os.path.join(os.path.dirname(__file__), 'object_categories_files', 'apartment_simulated.json'),
        'categories': [n for n in ORDERED_DICT_APARTMENT_SIMULATED.keys()],
        'colors': [v for v in ORDERED_DICT_APARTMENT_SIMULATED.values()],
        'name': 'APARTMENT_SIMULATED'
    }

    # This a "fake" label space, computed a runtime for training and testing.
    # Instead of mapping the labels to a close set (like NYU40 or SCANNETPP_TOP_100), it uses the raw labels of the ground truth, that are given in an open vocabulary manner
    OPEN_VOCAB = {
        'name': 'OPEN_VOCAB'
    }

    # This a "fake" label space, computed a runtime for testing in the tf-ctta scenario. 
    # It is a unified ensemble where all the labels from all datasets are combined together in a unique set of categories.
    UNION = {
        'name': 'UNION'
    }


class OCWrapper:
    def __init__(self, categories: ObjectCategories):
        self.object_categories_type = categories
        self.value = {}
        for k, v in categories.value.items():
            self.value[k] = deepcopy(v)
    

