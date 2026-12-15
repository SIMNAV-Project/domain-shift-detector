from collections import OrderedDict

from LISA.datasets.object_categories_files.scannet200_constants import CLASS_LABELS_200, VALID_CLASS_IDS_200, SCANNET_COLOR_MAP_200

ORDERED_DICT_SCANNET_200 = OrderedDict([
    (name, tuple(int(c) for c in SCANNET_COLOR_MAP_200[class_id]))
    for name, class_id in zip(CLASS_LABELS_200, VALID_CLASS_IDS_200)
])
