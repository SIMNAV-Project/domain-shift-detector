"""
Train one LoRA adapter for SED-Large on each ACDC weather condition (clear, snow, night, fog, rain; Cityscapes labels).
Adapters are trained on the train split, validated on the val split, and saved in
LISA/adapters/sed_large/acdc/<condition>/train/CITYSPACES/lora/.
Conditions that already have an adapter are skipped, so an interrupted run can simply be restarted.

Run from the repository root:
    python -m scripts.train_adapters_acdc                          # all 5 conditions
    python -m scripts.train_adapters_acdc --conditions fog night   # some conditions
"""
import argparse

from LISA.configs import Configs
from LISA.LISA import LISA
from LISA.models.models_types import SED
from LISA.models.utils import MIOUEarlyStopping
from LISA.datasets.acdc.acdc_dataset import ACDCDataset
from LISA.datasets.object_categories import ObjectCategories, OCWrapper


CONDITIONS = ['clear', 'snow', 'night', 'fog', 'rain']

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--conditions', nargs='+', default=CONDITIONS, choices=CONDITIONS, help='Weather conditions to train on (default: all)')
parser.add_argument('--epochs', type=int, default=100, help='Maximum number of epochs (early stopping on validation mIoU)')
parser.add_argument('--batch_size', type=int, default=2, help='Number of samples per batch')
args = parser.parse_args()

lisa = LISA(adapters_path=Configs.ADAPTERS_PATH, results_path=Configs.RESULTS_PATH, embeddings_path=Configs.EMBEDDINGS_PATH)

for i, condition in enumerate(args.conditions):
    print(f'{i + 1} of {len(args.conditions)} -- Train adapter for {condition} (max epochs={args.epochs}, batch_size={args.batch_size})', flush=True)

    dataset = ACDCDataset(train_weather_condition=condition, train_split='train', test_weather_condition=condition, test_split='val', categories=OCWrapper(ObjectCategories.CITYSPACES))

    lisa.train_adapter(model_type=SED.LARGE, dataset=dataset, epochs=args.epochs, batch_size=args.batch_size,
                       early_stopping=MIOUEarlyStopping(patience=5, tolerance=.5),
                       do_validation=True, evaluation_step=1, resume=False, skip_existing=True)
