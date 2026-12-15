"""
Train one LoRA adapter for SED-Large on each MUSES condition: {clear, snow, fog, rain} x {day, night}, 8 in total (Cityscapes labels).
Adapters are trained on the train split, validated on the val split, and saved in
LISA/adapters/sed_large/muses/<weather>/<time>/train/CITYSPACES/lora/.
Conditions that already have an adapter are skipped, so an interrupted run can simply be restarted.

Run from the repository root:
    python -m scripts.train_adapters_muses                                   # all 8 conditions
    python -m scripts.train_adapters_muses --conditions fog_day snow_night   # some conditions
"""
import argparse

from LISA.configs import Configs
from LISA.LISA import LISA
from LISA.models.models_types import SED
from LISA.models.utils import MIOUEarlyStopping
from LISA.datasets.muses.muses_dataset import MUSESDataset
from LISA.datasets.object_categories import ObjectCategories, OCWrapper


CONDITIONS = [f'{weather}_{time}' for weather in ['clear', 'snow', 'fog', 'rain'] for time in ['day', 'night']]

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--conditions', nargs='+', default=CONDITIONS, choices=CONDITIONS, help='<weather>_<time> conditions to train on (default: all 8)')
parser.add_argument('--epochs', type=int, default=100, help='Maximum number of epochs (early stopping on validation mIoU)')
parser.add_argument('--batch_size', type=int, default=2, help='Number of samples per batch')
args = parser.parse_args()

lisa = LISA(adapters_path=Configs.ADAPTERS_PATH, results_path=Configs.RESULTS_PATH, embeddings_path=Configs.EMBEDDINGS_PATH)

for i, condition in enumerate(args.conditions):
    weather, time = condition.split('_')
    print(f'{i + 1} of {len(args.conditions)} -- Train adapter for {weather} {time} (max epochs={args.epochs}, batch_size={args.batch_size})', flush=True)

    dataset = MUSESDataset(train_weather_condition=weather, train_time=time, train_split='train', test_weather_condition=weather, test_time=time, test_split='val', categories=OCWrapper(ObjectCategories.CITYSPACES))

    lisa.train_adapter(model_type=SED.LARGE, dataset=dataset, epochs=args.epochs, batch_size=args.batch_size,
                       early_stopping=MIOUEarlyStopping(patience=5, tolerance=.5),
                       do_validation=True, evaluation_step=1, resume=False, skip_existing=True)
