"""
Train one LoRA adapter for SED-Large on each ScanNet scene (707 scenes, NYU40 labels).
Adapters are saved in LISA/adapters/sed_large/scannet/<scene>_00/NYU40/lora/.
Scenes that already have an adapter are skipped, so an interrupted run can simply be restarted.

Run from the repository root:
    python -m scripts.train_adapters_scannet                                  # all scenes
    python -m scripts.train_adapters_scannet --envs scene0000 scene0001       # some scenes
"""
import argparse

from LISA.configs import Configs
from LISA.LISA import LISA
from LISA.models.models_types import SED
from LISA.models.utils import MIOUEarlyStopping
from LISA.datasets.scannet.scannet_dataset import ScannetDataset
from LISA.datasets.object_categories import ObjectCategories, OCWrapper


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--envs', nargs='+', default=Configs.SCANNET_SCENE_NAMES, help='ScanNet scenes to train on (default: all 707)')
parser.add_argument('--epochs', type=int, default=100, help='Maximum number of epochs (early stopping on validation mIoU)')
parser.add_argument('--batch_size', type=int, default=2, help='Number of samples per batch')
args = parser.parse_args()

lisa = LISA(adapters_path=Configs.ADAPTERS_PATH, results_path=Configs.RESULTS_PATH, embeddings_path=Configs.EMBEDDINGS_PATH)

for i, scene in enumerate(args.envs):
    print(f'{i + 1} of {len(args.envs)} -- Train adapter for {scene} (max epochs={args.epochs}, batch_size={args.batch_size})', flush=True)

    # Train on every 10th frame of sequence _00, validate on up to 100 other frames of the same sequence (offset by 5)
    dataset = ScannetDataset(train_env=f'{scene}_00', test_env=f'{scene}_00', categories=OCWrapper(ObjectCategories.NYU_40),
                             subsample_factor_train=10,
                             subsample_factor_test=10,
                             max_samples_test=100,
                             offset_test=5)

    lisa.train_adapter(model_type=SED.LARGE, dataset=dataset, epochs=args.epochs, batch_size=args.batch_size,
                       early_stopping=MIOUEarlyStopping(patience=5, tolerance=.5),
                       do_validation=True, evaluation_step=1, resume=False, skip_existing=True)
