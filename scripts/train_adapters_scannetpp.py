"""
Train one LoRA adapter for SED-Large on each ScanNet++ scene (906 scenes, top-100 classes).
Adapters are trained on the iPhone frames and validated on the DSLR images, and saved in
LISA/adapters/sed_large/scannetpp/<scene>/iphone/SCANNETPP_TOP_100/lora/.
Scenes that already have an adapter are skipped, so an interrupted run can simply be restarted.

Run from the repository root:
    python -m scripts.train_adapters_scannetpp                                # all scenes
    python -m scripts.train_adapters_scannetpp --envs 0a5c013435 37562e7f48   # some scenes
"""
import argparse

from LISA.configs import Configs
from LISA.LISA import LISA
from LISA.models.models_types import SED
from LISA.models.utils import MIOUEarlyStopping, ADAPTER_TYPE
from LISA.datasets.scannetpp.scannetpp_dataset import ScannetppDataset
from LISA.datasets.object_categories import ObjectCategories, OCWrapper


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--envs', nargs='+', default=Configs.SCANNETPP_SCENE_NAMES, help='ScanNet++ scenes to train on (default: all 906)')
parser.add_argument('--epochs', type=int, default=100, help='Maximum number of epochs (early stopping on validation mIoU)')
parser.add_argument('--batch_size', type=int, default=2, help='Number of samples per batch')
args = parser.parse_args()

lisa = LISA(adapters_path=Configs.ADAPTERS_PATH, results_path=Configs.RESULTS_PATH, embeddings_path=Configs.EMBEDDINGS_PATH)

for i, scene in enumerate(args.envs):
    print(f'{i + 1} of {len(args.envs)} -- Train adapter for {scene} (max epochs={args.epochs}, batch_size={args.batch_size})', flush=True)

    dataset = ScannetppDataset(env=scene, train_sensor_type='iphone', test_sensor_type='dslr', categories=OCWrapper(ObjectCategories.SCANNETPP_TOP_100),
                               subsample_factor_train=2, max_samples_test=100)

    lisa.train_adapter(model_type=SED.LARGE, dataset=dataset, adapter_type=ADAPTER_TYPE.LORA, epochs=args.epochs, batch_size=args.batch_size,
                       early_stopping=MIOUEarlyStopping(patience=5, tolerance=.5),
                       do_validation=True, evaluation_step=1, resume=False, skip_existing=True)
