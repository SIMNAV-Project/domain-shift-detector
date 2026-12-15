"""
Entropy baseline (EmbodiTTA, Ma et al., 2025) on the TF-CTTA multi-sequence benchmark: 50 sequences x 16 domains,
evaluated one after another. Adaptation is triggered when the EMA of the prediction entropy deviates from its
post-adaptation baseline by more than --threshold.

Each sequence follows the fixed pattern
    3x ScanNet, 1x ACDC, 3x ScanNet++, 1x ACDC, 3x ScanNet, 1x MUSES, 3x ScanNet++, 1x MUSES
and the 50 sequences are drawn with a fixed seed, so every method sees the same sequences.

Run from the repository root:
    python -m scripts.test_tf_ctta_entropy [--window 50] [--threshold 0.05]   # all 50 sequences
    python -m scripts.test_tf_ctta_entropy --n_sequences 1                    # only the first sequence
"""
import argparse
import hashlib

import numpy as np

from LISA.configs import Configs
from LISA.LISA import LISA
from LISA.datasets.muses.muses_dataset import MUSESDataset
from LISA.datasets.acdc.acdc_dataset import ACDCDataset
from LISA.datasets.object_categories import ObjectCategories, OCWrapper
from LISA.datasets.scannetpp.scannetpp_dataset import ScannetppDataset
from LISA.datasets.scannet.scannet_dataset import ScannetDataset
from LISA.orchestrators.semla_embeddings_orchestrator import SemLAEmbeddingsOrchestrator
from LISA.configs_orchestrator import MERGING_STRATEGY, DISTANCE_FUNCTION
from LISA.models.models_types import SED, CLIP
from LISA.adatpters_managers.lora_adapter_manager import LoraAdapterManager
from LISA.models.utils import ADAPTER_TYPE
from LISA.domain_shift_detectors.entropy_domain_shift_detector import EntropyDomainShiftDetector


N_SEQUENCES = 50
SEED = 10
SCENES_ACDC = ['clear', 'night', 'fog', 'rain', 'snow']
SCENES_MUSES = ['clear_day', 'clear_night', 'rain_day', 'rain_night', 'snow_day', 'snow_night', 'fog_day', 'fog_night']

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--n_sequences', type=int, default=N_SEQUENCES,
                    help=f'Number of sequences to test, starting from the first one (default: {N_SEQUENCES})')
parser.add_argument('--window', type=int, default=50, help='Frames after an adaptation used to set the entropy baseline (paper: 50)')
parser.add_argument('--threshold', type=float, default=0.05, help='Trigger when EMA entropy - baseline > threshold (paper: 0.05)')
args = parser.parse_args()
if not 1 <= args.n_sequences <= N_SEQUENCES:
    parser.error(f'--n_sequences must be between 1 and {N_SEQUENCES}')


def build_detector():
    return EntropyDomainShiftDetector(window=args.window, ema_threshold=args.threshold)


# ---------------------------------------------------------------------------
# 1. Generate the 50 benchmark sequences and keep the first n_sequences.
#    All 50 are always drawn, so the first n are the same whatever n is.
# ---------------------------------------------------------------------------
np.random.seed(SEED)


def draw(scenes, n):
    return [scenes[i] for i in np.random.randint(len(scenes), size=(n))]


sequences = []
for _ in range(N_SEQUENCES):
    sequences.append(draw(Configs.SCANNET_SCENE_NAMES, 3) + draw(SCENES_ACDC, 1) +
                     draw(Configs.SCANNETPP_SCENE_NAMES, 3) + draw(SCENES_ACDC, 1) +
                     draw(Configs.SCANNET_SCENE_NAMES, 3) + draw(SCENES_MUSES, 1) +
                     draw(Configs.SCANNETPP_SCENE_NAMES, 3) + draw(SCENES_MUSES, 1))
sequences = sequences[:args.n_sequences]


# ---------------------------------------------------------------------------
# 2. Set up LISA, the adapter library and the CLIP embeddings
# ---------------------------------------------------------------------------
# One dataset per source, used to locate the adapter embeddings and adapters on disk
reference_datasets = [
    ScannetDataset(train_env='scene0009_00', test_env='scene0009_01', categories=OCWrapper(ObjectCategories.NYU_40)),
    ScannetppDataset(env='0a5c013435', train_sensor_type='dslr', test_sensor_type='iphone', categories=OCWrapper(ObjectCategories.SCANNETPP_TOP_100)),
    MUSESDataset(train_weather_condition='fog', train_time='day', train_split='train', test_weather_condition='snow', test_time='day', test_split='val', categories=OCWrapper(ObjectCategories.CITYSPACES)),
    ACDCDataset(train_weather_condition='fog', test_weather_condition='fog', train_split='train', test_split='val', categories=OCWrapper(ObjectCategories.CITYSPACES)),
]
reference_categories = [OCWrapper(ObjectCategories.NYU_40), OCWrapper(ObjectCategories.SCANNETPP_TOP_100), OCWrapper(ObjectCategories.CITYSPACES), OCWrapper(ObjectCategories.CITYSPACES)]

lisa = LISA(adapters_path=Configs.ADAPTERS_PATH, results_path=Configs.RESULTS_PATH, embeddings_path=Configs.EMBEDDINGS_PATH)

orchestrator = SemLAEmbeddingsOrchestrator(embeddings_path=Configs.EMBEDDINGS_PATH)
orchestrator.load_embeddings(clip_type=CLIP.OPENAI_ViTL, datasets=reference_datasets)
orchestrator.set_merging_strategy(merging_strategy=MERGING_STRATEGY.SOFTMAX)
orchestrator.set_distance_function(distance_function=DISTANCE_FUNCTION.EUCLIDEAN)
orchestrator.set_top_k(top_k=5)
orchestrator.set_allow_same_dataset(True)


# ---------------------------------------------------------------------------
# 3. Evaluate every sequence
# ---------------------------------------------------------------------------
for seq_idx, sequence in enumerate(sequences):
    sequence_hash = hashlib.md5(" ".join(sequence).encode()).hexdigest()
    print(f'[{seq_idx + 1}/{len(sequences)}] Sequence {sequence_hash}: {" ".join(sequence)}', flush=True)

    # Build the 16 test domains: positions 0-2 of each group of 4 are indoor
    # (ScanNet in groups 0 and 2, ScanNet++ in groups 1 and 3), position 3 is outdoor (ACDC or MUSES)
    testing_datasets = []
    for domain_count, env in enumerate(sequence):
        group = domain_count // 4
        if domain_count % 4 <= 2:
            if group in (0, 2):
                testing_datasets.append(ScannetDataset(train_env=f'{env}_00', test_env=f'{env}_00', categories=OCWrapper(ObjectCategories.NYU_40), subsample_factor_test=5))
            else:
                testing_datasets.append(ScannetppDataset(env=env, train_sensor_type='dslr', test_sensor_type='iphone', categories=OCWrapper(ObjectCategories.SCANNETPP_TOP_100)))
        elif '_' not in env:
            testing_datasets.append(ACDCDataset(train_weather_condition='fog', test_weather_condition=env, train_split='val', test_split='train', categories=OCWrapper(ObjectCategories.CITYSPACES)))
        else:
            weather, time = env.split('_')
            testing_datasets.append(MUSESDataset(train_weather_condition='fog', train_time='day', train_split='val', test_weather_condition=weather, test_time=time, test_split='train', categories=OCWrapper(ObjectCategories.CITYSPACES)))

    adapter_manager = LoraAdapterManager(model_type=SED.LARGE, datasets=reference_datasets, object_categories_list=reference_categories)

    lisa.evaluate_tf_ctta(model_type=SED.LARGE,
                          adapter_type=ADAPTER_TYPE.LORA,
                          object_categories=ObjectCategories.UNION,
                          datasets=testing_datasets,
                          default_adapter_path='scannet/scene0000_00/NYU40/lora',
                          clip_type=CLIP.OPENAI_ViTL,
                          embeddings_orchestrator=orchestrator,
                          adapter_manager=adapter_manager,
                          domain_shift_detector=build_detector(),
                          batch_size=1,
                          save_predictions=False,
                          make_video=False,
                          save_subpath=f'multiple_sequences_2/{sequence_hash}')
