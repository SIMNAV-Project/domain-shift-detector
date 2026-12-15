"""
Multi-signal domain shift detector (ours) on the TF-CTTA multi-sequence benchmark: 50 sequences x 16 domains,
evaluated one after another. Three signals, fused hierarchically:
    S1 visual change     (CLIP proximity trend, window w)
    S2 adapter mismatch  (min cosine distance to the top-K adapters / value right after adaptation > tau2)
    S3 semantic drift    (prediction semantics vs. memory of past adaptations, J nearest entries > tau3)
    trigger = (S2 or S3) if S1 fires, else (S2 and S3)
Defaults are the paper hyperparameters: w = 21, tau2 = 2.0, tau3 = 0.15, J = 10 (the real-robot run uses tau2 = 1.5).

Each sequence follows the fixed pattern
    3x ScanNet, 1x ACDC, 3x ScanNet++, 1x ACDC, 3x ScanNet, 1x MUSES, 3x ScanNet++, 1x MUSES
and the 50 sequences are drawn with a fixed seed, so every method sees the same sequences.

Run from the repository root:
    python -m scripts.test_tf_ctta_multisignal [--window 21] [--tau2 2.0] [--tau3 0.15] [--j_nearest 10]   # all 50 sequences
    python -m scripts.test_tf_ctta_multisignal --n_sequences 1                                             # only the first sequence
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
from LISA.domain_shift_detectors.multi_signal_detector import MultiSignalDomainShiftDetector
from LISA.domain_shift_detectors.signals.visual_change_signal import VisualChangeSignal
from LISA.domain_shift_detectors.signals.adapter_drift_signal import AdapterDriftSignal
from LISA.domain_shift_detectors.signals.semantic_drift_signal import SemanticDriftSignal


N_SEQUENCES = 50
SEED = 10
SCENES_ACDC = ['clear', 'night', 'fog', 'rain', 'snow']
SCENES_MUSES = ['clear_day', 'clear_night', 'rain_day', 'rain_night', 'snow_day', 'snow_night', 'fog_day', 'fog_night']

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--n_sequences', type=int, default=N_SEQUENCES,
                    help=f'Number of sequences to test, starting from the first one (default: {N_SEQUENCES})')
parser.add_argument('--window', type=int, default=21, help='w: window of the visual change signal and of the mean CLIP embedding used by S2 and for retrieval (paper: 21)')
parser.add_argument('--tau2', type=float, default=2.0, help='tau2: threshold of the adapter mismatch signal S2 (paper: 2.0)')
parser.add_argument('--tau3', type=float, default=0.15, help='tau3: threshold of the semantic drift signal S3 (paper: 0.15)')
parser.add_argument('--j_nearest', type=int, default=10, help='J: nearest memory entries used by S3 (paper: 10)')
args = parser.parse_args()
if not 1 <= args.n_sequences <= N_SEQUENCES:
    parser.error(f'--n_sequences must be between 1 and {N_SEQUENCES}')


# Class names of the UNION label space, in the order used by the model: the label sets merged in the order the
# datasets appear in every sequence (ScanNet NYU40, ACDC Cityscapes, ScanNet++ top-100).
UNION_CLASS_NAMES = list(dict.fromkeys(ObjectCategories.NYU_40.value['categories'] +
                                       ObjectCategories.CITYSPACES.value['categories'] +
                                       ObjectCategories.SCANNETPP_TOP_100.value['categories']))


def build_detector():
    signals = [
        # S1: binary (1 on trigger), so any threshold in (0, 1) works
        VisualChangeSignal(window=args.window),
        # S2: delta_i = min_k (1 - cos(mean of last w CLIP features, C_k)), divided by its value right after adaptation
        AdapterDriftSignal(domain_mode='window', descriptor_mode='min', threshold_mode='relative', window=args.window),
        # S3: min(1, (d_emb + d_nov) / 2) with W_s = k_c = 5 and a memory of M = 50 adaptations
        SemanticDriftSignal(class_names=UNION_CLASS_NAMES,
                            window=5, novelty_weight=0.5, top_k_classes=5, max_memory=50, k_nearest_novelty=args.j_nearest),
    ]
    # continuous=True: the detector state is kept across the 16 domains of a sequence
    return MultiSignalDomainShiftDetector(signals=signals, thresholds=[0.5, args.tau2, args.tau3], window=args.window,
                                          fusion='hierarchical', continuous=True)


results_folder = f'clip_window({args.window})_drift_threshold({args.tau2})_sd_threshold({args.tau3})_sd_nearest_novelty({args.j_nearest})'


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
                          save_subpath=f'{results_folder}/multiple_sequences_2/{sequence_hash}')
