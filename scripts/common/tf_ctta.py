"""
Runs domain shift detectors on the TF-CTTA multi-sequence benchmarks (see scripts/common/sequences.py).
SED-Large + SemLA adapter retrieval (top-5, softmax merging, Euclidean distance).
"""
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

from scripts.common.sequences import (N_SEQUENCES, BENCHMARK_MAIN, BENCHMARK_ABLATION, BENCHMARK_OOD,  # noqa: F401
                                     generate_sequences, sequence_hash, select_sequences)


MODEL_TYPE = SED.LARGE
CLIP_TYPE = CLIP.OPENAI_ViTL
TOP_K = 5
DEFAULT_ADAPTER_PATH = 'scannet/scene0000_00/NYU40/lora'
RESULTS_SUBPATH = 'multiple_sequences_2'


def build_testing_datasets(sequence):
    """Turn a sequence of the main (16 domains) or ablation (8 domains) benchmark into the list of test datasets."""
    testing_datasets = []
    current_round = 0
    for domain_count, env in enumerate(sequence):
        if domain_count > 0 and domain_count % 4 == 0:
            current_round += 1

        if domain_count % 4 <= 2:
            # Indoor domain: ScanNet in rounds 0 and 2, ScanNet++ in rounds 1 and 3
            if current_round == 0 or current_round == 2:
                testing_datasets.append(ScannetDataset(train_env=f'{env}_00', test_env=f'{env}_00', categories=OCWrapper(ObjectCategories.NYU_40), subsample_factor_test=5))
            else:
                testing_datasets.append(ScannetppDataset(env=env, train_sensor_type='dslr', test_sensor_type='iphone', categories=OCWrapper(ObjectCategories.SCANNETPP_TOP_100)))
        else:
            # Outdoor domain: ACDC conditions have no '_', MUSES ones are '<weather>_<time>'
            if '_' not in env:
                testing_datasets.append(ACDCDataset(train_weather_condition='fog', test_weather_condition=env, train_split='val', test_split='train', categories=OCWrapper(ObjectCategories.CITYSPACES)))
            else:
                weather, time = env.split('_')
                testing_datasets.append(MUSESDataset(train_weather_condition='fog', train_time='day', train_split='val', test_weather_condition=weather, test_time=time, test_split='train', categories=OCWrapper(ObjectCategories.CITYSPACES)))

    return testing_datasets


def build_testing_datasets_ood(sequence):
    """Turn a sequence of the OOD benchmark (3x ScanNet++ tested on DSLR images, 1x ACDC) into the list of test datasets."""
    testing_datasets = []
    for domain_count, env in enumerate(sequence):
        if domain_count < 3:
            testing_datasets.append(ScannetppDataset(env=env, train_sensor_type='iphone', test_sensor_type='dslr', categories=OCWrapper(ObjectCategories.SCANNETPP_TOP_100)))
        else:
            testing_datasets.append(ACDCDataset(train_weather_condition='fog', test_weather_condition=env, train_split='val', test_split='train', categories=OCWrapper(ObjectCategories.CITYSPACES)))
    return testing_datasets


def _reference_datasets_ood():
    """
    Adapter library of the OOD benchmark: ScanNet, ScanNet++ (iPhone) and MUSES only.
    ACDC has no adapter and ScanNet++ is tested on DSLR images, so every test domain is out of distribution.
    """
    muses = MUSESDataset(train_weather_condition='fog', train_time='day', train_split='train', test_weather_condition='snow', test_time='day', test_split='val', categories=OCWrapper(ObjectCategories.CITYSPACES))
    scannetpp = ScannetppDataset(env='0a5c013435', train_sensor_type='iphone', test_sensor_type='iphone', categories=OCWrapper(ObjectCategories.SCANNETPP_TOP_100))
    scannet = ScannetDataset(train_env='scene0009_00', test_env='scene0009_01', categories=OCWrapper(ObjectCategories.NYU_40))
    datasets = [scannet, scannetpp, muses]
    object_categories = [OCWrapper(ObjectCategories.NYU_40), OCWrapper(ObjectCategories.SCANNETPP_TOP_100), OCWrapper(ObjectCategories.CITYSPACES)]
    return datasets, object_categories


def _reference_datasets():
    """One dataset per source, used to locate the adapter embeddings and adapters on disk."""
    muses = MUSESDataset(train_weather_condition='fog', train_time='day', train_split='train', test_weather_condition='snow', test_time='day', test_split='val', categories=OCWrapper(ObjectCategories.CITYSPACES))
    acdc = ACDCDataset(train_weather_condition='fog', test_weather_condition='fog', train_split='train', test_split='val', categories=OCWrapper(ObjectCategories.CITYSPACES))
    scannetpp = ScannetppDataset(env='0a5c013435', train_sensor_type='dslr', test_sensor_type='iphone', categories=OCWrapper(ObjectCategories.SCANNETPP_TOP_100))
    scannet = ScannetDataset(train_env='scene0009_00', test_env='scene0009_01', categories=OCWrapper(ObjectCategories.NYU_40))
    datasets = [scannet, scannetpp, muses, acdc]
    object_categories = [OCWrapper(ObjectCategories.NYU_40), OCWrapper(ObjectCategories.SCANNETPP_TOP_100), OCWrapper(ObjectCategories.CITYSPACES), OCWrapper(ObjectCategories.CITYSPACES)]
    return datasets, object_categories


def run_sequences(sequences, build_detector, allow_same_dataset: bool = True, save_subpath_prefix: str = '',
                  benchmark: str = BENCHMARK_MAIN, results_subpath: str = RESULTS_SUBPATH):
    """
    Evaluate a domain shift detector on the given sequences.

    :param sequences: list of sequences of the benchmark (lists of scene names)
    :param build_detector: callable with no arguments that returns a fresh DomainShiftDetector
    :param allow_same_dataset: allow retrieving adapters trained on the same dataset as the test domain
    :param save_subpath_prefix: optional extra folder in front of the results subpath (e.g. hyperparameters)
    :param benchmark: BENCHMARK_MAIN, BENCHMARK_ABLATION or BENCHMARK_OOD (sets the test datasets and the adapter library)
    :param results_subpath: folder holding one results folder per sequence
    """
    if benchmark == BENCHMARK_OOD:
        datasets, object_categories_adapters = _reference_datasets_ood()
        testing_datasets_builder = build_testing_datasets_ood
    else:
        datasets, object_categories_adapters = _reference_datasets()
        testing_datasets_builder = build_testing_datasets

    lisa = LISA(adapters_path=Configs.ADAPTERS_PATH, results_path=Configs.RESULTS_PATH, embeddings_path=Configs.EMBEDDINGS_PATH)

    orchestrator = SemLAEmbeddingsOrchestrator(embeddings_path=Configs.EMBEDDINGS_PATH)
    # ScanNet++ descriptors are always computed on iPhone frames, the sensor the adapters are trained on
    orchestrator.load_embeddings(clip_type=CLIP_TYPE, datasets=datasets, scannetpp_sensor_types=['iphone'])
    orchestrator.set_merging_strategy(merging_strategy=MERGING_STRATEGY.SOFTMAX)
    orchestrator.set_distance_function(distance_function=DISTANCE_FUNCTION.EUCLIDEAN)
    orchestrator.set_top_k(top_k=TOP_K)
    orchestrator.set_allow_same_dataset(allow_same_dataset)

    # Union of all label spaces
    testing_labels_space = ObjectCategories.UNION

    for i, sequence in enumerate(sequences):
        print(f'[{i + 1}/{len(sequences)}] Sequence {sequence_hash(sequence)}: {" ".join(sequence)}', flush=True)

        adapter_manager = LoraAdapterManager(model_type=MODEL_TYPE, datasets=datasets, object_categories_list=object_categories_adapters)

        save_subpath = f'{results_subpath}/{sequence_hash(sequence)}'
        if save_subpath_prefix:
            save_subpath = f'{save_subpath_prefix}/{save_subpath}'

        lisa.evaluate_tf_ctta(model_type=MODEL_TYPE,
                              adapter_type=ADAPTER_TYPE.LORA,
                              object_categories=testing_labels_space,
                              datasets=testing_datasets_builder(sequence),
                              default_adapter_path=DEFAULT_ADAPTER_PATH,
                              clip_type=CLIP_TYPE,
                              embeddings_orchestrator=orchestrator,
                              adapter_manager=adapter_manager,
                              domain_shift_detector=build_detector(),
                              batch_size=1,
                              save_predictions=False,
                              make_video=False,
                              save_subpath=save_subpath)


def add_sequence_arguments(parser):
    """CLI arguments shared by all multi-sequence test scripts (every benchmark has N_SEQUENCES sequences)."""
    parser.add_argument("--sequence_ids", nargs='+', type=int, default=None,
                        help=f"Indices (0-{N_SEQUENCES - 1}) of the benchmark sequences to run. Default: all {N_SEQUENCES}.")
    parser.add_argument("--allow_same_dataset", action='store_true', default=True,
                        help="Allow retrieving adapters trained on the same dataset as the test domain (default: on)")
    parser.add_argument("--no_allow_same_dataset", dest='allow_same_dataset', action='store_false')
    return parser

