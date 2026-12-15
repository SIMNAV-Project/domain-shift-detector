"""
Definition of the TF-CTTA multi-sequence benchmarks (lightweight: only numpy and LISA.configs).

Three benchmarks, each with 50 sequences drawn from a fixed seed, so every method (and the cluster or
local runners) is evaluated on exactly the same sequences:

    main      (Table I)   16 domains: 3x ScanNet, 1x ACDC, 3x ScanNet++, 1x ACDC, 3x ScanNet, 1x MUSES, 3x ScanNet++, 1x MUSES
    ablation  (Fig. 4)     8 domains: 3x ScanNet, 1x ACDC, 3x ScanNet++, 1x MUSES
    ood       (Table II)   4 domains: 3x ScanNet++ (DSLR), 1x ACDC
"""
import hashlib

import numpy as np

from LISA.configs import Configs


N_SEQUENCES = 50
SEQUENCES_SEED = 10

BENCHMARK_MAIN = 'main'
BENCHMARK_ABLATION = 'ablation'
BENCHMARK_OOD = 'ood'
BENCHMARKS = (BENCHMARK_MAIN, BENCHMARK_ABLATION, BENCHMARK_OOD)

SCENES_ACDC = ['clear', 'night', 'fog', 'rain', 'snow']
SCENES_MUSES = ['clear_day', 'clear_night', 'rain_day', 'rain_night', 'snow_day', 'snow_night', 'fog_day', 'fog_night']


def _draw(scenes, n):
    return [scenes[i] for i in np.random.randint(len(scenes), size=(n))]


def _pattern(benchmark: str):
    """Scene lists drawn, in order, for one sequence of the given benchmark."""
    scannet, scannetpp = Configs.SCANNET_SCENE_NAMES, Configs.SCANNETPP_SCENE_NAMES
    if benchmark == BENCHMARK_MAIN:
        return [(scannet, 3), (SCENES_ACDC, 1), (scannetpp, 3), (SCENES_ACDC, 1),
                (scannet, 3), (SCENES_MUSES, 1), (scannetpp, 3), (SCENES_MUSES, 1)]
    if benchmark == BENCHMARK_ABLATION:
        return [(scannet, 3), (SCENES_ACDC, 1), (scannetpp, 3), (SCENES_MUSES, 1)]
    if benchmark == BENCHMARK_OOD:
        return [(scannetpp, 3), (SCENES_ACDC, 1)]
    raise ValueError(f'Unknown benchmark: {benchmark}. Choose from {BENCHMARKS}')


def generate_sequences(n_sequences: int = N_SEQUENCES, seed: int = SEQUENCES_SEED, benchmark: str = BENCHMARK_MAIN):
    """
    Generate the sequences of a benchmark. The draw order matches the original cluster
    launchers, so the sequences (and their result folders) are identical.
    """
    pattern = _pattern(benchmark)

    rng_state = np.random.get_state()
    np.random.seed(seed)

    sequences = []
    for _ in range(n_sequences):
        current = []
        for scenes, n in pattern:
            current += _draw(scenes, n)
        sequences.append(current)

    np.random.set_state(rng_state)
    return sequences


def sequence_hash(sequence) -> str:
    return hashlib.md5(" ".join(sequence).encode()).hexdigest()


def select_sequences(sequence_ids=None, benchmark: str = BENCHMARK_MAIN):
    sequences = generate_sequences(benchmark=benchmark)
    if sequence_ids is None:
        return sequences
    return [sequences[i] for i in sequence_ids]
