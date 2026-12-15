"""
Builds the multi-signal domain shift detector, with any subset of its three signals (for the signal ablation, Fig. 4).

    visual          S1 visual change     (CLIP proximity trend, window w)
    drift           S2 adapter mismatch  (min cosine distance to the top-K adapters / value right after adaptation > tau2)
    semantic_drift  S3 semantic drift    (prediction semantics vs. memory of past adaptations, J nearest entries > tau3)
"""
from itertools import combinations

from LISA.datasets.object_categories import ObjectCategories
from LISA.domain_shift_detectors.multi_signal_detector import MultiSignalDomainShiftDetector
from LISA.domain_shift_detectors.signals.visual_change_signal import VisualChangeSignal
from LISA.domain_shift_detectors.signals.adapter_drift_signal import AdapterDriftSignal
from LISA.domain_shift_detectors.signals.semantic_drift_signal import SemanticDriftSignal

from scripts.common.sequences import BENCHMARK_MAIN, BENCHMARK_ABLATION, BENCHMARK_OOD


SIGNALS = ('visual', 'drift', 'semantic_drift')

# Every non-empty subset of the signals, in the order of the ablation table
SIGNAL_COMBINATIONS = [combo for r in range(1, len(SIGNALS) + 1) for combo in combinations(SIGNALS, r)]

# Class names of the UNION label space of each benchmark, in the order used by the model: the label sets merged
# in the order the datasets appear in a sequence.
_NYU_40 = ObjectCategories.NYU_40.value['categories']
_CITYSPACES = ObjectCategories.CITYSPACES.value['categories']
_SCANNETPP_TOP_100 = ObjectCategories.SCANNETPP_TOP_100.value['categories']
UNION_CLASS_NAMES = {
    BENCHMARK_MAIN: list(dict.fromkeys(_NYU_40 + _CITYSPACES + _SCANNETPP_TOP_100)),      # ScanNet, ACDC, ScanNet++, MUSES
    BENCHMARK_ABLATION: list(dict.fromkeys(_NYU_40 + _CITYSPACES + _SCANNETPP_TOP_100)),  # ScanNet, ACDC, ScanNet++, MUSES
    BENCHMARK_OOD: list(dict.fromkeys(_SCANNETPP_TOP_100 + _CITYSPACES)),                 # ScanNet++, ACDC
}


def fusion_for(signals):
    """Hierarchical fusion with all three signals, S2 or S3 for that pair, and every active signal otherwise."""
    if len(signals) == 3:
        return 'hierarchical'
    if set(signals) == {'drift', 'semantic_drift'}:
        return 'or'
    return 'and'


def hyperparameters_folder(window, tau2, tau3, j_nearest):
    return f'clip_window({window})_drift_threshold({float(tau2)})_sd_threshold({float(tau3)})_sd_nearest_novelty({j_nearest})'


def build_multisignal_detector(signals, class_names, window=21, tau2=2.0, tau3=0.15, j_nearest=10):
    """
    :param signals: subset of SIGNALS, in that order
    :param class_names: class names of the label space the model predicts in (UNION_CLASS_NAMES[benchmark])
    """
    assert signals and all(s in SIGNALS for s in signals), f'signals must be a non-empty subset of {SIGNALS}'
    detector_signals, thresholds = [], []
    if 'visual' in signals:
        # Binary (1 on trigger), so any threshold in (0, 1) works
        detector_signals.append(VisualChangeSignal(window=window))
        thresholds.append(0.5)
    if 'drift' in signals:
        detector_signals.append(AdapterDriftSignal(domain_mode='window', descriptor_mode='min', threshold_mode='relative', window=window))
        thresholds.append(tau2)
    if 'semantic_drift' in signals:
        # W_s = k_c = 5 and a memory of M = 50 adaptations
        detector_signals.append(SemanticDriftSignal(class_names=class_names, window=5, novelty_weight=0.5, top_k_classes=5,
                                                    max_memory=50, k_nearest_novelty=j_nearest))
        thresholds.append(tau3)
    # continuous=True: the detector state is kept across the domains of a sequence
    return MultiSignalDomainShiftDetector(signals=detector_signals, thresholds=thresholds, window=window,
                                          fusion=fusion_for(signals), continuous=True)
