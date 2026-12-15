"""
Multi-signal domain shift detector (ours) on a subset of the multi-sequence benchmark (run by the Slurm jobs).
For a plain run of all 50 sequences use scripts/test_tf_ctta_multisignal.py instead.

    python -m scripts.cluster.test_tf_ctta_multisignal --sequence_ids 0 1 2 3 4 [--window 21] [--tau2 2.0] [--tau3 0.15] [--j_nearest 10]
"""
import argparse

from LISA.datasets.object_categories import ObjectCategories
from LISA.domain_shift_detectors.multi_signal_detector import MultiSignalDomainShiftDetector
from LISA.domain_shift_detectors.signals.visual_change_signal import VisualChangeSignal
from LISA.domain_shift_detectors.signals.adapter_drift_signal import AdapterDriftSignal
from LISA.domain_shift_detectors.signals.semantic_drift_signal import SemanticDriftSignal
from scripts.common.tf_ctta import add_sequence_arguments, select_sequences, run_sequences


# Class names of the UNION label space, in the order used by the model: the label sets merged in the order the
# datasets appear in every sequence (ScanNet NYU40, ACDC Cityscapes, ScanNet++ top-100).
UNION_CLASS_NAMES = list(dict.fromkeys(ObjectCategories.NYU_40.value['categories'] +
                                       ObjectCategories.CITYSPACES.value['categories'] +
                                       ObjectCategories.SCANNETPP_TOP_100.value['categories']))


def main():
    parser = add_sequence_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument('--window', type=int, default=21, help='w (paper: 21)')
    parser.add_argument('--tau2', type=float, default=2.0, help='tau2, threshold of S2 (paper: 2.0)')
    parser.add_argument('--tau3', type=float, default=0.15, help='tau3, threshold of S3 (paper: 0.15)')
    parser.add_argument('--j_nearest', type=int, default=10, help='J, nearest memory entries of S3 (paper: 10)')
    args = parser.parse_args()

    def build_detector():
        signals = [
            VisualChangeSignal(window=args.window),
            AdapterDriftSignal(domain_mode='window', descriptor_mode='min', threshold_mode='relative', window=args.window),
            SemanticDriftSignal(class_names=UNION_CLASS_NAMES,
                                window=5, novelty_weight=0.5, top_k_classes=5, max_memory=50, k_nearest_novelty=args.j_nearest),
        ]
        return MultiSignalDomainShiftDetector(signals=signals, thresholds=[0.5, args.tau2, args.tau3], window=args.window,
                                              fusion='hierarchical', continuous=True)

    run_sequences(sequences=select_sequences(args.sequence_ids),
                  build_detector=build_detector,
                  allow_same_dataset=args.allow_same_dataset,
                  save_subpath_prefix=f'clip_window({args.window})_drift_threshold({args.tau2})_sd_threshold({args.tau3})_sd_nearest_novelty({args.j_nearest})')


if __name__ == '__main__':
    main()
