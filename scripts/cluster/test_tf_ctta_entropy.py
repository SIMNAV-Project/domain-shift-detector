"""
Entropy baseline on a subset of the multi-sequence benchmark (run by the Slurm jobs).
For a plain run of all 50 sequences use scripts/test_tf_ctta_entropy.py instead.

    python -m scripts.cluster.test_tf_ctta_entropy --sequence_ids 0 1 2 3 4 [--window 50] [--threshold 0.05]
"""
import argparse

from LISA.domain_shift_detectors.entropy_domain_shift_detector import EntropyDomainShiftDetector
from scripts.common.tf_ctta import add_sequence_arguments, select_sequences, run_sequences


def main():
    parser = add_sequence_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument('--window', type=int, default=50, help='Frames after an adaptation used to set the entropy baseline (paper: 50)')
    parser.add_argument('--threshold', type=float, default=0.05, help='Trigger when EMA entropy - baseline > threshold (paper: 0.05)')
    args = parser.parse_args()

    def build_detector():
        return EntropyDomainShiftDetector(window=args.window, ema_threshold=args.threshold)

    run_sequences(sequences=select_sequences(args.sequence_ids),
                  build_detector=build_detector,
                  allow_same_dataset=args.allow_same_dataset)


if __name__ == '__main__':
    main()
