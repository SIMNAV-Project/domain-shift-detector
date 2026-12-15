"""
Periodic baseline on a subset of the multi-sequence benchmark (run by the Slurm jobs).
For a plain run of all 50 sequences use scripts/test_tf_ctta_periodic.py instead.

    python -m scripts.cluster.test_tf_ctta_periodic --sequence_ids 0 1 2 3 4 [--frames 120]
"""
import argparse

from LISA.domain_shift_detectors.periodic_domain_shift_detector import PeriodicDomainShiftDetector
from scripts.common.tf_ctta import add_sequence_arguments, select_sequences, run_sequences


def main():
    parser = add_sequence_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument('--frames', type=int, default=120, help='Adapt every this many frames (paper: 120)')
    args = parser.parse_args()

    def build_detector():
        return PeriodicDomainShiftDetector(window=args.frames)

    run_sequences(sequences=select_sequences(args.sequence_ids),
                  build_detector=build_detector,
                  allow_same_dataset=args.allow_same_dataset)


if __name__ == '__main__':
    main()
