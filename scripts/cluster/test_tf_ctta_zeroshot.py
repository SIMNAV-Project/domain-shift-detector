"""
Zero-shot baseline on a subset of the multi-sequence benchmark (run by the Slurm jobs).
For a plain run of all 50 sequences use scripts/test_tf_ctta_zeroshot.py instead.

    python -m scripts.cluster.test_tf_ctta_zeroshot --sequence_ids 0 1 2 3 4
"""
import argparse

from LISA.domain_shift_detectors.zeroshot_domain_shift_detector import ZeroShotDomainShiftDetector
from scripts.common.tf_ctta import add_sequence_arguments, select_sequences, run_sequences


def main():
    parser = add_sequence_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    args = parser.parse_args()

    run_sequences(sequences=select_sequences(args.sequence_ids),
                  build_detector=ZeroShotDomainShiftDetector,
                  allow_same_dataset=args.allow_same_dataset)


if __name__ == '__main__':
    main()
