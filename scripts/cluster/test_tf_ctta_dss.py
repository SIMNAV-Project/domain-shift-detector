"""
DSS baseline on a subset of the multi-sequence benchmark (run by the Slurm jobs).
For a plain run of all 50 sequences use scripts/test_tf_ctta_dss.py instead.

    python -m scripts.cluster.test_tf_ctta_dss --sequence_ids 0 1 2 3 4 [--batch_size 50] [--k 3.0]
"""
import argparse

from LISA.domain_shift_detectors.dss_domain_shift_detector import DSSDomainShiftDetector
from scripts.common.tf_ctta import add_sequence_arguments, select_sequences, run_sequences


def main():
    parser = add_sequence_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument('--batch_size', type=int, default=50, help='Frames averaged into each batch mean (paper: 50)')
    parser.add_argument('--k', type=float, default=3.0, help='Trigger when DSS > k * moving average of DSS (paper: 3.0)')
    args = parser.parse_args()

    def build_detector():
        return DSSDomainShiftDetector(batch_size=args.batch_size, k=args.k)

    run_sequences(sequences=select_sequences(args.sequence_ids),
                  build_detector=build_detector,
                  allow_same_dataset=args.allow_same_dataset)


if __name__ == '__main__':
    main()
