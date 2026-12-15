"""
Zero-shot (no adaptation) on a subset of the out-of-distribution benchmark (Table II, run by the Slurm jobs).
For a plain run of all 50 sequences use scripts/test_tf_ctta_ood_zeroshot.py instead.

    python -m scripts.cluster.test_tf_ctta_ood_zeroshot --sequence_ids 0 1 2 3 4
"""
import argparse

from LISA.domain_shift_detectors.zeroshot_domain_shift_detector import ZeroShotDomainShiftDetector
from scripts.common.tf_ctta import BENCHMARK_OOD, add_sequence_arguments, select_sequences, run_sequences


def main():
    parser = add_sequence_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    args = parser.parse_args()

    run_sequences(sequences=select_sequences(args.sequence_ids, benchmark=BENCHMARK_OOD),
                  build_detector=ZeroShotDomainShiftDetector,
                  allow_same_dataset=args.allow_same_dataset,
                  benchmark=BENCHMARK_OOD,
                  results_subpath='ablation_ood')


if __name__ == '__main__':
    main()
