"""
SemLA (per-frame adaptation) on a subset of the 8-domain ablation benchmark (Fig. 4 upper bound, run by the Slurm jobs).
For a plain run of all 50 sequences use scripts/test_tf_ctta_ablation_semla.py instead.

    python -m scripts.cluster.test_tf_ctta_ablation_semla --sequence_ids 0 1 2 3 4
"""
import argparse

from LISA.domain_shift_detectors.semla_domain_shift_detector import SemLADomainShiftDetector
from scripts.common.tf_ctta import BENCHMARK_ABLATION, add_sequence_arguments, select_sequences, run_sequences


def main():
    parser = add_sequence_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    args = parser.parse_args()

    run_sequences(sequences=select_sequences(args.sequence_ids, benchmark=BENCHMARK_ABLATION),
                  build_detector=SemLADomainShiftDetector,
                  allow_same_dataset=args.allow_same_dataset,
                  benchmark=BENCHMARK_ABLATION,
                  results_subpath='ablation_8env')


if __name__ == '__main__':
    main()
