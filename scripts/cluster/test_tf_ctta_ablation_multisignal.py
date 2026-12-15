"""
Signal ablation (Fig. 4): the multi-signal detector with a subset of its signals, on a subset of the 8-domain
ablation benchmark (run by the Slurm jobs). For a plain run of all 50 sequences use
scripts/test_tf_ctta_ablation_multisignal.py instead.

    python -m scripts.cluster.test_tf_ctta_ablation_multisignal --sequence_ids 0 1 2 3 4 --signals visual drift semantic_drift [--window 21] [--tau2 2.0] [--tau3 0.15] [--j_nearest 10]
"""
import argparse

from scripts.common.multisignal import SIGNALS, UNION_CLASS_NAMES, fusion_for, hyperparameters_folder, build_multisignal_detector
from scripts.common.tf_ctta import BENCHMARK_ABLATION, add_sequence_arguments, select_sequences, run_sequences


def main():
    parser = add_sequence_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument('--signals', nargs='+', choices=SIGNALS, required=True,
                        help='Active signals: visual (S1), drift (S2), semantic_drift (S3)')
    parser.add_argument('--window', type=int, default=21, help='w (paper: 21)')
    parser.add_argument('--tau2', type=float, default=2.0, help='tau2, threshold of S2 (paper: 2.0)')
    parser.add_argument('--tau3', type=float, default=0.15, help='tau3, threshold of S3 (paper: 0.15)')
    parser.add_argument('--j_nearest', type=int, default=10, help='J, nearest memory entries of S3 (paper: 10)')
    args = parser.parse_args()

    signals = [s for s in SIGNALS if s in args.signals]

    def build_detector():
        return build_multisignal_detector(signals, UNION_CLASS_NAMES[BENCHMARK_ABLATION], window=args.window,
                                          tau2=args.tau2, tau3=args.tau3, j_nearest=args.j_nearest)

    run_sequences(sequences=select_sequences(args.sequence_ids, benchmark=BENCHMARK_ABLATION),
                  build_detector=build_detector,
                  allow_same_dataset=args.allow_same_dataset,
                  benchmark=BENCHMARK_ABLATION,
                  save_subpath_prefix=hyperparameters_folder(args.window, args.tau2, args.tau3, args.j_nearest),
                  results_subpath=f'envs8/signals_deactivations/{"_".join(signals)}/{fusion_for(signals)}')


if __name__ == '__main__':
    main()
