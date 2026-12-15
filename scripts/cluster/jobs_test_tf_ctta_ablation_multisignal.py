"""
Submit the signal ablation (Fig. 4) as Slurm jobs: for every combination of signals, the 50 sequences of the
8-domain ablation benchmark split among --jobs jobs.

Run from the repository root on the cluster:
    python -m scripts.cluster.jobs_test_tf_ctta_ablation_multisignal [--signals visual drift] [--jobs 10] [--window 21] [--tau2 2.0] [--tau3 0.15] [--j_nearest 10] [--mail_user you@example.com] [--dry_run]
"""
import argparse

from scripts.cluster.slurm import add_slurm_arguments, submit_jobs
from scripts.common.multisignal import SIGNALS, SIGNAL_COMBINATIONS


def main():
    parser = add_slurm_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter), time='0-04:00:00')
    parser.add_argument('--signals', nargs='+', choices=SIGNALS, default=None,
                        help='Submit only this combination of signals (default: all 7 combinations)')
    parser.add_argument('--window', type=int, default=21, help='w (paper: 21)')
    parser.add_argument('--tau2', type=float, default=2.0, help='tau2, threshold of S2 (paper: 2.0)')
    parser.add_argument('--tau3', type=float, default=0.15, help='tau3, threshold of S3 (paper: 0.15)')
    parser.add_argument('--j_nearest', type=int, default=10, help='J, nearest memory entries of S3 (paper: 10)')
    args = parser.parse_args()

    combos = SIGNAL_COMBINATIONS if args.signals is None else [tuple(s for s in SIGNALS if s in args.signals)]
    for combo in combos:
        submit_jobs(args, name=f'test_tf_ctta_ablation_multisignal_{"_".join(combo)}', module='scripts.cluster.test_tf_ctta_ablation_multisignal',
                    extra_args=f'--allow_same_dataset --signals {" ".join(combo)} --window {args.window} --tau2 {args.tau2} --tau3 {args.tau3} --j_nearest {args.j_nearest}')


if __name__ == '__main__':
    main()
