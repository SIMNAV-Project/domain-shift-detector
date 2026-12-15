"""
Submit Multi-signal domain shift detector (ours) on the out-of-distribution benchmark (Table II) as Slurm jobs
(the 50 sequences split among --jobs jobs).

Run from the repository root on the cluster:
    python -m scripts.cluster.jobs_test_tf_ctta_ood_multisignal [--jobs 10] [--window 21] [--tau2 2.0] [--tau3 0.15] [--j_nearest 10] [--mail_user you@example.com] [--dry_run]
"""
import argparse

from scripts.cluster.slurm import add_slurm_arguments, submit_jobs


def main():
    parser = add_slurm_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter), time='0-04:00:00')
    parser.add_argument('--window', type=int, default=21, help='w (paper: 21)')
    parser.add_argument('--tau2', type=float, default=2.0, help='tau2, threshold of S2 (paper: 2.0)')
    parser.add_argument('--tau3', type=float, default=0.15, help='tau3, threshold of S3 (paper: 0.15)')
    parser.add_argument('--j_nearest', type=int, default=10, help='J, nearest memory entries of S3 (paper: 10)')
    args = parser.parse_args()
    submit_jobs(args, name='test_tf_ctta_ood_multisignal', module='scripts.cluster.test_tf_ctta_ood_multisignal',
                extra_args=f'--allow_same_dataset --window {args.window} --tau2 {args.tau2} --tau3 {args.tau3} --j_nearest {args.j_nearest}')


if __name__ == '__main__':
    main()
