"""
Submit DSS baseline on the multi-sequence benchmark as Slurm jobs (the 50 sequences split among --jobs jobs).

Run from the repository root on the cluster:
    python -m scripts.cluster.jobs_test_tf_ctta_dss [--jobs 10] [--batch_size 50] [--k 3.0] [--mail_user you@example.com] [--dry_run]
"""
import argparse

from scripts.cluster.slurm import add_slurm_arguments, submit_jobs


def main():
    parser = add_slurm_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument('--batch_size', type=int, default=50, help='Frames averaged into each batch mean (paper: 50)')
    parser.add_argument('--k', type=float, default=3.0, help='Trigger when DSS > k * moving average of DSS (paper: 3.0)')
    args = parser.parse_args()
    submit_jobs(args, name='test_tf_ctta_dss', module='scripts.cluster.test_tf_ctta_dss',
                extra_args=f'--allow_same_dataset --batch_size {args.batch_size} --k {args.k}')


if __name__ == '__main__':
    main()
