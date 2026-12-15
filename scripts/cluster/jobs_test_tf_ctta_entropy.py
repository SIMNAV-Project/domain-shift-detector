"""
Submit Entropy baseline on the multi-sequence benchmark as Slurm jobs (the 50 sequences split among --jobs jobs).

Run from the repository root on the cluster:
    python -m scripts.cluster.jobs_test_tf_ctta_entropy [--jobs 10] [--window 50] [--threshold 0.05] [--mail_user you@example.com] [--dry_run]
"""
import argparse

from scripts.cluster.slurm import add_slurm_arguments, submit_jobs


def main():
    parser = add_slurm_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument('--window', type=int, default=50, help='Frames after an adaptation used to set the entropy baseline (paper: 50)')
    parser.add_argument('--threshold', type=float, default=0.05, help='Trigger when EMA entropy - baseline > threshold (paper: 0.05)')
    args = parser.parse_args()
    submit_jobs(args, name='test_tf_ctta_entropy', module='scripts.cluster.test_tf_ctta_entropy',
                extra_args=f'--allow_same_dataset --window {args.window} --threshold {args.threshold}')


if __name__ == '__main__':
    main()
