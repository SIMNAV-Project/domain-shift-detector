"""
Submit Periodic baseline on the multi-sequence benchmark as Slurm jobs (the 50 sequences split among --jobs jobs).

Run from the repository root on the cluster:
    python -m scripts.cluster.jobs_test_tf_ctta_periodic [--jobs 10] [--frames 120] [--mail_user you@example.com] [--dry_run]
"""
import argparse

from scripts.cluster.slurm import add_slurm_arguments, submit_jobs


def main():
    parser = add_slurm_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument('--frames', type=int, default=120, help='Adapt every this many frames (paper: 120)')
    args = parser.parse_args()
    submit_jobs(args, name='test_tf_ctta_periodic', module='scripts.cluster.test_tf_ctta_periodic',
                extra_args=f'--allow_same_dataset --frames {args.frames}')


if __name__ == '__main__':
    main()
