"""
Submit the zero-shot baseline on the multi-sequence benchmark as Slurm jobs.

Run from the repository root on the cluster:
    python -m scripts.cluster.jobs_test_tf_ctta_zeroshot [--jobs 10] [--mail_user you@example.com] [--dry_run]
"""
import argparse

from scripts.cluster.slurm import add_slurm_arguments, submit_jobs


def main():
    args = add_slurm_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)).parse_args()
    submit_jobs(args, name='test_tf_ctta_zeroshot', module='scripts.cluster.test_tf_ctta_zeroshot', extra_args='--allow_same_dataset')


if __name__ == '__main__':
    main()
