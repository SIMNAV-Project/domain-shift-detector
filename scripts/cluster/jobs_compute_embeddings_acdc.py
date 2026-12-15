"""
Submit the ACDC SemLA descriptor computation as a single Slurm job running scripts/compute_embeddings_acdc.py
(all 5 conditions, one after the other).

Run from the repository root on the cluster:
    python -m scripts.cluster.jobs_compute_embeddings_acdc [--mail_user you@example.com] [--dry_run]
"""
import argparse

from scripts.cluster.slurm import add_slurm_arguments, submit


def main():
    args = add_slurm_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter),
                               jobs=1, gpus='--gpus 1 -C "thin"', time='0-02:00:00').parse_args()

    submit(args, name='compute_embeddings_acdc', job_id='all', command='python3 -m scripts.compute_embeddings_acdc')


if __name__ == '__main__':
    main()
