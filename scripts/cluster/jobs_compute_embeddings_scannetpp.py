"""
Submit the ScanNet++ SemLA descriptor computation as Slurm jobs: the 906 scenes are split evenly among --jobs jobs,
each running scripts/compute_embeddings_scannetpp.py on its scenes.

Run from the repository root on the cluster:
    python -m scripts.cluster.jobs_compute_embeddings_scannetpp [--jobs 30] [--mail_user you@example.com] [--dry_run]
"""
import argparse

from LISA.configs import Configs
from scripts.cluster.slurm import add_slurm_arguments, split_evenly, submit


def main():
    args = add_slurm_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter),
                               jobs=30, gpus='--gpus 1 -C "thin"', time='0-02:00:00').parse_args()

    for scenes in split_evenly(Configs.SCANNETPP_SCENE_NAMES, args.jobs):
        submit(args, name='compute_embeddings_scannetpp', job_id=f'{scenes[0]}_{scenes[-1]}',
               command=f'python3 -m scripts.compute_embeddings_scannetpp --envs {" ".join(scenes)}')


if __name__ == '__main__':
    main()
