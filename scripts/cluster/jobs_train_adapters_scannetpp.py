"""
Submit the ScanNet++ adapter training as Slurm jobs: the 906 scenes are split evenly among --jobs jobs,
each running scripts/train_adapters_scannetpp.py on its scenes.

Run from the repository root on the cluster:
    python -m scripts.cluster.jobs_train_adapters_scannetpp [--jobs 30] [--epochs 100] [--batch_size 2] [--mail_user you@example.com] [--dry_run]
"""
import argparse

from LISA.configs import Configs
from scripts.cluster.slurm import add_slurm_arguments, split_evenly, submit


def main():
    parser = add_slurm_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter),
                                 jobs=30, gpus='--gpus 1 -C "thin"', time='3-00:00:00')
    parser.add_argument('--epochs', type=int, default=100, help='Maximum number of epochs')
    parser.add_argument('--batch_size', type=int, default=2, help='Number of samples per batch')
    args = parser.parse_args()

    for scenes in split_evenly(Configs.SCANNETPP_SCENE_NAMES, args.jobs):
        submit(args, name='train_adapters_scannetpp', job_id=f'{scenes[0]}_{scenes[-1]}',
               command=f'python3 -m scripts.train_adapters_scannetpp --envs {" ".join(scenes)} --epochs {args.epochs} --batch_size {args.batch_size}')


if __name__ == '__main__':
    main()
