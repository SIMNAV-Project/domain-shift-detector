"""
Submit the MUSES adapter training as a single Slurm job running scripts/train_adapters_muses.py
(all 8 conditions, one after the other).

Run from the repository root on the cluster:
    python -m scripts.cluster.jobs_train_adapters_muses [--epochs 100] [--batch_size 2] [--mail_user you@example.com] [--dry_run]
"""
import argparse

from scripts.cluster.slurm import add_slurm_arguments, submit


def main():
    parser = add_slurm_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter),
                                 jobs=1, gpus='--gpus 1 -C "thin"', time='1-00:00:00')
    parser.add_argument('--epochs', type=int, default=100, help='Maximum number of epochs')
    parser.add_argument('--batch_size', type=int, default=2, help='Number of samples per batch')
    args = parser.parse_args()

    submit(args, name='train_adapters_muses', job_id='all',
           command=f'python3 -m scripts.train_adapters_muses --epochs {args.epochs} --batch_size {args.batch_size}')


if __name__ == '__main__':
    main()
