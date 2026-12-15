"""
Submit SemLA (per-frame adaptation) on the 8-domain ablation benchmark (Fig. 4 upper bound) as Slurm jobs (the 50 sequences split among --jobs jobs).

Run from the repository root on the cluster:
    python -m scripts.cluster.jobs_test_tf_ctta_ablation_semla [--jobs 10] [--mail_user you@example.com] [--dry_run]
"""
import argparse

from scripts.cluster.slurm import add_slurm_arguments, submit_jobs


def main():
    parser = add_slurm_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter), time='0-04:00:00')
    args = parser.parse_args()
    submit_jobs(args, name='test_tf_ctta_ablation_semla', module='scripts.cluster.test_tf_ctta_ablation_semla',
                extra_args='--allow_same_dataset')


if __name__ == '__main__':
    main()
