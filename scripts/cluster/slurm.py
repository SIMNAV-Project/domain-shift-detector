"""
Helpers to submit jobs to Slurm (written for Berzelius).
Every job runs one of the normal scripts in scripts/ (or scripts/cluster/) with some arguments.
"""
import argparse
import os
import subprocess


def add_slurm_arguments(parser: argparse.ArgumentParser, jobs: int = 10, gpus: str = '--gpus 1 -C "thin"', time: str = '0-10:00:00'):
    """Common Slurm options. Each launcher can change the defaults of jobs, gpus and time."""
    parser.add_argument("--jobs", type=int, default=jobs, help=f"Number of Slurm jobs; the work is split evenly among them (default: {jobs})")
    parser.add_argument("--repo_dir", type=str, default=os.getcwd(), help="Repository root on the cluster (default: current directory)")
    parser.add_argument("--activate", type=str, default='mamba activate .venv-LISA', help="Command that activates the Python environment")
    parser.add_argument("--gpus", type=str, default=gpus, help=f"GPU request line for #SBATCH (default: {gpus})")
    parser.add_argument("--time", type=str, default=time, help=f"Time limit per job (default: {time})")
    parser.add_argument("--mail_user", type=str, default=None, help="Email for END/FAIL notifications (optional)")
    parser.add_argument("--dry_run", action='store_true', help="Print the sbatch scripts without submitting them")
    return parser


def split_evenly(items, jobs: int):
    """Split items into at most `jobs` contiguous chunks whose sizes differ by at most one (like np.array_split)."""
    items = list(items)
    jobs = max(1, min(jobs, len(items)))
    base, extra = divmod(len(items), jobs)
    chunks, start = [], 0
    for j in range(jobs):
        end = start + base + (1 if j < extra else 0)
        chunks.append(items[start:end])
        start = end
    return chunks


def submit(args, name: str, job_id: str, command: str):
    """
    Submit one Slurm job.

    :param name: name of the experiment, also the log folder under {repo_dir}/logs
    :param job_id: suffix that identifies this job inside the experiment
    :param command: command run from the repository root, e.g. 'python3 -m scripts.train_adapters_acdc'
    """
    log_dir = os.path.join(args.repo_dir, 'logs', name)
    os.makedirs(log_dir, exist_ok=True)

    lines = [
        '#!/bin/bash',
        f'#SBATCH -J {name}_{job_id}',
        f'#SBATCH {args.gpus}',
        f'#SBATCH -t {args.time}',
        f'#SBATCH --output {log_dir}/%J_{job_id}.out',
        f'#SBATCH --error  {log_dir}/%J_{job_id}.err',
    ]
    if args.mail_user:
        lines += ['#SBATCH --mail-type=END,FAIL', f'#SBATCH --mail-user={args.mail_user}']
    lines += [f'cd {args.repo_dir}', args.activate, command]
    script = '\n'.join(lines) + '\n'

    if args.dry_run:
        print(script)
    else:
        subprocess.run(['sbatch'], input=script, text=True, check=True)


def submit_jobs(args, name: str, module: str, extra_args: str = ''):
    """Split the benchmark sequences among args.jobs jobs, each running `module --sequence_ids ...`."""
    from scripts.common.sequences import N_SEQUENCES

    for job, job_ids in enumerate(split_evenly(range(N_SEQUENCES), args.jobs)):
        submit(args, name=name, job_id=str(job),
               command=f'python3 -m {module} --sequence_ids {" ".join(map(str, job_ids))} {extra_args}'.rstrip())
