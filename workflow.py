"""Command line for discovering input files, running fits and publishing results."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import uuid

HERE = Path(__file__).resolve().parent
RUNS = HERE / 'runs'
NUMBER = r'[0-9]+(?:\.[0-9]+)?'
PAIR = rf'{NUMBER}_{NUMBER}'
INPUT = re.compile(rf'Merged_Jpsi_Skimmed_2022_rapidity({PAIR})_pT({PAIR})\.root')
SOURCES = ['environment.sh', 'density.cpp', 'fit.py', 'initialize.py', 'plots.py',
           'projections.py', 'worker.py', 'validate.py', 'publish.py', 'review.template.html']


def interval(text):
    if not re.fullmatch(PAIR, text):
        raise ValueError(f'Expected a bin like 1.5_1.8 or 12_13, got {text!r}')
    low, high = map(float, text.split('_'))
    if low >= high:
        raise ValueError(f'Non-increasing interval {text}')
    return low, high


def discover(directory, rapidity=None, pt=None, cpus=None):
    if not directory.is_dir():
        raise ValueError(f'Input directory does not exist: {directory}')
    requested = {interval(value) for value in (pt or [])}
    target = interval(rapidity) if rapidity else None
    matches = {}
    for path in directory.glob('*.root'):
        fields = INPUT.fullmatch(path.name)
        if not fields:
            continue
        y_label, pt_label = fields.groups()
        y_bin = interval(y_label)
        pt_bin = interval(pt_label)
        if target and y_bin != target:
            continue
        if requested and pt_bin not in requested:
            continue
        if (y_bin, pt_bin) in matches:
            raise ValueError(f'Duplicate input bin: {path.name}')
        if not path.is_file() or not os.access(path, os.R_OK) or not path.stat().st_size:
            raise ValueError(f'Empty or unreadable input: {path}')
        stat = path.stat()
        threads = cpus or min(12, max(1, stat.st_size//2500000 + 1))
        matches[y_bin, pt_bin] = dict(key=pt_label, rapidity=y_label,
            pt_min=pt_bin[0], pt_max=pt_bin[1], path=str(path.resolve()),
            cpus=threads, size=stat.st_size, mtime_ns=stat.st_mtime_ns)
    if not matches:
        raise ValueError('No matching ROOT files. Check the input directory and bin labels.')
    missing = requested - {pt_bin for _, pt_bin in matches}
    if missing:
        raise ValueError(f'No input for pT bins {sorted(missing)}')
    return [matches[key] for key in sorted(matches)]


def run_path(name):
    if not re.fullmatch('[a-zA-Z0-9_-]+', name):
        raise ValueError('Use letters, numbers, hyphens or underscores for the run name.')
    return RUNS / name


def prepare(args):
    jobs = discover(args.data, args.rapidity, args.pt, args.cpus)
    if args.expect is not None and len(jobs) != args.expect:
        raise ValueError(f'Expected {args.expect} bins but found {len(jobs)}')
    run = run_path(args.name)
    if run.exists():
        raise ValueError(f'{run} already exists. Choose a new name or use retry.')
    if any(ch.isspace() for ch in str(run)):
        raise ValueError('For HTCondor use a checkout path without spaces.')
    code = run/'code'
    code.mkdir(parents=True)
    for filename in SOURCES:
        shutil.copy2(HERE/filename, code/filename)
    manifest = dict(rapidity=jobs[0]['rapidity'], jobs={job['key']:job for job in jobs})
    (run/'manifest.json').write_text(json.dumps(manifest, indent=2))
    (run/'logs').mkdir()
    (run/'bins').mkdir()
    # Compile with the system compiler before switching into the CMSSW runtime.
    subprocess.run(['g++','-std=c++17','-O3','-fopenmp','-fPIC','-shared',
                    '-fno-math-errno','-march=x86-64-v2','density.cpp','-o','density.so'],
                   cwd=code, check=True)
    wrapper = run/'job.sh'
    wrapper.write_text('''#!/bin/bash
set -e
source code/environment.sh
export OMP_NUM_THREADS="$2"
exec python3 -u code/worker.py "$1"
''')
    wrapper.chmod(0o755)
    return run, jobs


def submit(run, jobs):
    batch = uuid.uuid4().hex[:8]
    description = run/f'jobs_{batch}.sub'
    lines = [f"{job['key']} {job['cpus']}" for job in jobs]
    description.write_text(f"""universe = vanilla
initialdir = {run}
executable = {run}/job.sh
arguments = $(key) $(threads)
should_transfer_files = NO
request_cpus = $(threads)
request_memory = 1400 MB
output = logs/$(key).$(ClusterID).out
error = logs/$(key).$(ClusterID).err
log = logs/$(ClusterID).log
queue key,threads from (
""" + '\n'.join(lines) + '\n)\n')
    output = subprocess.check_output(['condor_submit','-terse',description.name],
                                     cwd=run, text=True)
    print(output.strip())
    cluster = int(output.split('.')[0])
    with (run/'submissions.txt').open('a') as log:
        print(cluster, *[job['key'] for job in jobs], file=log)
    print(f'Submitted {len(jobs)} jobs. Check with condor_q {cluster}')


def state(run, key):
    status = run/'bins'/key/'state.json'
    return json.loads(status.read_text())['state'] if status.exists() else 'pending'


def retry(run, jobs):
    previous = run/'submissions.txt'
    if previous.exists():
        ids = [line.split()[0] for line in previous.read_text().splitlines()]
        active = subprocess.check_output(['condor_q', *ids, '-af', 'ClusterId'], text=True)
        if active.strip():
            raise ValueError('Jobs are still in the queue. Check condor_q including held jobs.')
    pending = [job for job in jobs if state(run,job['key']) != 'complete']
    if not pending:
        print('Every bin is complete.')
        return
    backup = run/'attempts'/uuid.uuid4().hex[:8]
    backup.mkdir(parents=True)
    for job in pending:
        folder = run/'bins'/job['key']
        if folder.exists():
            folder.rename(backup/folder.name)
    submit(run, pending)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for command in ('list','submit','local'):
        sub = commands.add_parser(command)
        if command != 'list':
            sub.add_argument('name', help='New run directory name under runs/')
            sub.add_argument('--cpus', type=int, choices=range(1,13),
                             default=1 if command=='local' else None)
            sub.add_argument('--expect', type=int, help='Require exactly this many inputs')
        sub.add_argument('--data', type=Path, required=True, help='Directory of presplit TTrees')
        sub.add_argument('--rapidity', required=command!='list', help='For example 1.5_1.8')
        sub.add_argument('--pt', nargs='+', help='For example 10_10.5 34_36')
    for command in ('status','collect','retry'):
        sub = commands.add_parser(command)
        sub.add_argument('name')
        if command == 'collect':
            sub.add_argument('--partial', action='store_true',
                             help='Make a separate, clearly labeled report of finished bins')
    return parser.parse_args()


def main():
    args = cli()
    if args.command == 'list':
        jobs = discover(args.data, args.rapidity, args.pt)
        for job in jobs:
            print(job['rapidity'], job['key'], job['path'])
        print('Bins by rapidity', dict(Counter(job['rapidity'] for job in jobs)))
        return
    if args.command in ('submit','local'):
        run, jobs = prepare(args)
        if args.command == 'submit':
            submit(run, jobs)
        else:
            for job in jobs:
                subprocess.run(['./job.sh',job['key'],str(job['cpus'])], cwd=run, check=True)
            subprocess.run([sys.executable,'code/publish.py'], cwd=run, check=True)
        return
    run = run_path(args.name)
    jobs = list(json.loads((run/'manifest.json').read_text())['jobs'].values())
    if args.command == 'status':
        counts = Counter()
        for job in jobs:
            key = job['key']
            status = state(run, key)
            counts[status] += 1
            folder = run/'bins'/key
            note = ''
            if status == 'complete':
                note = json.loads((folder/'metrics.json').read_text())['review']
            if status == 'failed':
                note = json.loads((folder/'state.json').read_text())['reason']
            print(key, status, note)
        print(dict(counts))
    elif args.command == 'retry':
        retry(run, jobs)
    else:
        options = ['--partial'] if args.partial else []
        subprocess.run([sys.executable, 'code/publish.py', *options], cwd=run, check=True)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
