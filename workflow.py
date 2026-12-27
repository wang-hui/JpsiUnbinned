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
import hashlib

from models import ALL, NOMINAL, SCHEMA, expand, identical_s4
from publish import combine

DEFAULT_DATA = Path('/nnucms/home/huiwang/storage2/Merged_Jpsi_Skimmed_2022')
Y_EDGES = (0., .3, .6, .9, 1.2, 1.5, 1.8, 2.1)
PT_EDGES = (10., 10.5, 11., 11.5, *range(12,31), 32, 34, 36, 38, 42, 46,
            50, 60, 75, 95, 120, 200)


HERE = Path(__file__).resolve().parent
RUNS = HERE / 'runs'
NUMBER = r'[0-9]+(?:\.[0-9]+)?'
PAIR = rf'{NUMBER}_{NUMBER}'
INPUT = re.compile(rf'Merged_Jpsi_Skimmed_2022_rapidity({PAIR})_pT({PAIR})\.root')
SOURCES = ['environment.sh', 'density.cpp', 'fit.py', 'initialize.py', 'plots.py',
           'projections.py', 'worker.py', 'validate.py', 'publish.py', 'review.template.html', 'models.py', 'index.html', 'linear.py']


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
        threads = cpus or min(4, max(1, stat.st_size//4000000 + 1))
        matches[y_bin, pt_bin] = dict(key=pt_label, rapidity=y_label,
            pt_min=pt_bin[0], pt_max=pt_bin[1], path=str(path.resolve()),
            cpus=threads, size=stat.st_size, mtime_ns=stat.st_mtime_ns)
    if not matches:
        raise ValueError('No matching ROOT files. Check the input directory and bin labels.')
    for y in {item[0] for item in matches}:
        missing = requested - {pt_bin for y_bin, pt_bin in matches if y_bin == y}
        if missing:
            raise ValueError(f'No input at {y} for pT bins {sorted(missing)}')
    return [matches[key] for key in sorted(matches)]


def run_path(name):
    if not re.fullmatch('[a-zA-Z0-9_-]+', name):
        raise ValueError('Use letters, numbers, hyphens or underscores for the run name.')
    return RUNS / name


def plan(args):
    inputs = discover(args.data, args.rapidity, args.pt, args.cpus)
    if args.expect is not None and len(inputs) != args.expect:
        raise ValueError(f'Expected {args.expect} bins but found {len(inputs)}')
    if args.full_grid:
        expected = {(y,pt) for y in zip(Y_EDGES, Y_EDGES[1:])
                    for pt in zip(PT_EDGES, PT_EDGES[1:])}
        actual = {(interval(j['rapidity']), interval(j['key'])) for j in inputs}
        if actual != expected:
            raise ValueError(f'Grid mismatch. Missing {sorted(expected-actual)}, extra {sorted(actual-expected)}')
    requested = expand(args.models)
    jobs = {}
    aliases = {}
    for item in inputs:
        suffix = item['rapidity'] + '_' + item['key']
        identical = identical_s4((item['pt_min']+item['pt_max'])/2)
        for model in requested:
            key = model+'_'+suffix
            if model == identical and NOMINAL in requested:
                aliases[key] = NOMINAL+'_'+suffix
                continue
            jobs[key] = dict(item, model=model, pt=item['key'], key=key)
    print(f'{len(inputs)} bins, {len(jobs)} fits, {len(aliases)} nominal aliases')
    return dict(schema=SCHEMA, nominal=NOMINAL, models=requested, jobs=jobs, aliases=aliases)


def prepare(args):
    manifest = plan(args)
    jobs = list(manifest['jobs'].values())
    run = run_path(args.name)
    if run.exists():
        raise ValueError(f'{run} already exists. Choose a new name or use retry.')
    if any(ch.isspace() for ch in str(run)):
        raise ValueError('For HTCondor use a checkout path without spaces.')
    code = run/'code'
    code.mkdir(parents=True)
    for filename in SOURCES:
        shutil.copy2(HERE/filename, code/filename)
    manifest['hashes'] = {f: hashlib.sha256((code/f).read_bytes()).hexdigest() for f in SOURCES}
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
        sub.add_argument('--models', nargs='+', default=[NOMINAL],
                         help='nominal, all, systematics, source groups or model names')
        sub.add_argument('--full-grid',action='store_true',help='Check all 238 exact bins')
        if command != 'list':
            sub.add_argument('name', help='New run directory name under runs/')
        sub.add_argument('--cpus', type=int, choices=range(1,13),
                             default=1 if command=='local' else None)
        sub.add_argument('--expect', type=int, help='Require exactly this many inputs')
        sub.add_argument('--data', type=Path, default=DEFAULT_DATA, help='Directory of presplit TTrees')
        sub.add_argument('--rapidity', help='For example 1.5_1.8')
        sub.add_argument('--pt', nargs='+', help='For example 10_10.5 34_36')
    for command in ('status','collect','retry'):
        sub = commands.add_parser(command)
        sub.add_argument('name')
        if command == 'collect':
            sub.add_argument('--partial', action='store_true',
                             help='Make a separate, clearly labeled report of finished bins')
    merge = commands.add_parser('combine', help='Combine snapshots into a new report')
    merge.add_argument('name')
    merge.add_argument('runs', nargs='+')
    merge.add_argument('--replace', action='append', default=[], metavar='MODEL=RUN')
    merge.add_argument('--partial', action='store_true')
    return parser.parse_args()


def main():
    args = cli()
    if args.command == 'list':
        manifest = plan(args)
        jobs = list(manifest['jobs'].values())
        for job in jobs:
            print(job['rapidity'], job['key'], job['path'])
        print('Fits by model',dict(Counter(j['model'] for j in jobs)))
        print('Bins by rapidity',dict(Counter(y for y,pt in {(j['rapidity'],j['pt']) for j in jobs})))
        return
    if args.command == 'combine':
        replacements = {}
        for pair in args.replace:
            model, separator, source = pair.partition('=')
            if not separator or model not in ALL or model in replacements:
                raise ValueError('Use --replace S2=run_name once per model')
            replacements[model] = run_path(source)
        combine(run_path(args.name), [run_path(name) for name in args.runs], replacements, args.partial)
        return
    if args.command in ('submit','local'):
        run, jobs = prepare(args)
        if args.command == 'submit':
            submit(run, jobs)
        else:
            failures = []
            for job in jobs:
                proc = subprocess.run(['./job.sh',job['key'],str(job['cpus'])], cwd=run)
                if proc.returncode:
                    failures.append(job['key'])
            subprocess.run([sys.executable,'code/publish.py']+(['--partial'] if failures else []),
                           cwd=run, check=True)
            if failures:
                raise ValueError(f'Local fits failed: {failures}')
        return
    run = run_path(args.name)
    manifest = json.loads((run/'manifest.json').read_text())
    jobs = list(manifest['jobs'].values())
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
