"""One HTCondor process fits and validates one kinematic bin."""
import argparse
import json
import hashlib
from pathlib import Path
import traceback

from fit import fit_start, read_events
from initialize import initial_values
from validate import validate


def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)


def accepted(results):
    return sorted((fit for fit in results if fit['good']), key=lambda fit: fit['nll'])


def fit_bin(job, directory):
    path = Path(job['path'])
    if path.stat().st_size != job['size'] or path.stat().st_mtime_ns != job['mtime_ns']:
        raise ValueError('Input changed since submission. Start a new run.')
    mass, ct, entries = read_events(path)
    midpoint = (job['pt_min'] + job['pt_max']) / 2
    print(job['key'], entries, 'entries,', len(mass), 'selected', flush=True)
    # Hash the selected values, in order, so a later merge can verify event identity.
    digest = hashlib.sha256()
    for data in (mass, ct):
        digest.update(data.astype('<f8', copy=False).tobytes())
    results = []
    retry = len(list(directory.parent.parent.glob('attempts/*/'+job['key'])))
    for attempt in range(3):
        # The third start is a fallback for failures, limits or differing minima.
        valid = accepted(results)
        if (attempt == 2 and len(valid) == 2 and not valid[0]['bounds']
                and valid[1]['nll'] - valid[0]['nll'] <= .1):
            break
        print('Starting unbinned fit', attempt, flush=True)
        initial = initial_values(mass, ct, midpoint, attempt, job['model'])
        if retry:
            # Reproducible alternative seeds for a failed job, same PDF and bounds.
            import numpy as np
            rng = np.random.default_rng(1000*retry + attempt)
            for name in ('core', 'res', 'cbSigma', 'cbPower', 'cbAlpha', 'rad',
                         'wideRatio', 'outerRatio', 'outer', 'tau', 'bTau'):
                if name not in initial['fixed']:
                    initial['values'][name] *= float(rng.uniform(.7, 1.3))
        # New reference array for every fit, with no shared Minuit state.
        try:
            record = fit_start(mass, ct, job['cpus'], initial, attempt)
            write_json(directory / f'start_{attempt}.json', record)
        except (ArithmeticError, ValueError, RuntimeError) as exc:
            traceback.print_exc()
            record = dict(good=False, attempt=attempt, error=str(exc))
            write_json(directory / f'start_{attempt}.json', record)
        results.append(record)
    passing = accepted(results)
    if not passing:
        raise RuntimeError('No passing start. Check each start JSON and the job logs.')
    best = passing[0]
    summary = validate(job, directory, mass, ct, entries, best, results)
    summary.update(model=job['model'], pt=job['pt'], event_digest=digest.hexdigest(),
                   pt_min=job['pt_min'], pt_max=job['pt_max'], key=job['key'],
                   scale_slope=best['values']['scaleSlope'],
                   scale_slope_err=best['errors']['scaleSlope'])
    summary['repeated'] = sum(r['nll']-best['nll'] < .001 for r in passing)
    if summary['repeated'] < 2:
        summary['review'] = (summary['review']+' unrepeated').strip()
    if job['model'] == 'S5':
        p = best['values']
        summary['short_tau_cm'] = .001+p['shortPosition']*(p['bTau']-.001)
        summary['short_to_long_ratio'] = summary['short_tau_cm']/p['bTau']
    write_json(directory/'fit.json', dict(input=job, selected=len(mass), entries=entries, result=best))
    write_json(directory/'metrics.json', summary)
    print('Selected start', best['attempt'], 'review', summary['review'], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('key')
    args = parser.parse_args()
    run = Path(__file__).resolve().parent.parent
    manifest = json.loads((run/'manifest.json').read_text())
    job = manifest['jobs'][args.key]
    directory = run/'bins'/args.key
    directory.mkdir(parents=True, exist_ok=True)
    status = directory/'state.json'
    write_json(status, dict(state='running'))
    try:
        fit_bin(job, directory)
    except Exception as exc:
        write_json(status, dict(state='failed', reason=str(exc)))
        raise
    write_json(status, dict(state='complete'))


if __name__ == '__main__':
    main()
