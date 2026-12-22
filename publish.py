"""Collect only this run's validated outputs and clearly report any missing bins."""
import base64
import csv
import json
from pathlib import Path
import sys

IMAGES = ['JpsiMass', 'JpsiCtau', 'JpsiMassDetail', 'JpsiCtauZoom', 'pulls']


def publish(run, partial=False):
    manifest = json.loads((run/'manifest.json').read_text())
    rows, images, fits, missing = [], [], {}, {}
    for key, job in manifest['jobs'].items():
        folder = run/'bins'/key
        state_path = folder/'state.json'
        state = json.loads(state_path.read_text()) if state_path.exists() else {'state':'pending'}
        if state['state'] != 'complete':
            missing[key] = state['state']
            continue
        row = json.loads((folder/'metrics.json').read_text())
        record = json.loads((folder/'fit.json').read_text())
        result = record['result']
        if record['input'] != job or not result['good'] or row['nll'] != result['nll']:
            raise ValueError(f'Inconsistent output for {key}')
        gallery = {}
        for name in IMAGES:
            raw = (folder/(name+'.png')).read_bytes()
            if not raw.startswith(b'\x89PNG'):
                raise ValueError(f'Invalid plot {name} in {folder}')
            gallery[name] = base64.b64encode(raw).decode()
        rows.append(row)
        images.append(gallery)
        fits[key] = record
    (run/'incomplete.json').write_text(json.dumps(missing, indent=2))
    if missing:
        print('Missing or failed bins', missing)
        if not partial:
            sys.exit('Publication stopped. Run status and check the job logs.')
    if not rows:
        raise ValueError('No bins in manifest')
    output = run/'partial' if partial else run
    output.mkdir(exist_ok=True)
    with (output/'yields.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output/'fits.json').write_text(json.dumps(fits, indent=2))
    template = (run/'code/review.template.html').read_text()
    label = ' &lt; |y| &lt; '.join(manifest['rapidity'].split('_'))
    page = template.replace('@@Y@@',label).replace('@@ROWS@@',json.dumps(rows))
    page = page.replace('@@PICS@@',json.dumps(images))
    if partial:
        omitted = ', '.join(missing) or 'none'
        warning = f'<p class="warn">Partial report. Omitted pT bins (GeV) — {omitted}</p>'
        page = page.replace('<main>', '<main>'+warning)
    (output/'review.html').write_text(page)
    print(len(rows), 'bins,', sum(row['selected'] for row in rows), 'selected candidates')
    print(output/'review.html')


if __name__ == '__main__':
    publish(Path(__file__).resolve().parent.parent, '--partial' in sys.argv)
