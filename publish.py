"""Checked campaign reports. Only the Python standard library is needed."""
import base64
import csv
import json
import math
import os
from pathlib import Path
import sys

from models import ALL, GROUPS, NOMINAL, SCHEMA, identical_s4

IMAGES = ['JpsiMass', 'JpsiCtau', 'JpsiMassDetail', 'JpsiCtauZoom', 'pulls']
QUANTITIES = ('prompt','nonprompt','inclusive')


def read(path):
    return json.loads(path.read_text())


def save_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def inventory(run):
    manifest = read(run/'manifest.json')
    if manifest.get('schema') != SCHEMA or manifest.get('nominal') != NOMINAL:
        raise ValueError(f'{run} is not an S1c campaign')
    entries = {}
    for key, job in manifest['jobs'].items():
        entries[(job['rapidity'], job['pt'], job['model'])] = run, job
    for alias, target in manifest['aliases'].items():
        job = manifest['jobs'][target]
        entries[(job['rapidity'], job['pt'], alias.split('_')[0])] = run, job
    return entries


def merge_inputs(runs, replacements):
    entries = {}
    for run in runs:
        for key, source in inventory(run).items():
            if key in entries:
                raise ValueError(f'Duplicate result {key}. Specify --replace MODEL=RUN.')
            entries[key] = source
    for model, run in replacements.items():
        replacement = {k:v for k,v in inventory(run).items() if k[2]==model}
        required = {(y, pt, model) for y, pt, _ in entries}
        if not required or set(replacement) != required:
            raise ValueError(f'{model} replacement must cover the same bins as the base runs')
        entries.update(replacement)
    # A separately submitted S4 job can duplicate nominal. Always compare
    # against the same selected S1c minimum, including after replacement.
    for (y, pt, model), (run, job) in list(entries.items()):
        twin = identical_s4((job['pt_min']+job['pt_max'])/2)
        if model == NOMINAL and (y,pt,twin) in entries:
            entries[y,pt,twin] = run, job
    # Every requested model must cover every selected bin, even in a partial report.
    for y, pt in {(y,p) for y,p,_ in entries}:
        for model in {m for _,_,m in entries}:
            if (y,pt,model) not in entries:
                raise ValueError(f'Missing input definition for {y} {pt} {model}')
    return entries


def measure(run, job, model, output):
    key = job['key']
    folder = run/'bins'/key
    state = read(folder/'state.json') if (folder/'state.json').exists() else {'state':'pending'}
    y_min, y_max = map(float,job['rapidity'].split('_'))
    info = dict(rapidity=job['rapidity'], pt=job['pt'], model=model,
                y_min=y_min, y_max=y_max, pt_min=job['pt_min'], pt_max=job['pt_max'],
                source_run=run.name, source_key=key, state=state['state'],
                alias=model != job['model'], folder=os.path.relpath(folder,output))
    if state['state']!='complete':
        info['reason'] = state.get('reason','')
        return info
    record = read(folder/'fit.json')
    row = read(folder/'metrics.json')
    result = record['result']
    if (record['input']!=job or not result['good'] or row['nll']!=result['nll']
            or row['model']!=job['model'] or row['key']!=key
            or row['selected']!=record['selected'] or row['covQual']!=3 or row['status']!=0
            or abs(row['independent_nll_diff'])>1e-6):
        raise ValueError(f'Inconsistent output for {key}')
    for name in ('prompt','nonprompt','background'):
        if row[name]!=result['values'][name]:
            raise ValueError(f'Inconsistent {name} for {key}')
    for name in IMAGES[:-1]:
        for ext in ('bins','curves'):
            if not (folder/f'{name}.{ext}.csv').is_file():
                raise ValueError(f'Missing plot data in {folder}')
    row.update(info)
    row['inclusive'] = row['prompt']+row['nonprompt']
    cov = result['covariance']
    row['inclusive_err'] = math.sqrt(cov[0][0]+cov[1][1]+2*cov[0][1])
    return row


def shifts(group):
    ok = [r for r in group.values() if r['state']=='complete']
    if len({(r['event_digest'],r['selected']) for r in ok})>1:
        raise ValueError('Selected candidates differ across models in '+ok[0]['source_key'])
    baseline = group.get(NOMINAL)
    if not baseline or baseline['state']!='complete':
        return
    for r in ok:
        for q in QUANTITIES:
            if baseline[q]>0:
                r[q+'_pct'] = 100*(r[q]/baseline[q]-1)
        r['fraction_pp'] = 100*(r['nonprompt_fraction']-baseline['nonprompt_fraction'])
        r['gain'] = baseline['nll']-r['nll']


def envelope(group, quantity):
    """Raw magnitudes only. Missing alternatives never produce a zero."""
    out = {'quantity':quantity}
    metric = quantity+'_pct'
    for source, models in GROUPS.items():
        values = {m:abs(group.get(m,{}).get(metric,0.)) for m in models
                  if metric in group.get(m,{})}
        if len(values)==len(models):
            winner = max(values, key=lambda m:(values[m],not group[m]['alias']))
            out[source] = values[winner]
            out[source+'_model'] = winner
        else:
            out[source] = out[source+'_model'] = None
    for category, keys in [('signal', ('S1','S3','S4')), ('background', ('S2','S5'))]:
        out[category] = out[category+'_model'] = None
        if all(out[k] is not None for k in keys):
            winner = max(keys,key=out.get)
            out[category] = out[winner]
            out[category+'_model'] = out[winner+'_model']
    out['raw_total_pct'] = None
    if out['signal'] is not None and out['background'] is not None:
        out['raw_total_pct'] = math.hypot(out['signal'],out['background'])
    return out


def page(output, rows, template, model, y, partial):
    images = []
    for row in rows:
        gallery = {}
        for name in IMAGES:
            raw = (output/row['folder']/(name+'.png')).read_bytes()
            if not raw.startswith(b'\x89PNG'):
                raise ValueError('Invalid PNG for '+row['source_key'])
            gallery[name] = base64.b64encode(raw).decode()
        images.append(gallery)
    title = model + (' nominal' if model==NOMINAL else ' variation')
    if partial:
        title += ' · PARTIAL'
    html = template.replace('@@Y@@',' &lt; |y| &lt; '.join(y.split('_'))).replace('@@MODEL@@',title)
    html = html.replace('@@ROWS@@',json.dumps(rows,allow_nan=False))
    dest = output/f'{model}_{y}.html'
    dest.write_text(html.replace('@@PICS@@',json.dumps(images)))
    return dest.name


def report(entries, output, partial):
    if not entries:
        raise ValueError('Empty input')
    output.mkdir(parents=True, exist_ok=True)
    groups = {}
    missing = {}
    order = sorted(entries,key=lambda k:(float(k[0].split('_')[0]),float(k[1].split('_')[0]),ALL.index(k[2])))
    for y,pt,model in order:
        run,job = entries[y,pt,model]
        row = measure(run,job,model,output)
        if row['state']!='complete':
            missing[model+'_'+y+'_'+pt] = row['state']
        groups.setdefault((y,pt),{})[model] = row
    (output/'incomplete.json').write_text(json.dumps(missing,indent=2))
    if missing and not partial:
        raise ValueError(f'{len(missing)} missing or failed. Check incomplete.json or use --partial.')
    pages = {}
    rows, summaries = [], []
    for (y,pt), group in groups.items():
        shifts(group)
        for model,row in group.items():
            rows.append(row)
            if row['state']=='complete':
                pages.setdefault((y,model),[]).append(row)
        flags = ' '.join(m for m,r in group.items() if r.get('review') and not r['alias'])
        for q in QUANTITIES:
            summaries.append(dict(rapidity=y,pt=pt,review_models=flags,**envelope(group,q)))
    template = Path(__file__).with_name('review.template.html').read_text()
    for (y,model), records in pages.items():
        for r in records:
            r['page'] = f'{model}_{y}.html#'+r['pt']
        page(output,records,template,model,y,partial)
    # Stream the selected parameters and covariance instead of retaining
    # thousands of full Minuit records and PNGs in memory at once.
    with (output/'fits.json').open('w') as stream:
        stream.write('{')
        first = True
        for row in rows:
            if row['state']!='complete' or row['alias']:
                continue
            record = read(output/row['folder']/'fit.json')
            record['result'].pop('initial_fit',None)
            if not first:
                stream.write(',\n')
            stream.write(json.dumps(row['source_key'])+':')
            json.dump(record,stream,allow_nan=False,separators=(',',':'))
            first = False
        stream.write('}\n')
    save_csv(output/'yields.csv',rows)
    save_csv(output/'sensitivity.csv',summaries)
    data = dict(rows=rows,summary=summaries,partial=partial,missing=len(missing))
    html = Path(__file__).with_name('index.html').read_text()
    (output/'review.html').write_text(html.replace('@@DATA@@',json.dumps(data,allow_nan=False).replace('</','<\\/')))
    print(len(groups),'bins,',len(rows),'entries,',len(missing),'incomplete')



def publish(run, partial=False):
    output = run/'partial' if partial else run
    report(inventory(run),output,partial)
    print(output/'review.html')


def combine(output, runs, replacements, partial=False):
    if output.exists():
        raise ValueError('Choose a new report name. Source runs are immutable.')
    entries = merge_inputs(runs,replacements)
    # Validate before publishing. Keep failed attempts out of the final path.
    import tempfile
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        report(entries,Path(tmp),partial)
        Path(tmp).rename(output)
    print('Combined report',output/'review.html')


if __name__ == '__main__':
    publish(Path(__file__).resolve().parent.parent,'--partial' in sys.argv)
