"""Recompute the unbinned likelihood and draw projections only after fitting."""
import math

import numpy as np

from fit import PARAMETER_NAMES, YIELDS
from plots import draw_all
from projections import JointModel


def validate(job, directory, mass, ct, entries, result, candidates):
    values, errors = result['values'], result['errors']
    passing = [fit for fit in candidates if fit['good']]
    model = JointModel(values)
    # Compute the absolute extended NLL with an independent implementation on all events.
    log_sum = []
    yield_scores = []
    for start in range(0,len(mass),65536):
        part = slice(start,start+65536)
        components = model.joint(mass[part],ct[part])
        intensity = components.sum(axis=0)
        assert np.all(intensity>0.) and np.all(np.isfinite(intensity))
        log_sum.append(np.log(intensity/len(mass)).sum())
        yield_scores.append((components/intensity).sum(axis=1))
    yields = np.array([values[name] for name in YIELDS])
    reference = yields.sum()-len(mass)-math.fsum(log_sum)
    difference = reference-result['nll']
    if abs(difference) > max(1.e-6, 1.e-12*len(mass)):
        raise ValueError(f'Independent likelihood check failed by {difference}')
    np.testing.assert_allclose(model.counts('mass',np.linspace(2.5,3.5,101)).sum(axis=1),
                               yields, rtol=1.e-10)
    np.testing.assert_allclose(model.counts('ct',np.linspace(-.03,.12,101)).sum(axis=1),
                               yields, rtol=1.e-10)
    cov = np.array(result['covariance'])
    free = [i for i,k in enumerate(PARAMETER_NAMES) if k not in result['fixed']]
    np.testing.assert_allclose(cov,cov.T,atol=1.e-9)
    np.linalg.cholesky(cov[np.ix_(free,free)])
    prompt, nonprompt, background = yields
    fraction = nonprompt/(nonprompt+prompt)
    jacobian = np.array([-nonprompt,prompt])/(prompt+nonprompt)**2
    variance = jacobian @ cov[:2,:2] @ jacobian

    summary = dict(rapidity=job['rapidity'], pt=job['key'], entries=entries,
                   selected=len(mass), best=result['attempt'], passing=len(passing),
                   attempts=len(candidates), nll=result['nll'], independent_nll_diff=difference,
                   status=result['status'], covQual=result['covQual'], edm=result['edm'],
                   limits=' '.join(result['bounds']), total_variance_ratio=cov[:3,:3].sum()/len(mass),
                   nonprompt_fraction=fraction, fraction_error=math.sqrt(variance))
    summary['delta_nll'] = max(fit['nll'] for fit in passing) - result['nll']
    for index, name in enumerate(YIELDS):
        summary[name] = values[name]
        summary[name+'_err'] = errors[name]
        summary[name+'_score_sigma'] = (sum(yield_scores)[index]-values[name])/errors[name]
        uncertainty = [fit['errors'][name] for fit in passing]
        summary[name+'_error_spread_pct'] = 100*(max(uncertainty)/min(uncertainty)-1)
    summary.update(draw_all(directory, model, mass, ct))
    flags = []
    if summary['grouped_mean_pull2'] > 1.5 or summary['max_abs_pull'] > 5:
        flags.append('shape')
    if result['bounds']:
        flags.append('limit')
    if len(passing) < 2:
        flags.append('single')
    if summary['delta_nll'] > .1:
        flags.append('starts')
    if any(fit.get('nll', math.inf) < result['nll']-.1 for fit in candidates):
        flags.append('lower_failed')
    if abs(summary['total_variance_ratio']-1) > .01:
        flags.append('covariance')
    if any(summary[name+'_error_spread_pct'] > 1 for name in YIELDS):
        flags.append('errors')
    summary['review'] = ' '.join(flags)
    return summary
