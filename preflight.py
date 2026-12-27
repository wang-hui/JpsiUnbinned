"""Exercise each PDF, including the conditional mass integrals, before submission."""
from models import ALL
import numpy as np
from fit import PARAMETER_NAMES, UnbinnedLikelihood, limits
from initialize import initial_values
from projections import JointModel

rng = np.random.default_rng(541)
mass = np.r_[rng.uniform(2.5, 3.5, 3500), rng.normal(3.09, .035, 4000)]
ct = np.r_[rng.uniform(-.03, .12, 3500), rng.normal(0, .003, 4000)]
likelihood = UnbinnedLikelihood(mass,ct,1)
test_models = ALL
for model in test_models:
    for i,pt in enumerate([10.25,35.,107.5]):
        seed = initial_values(mass, ct, pt, i, model)
        assert seed['order'] == PARAMETER_NAMES
        p = seed['values']
        assert set(p) == set(limits(len(mass)))
        if model.startswith('S4'):
            assert ('long' in seed['fixed']) == (model=='S4a')
        for key in [None,'cbSigma2','cbAlpha2','cbPower2','cbFraction','cheb1','cheb2','cheb3','scaleSlope','shortPosition','displacedWeight','resWeight','bTau','outerRatio','cbPower','core']:
            if key in seed['fixed']:
                continue
            if key:
                p[key] += seed['steps'][key]
            out = np.empty_like(mass)
            likelihood([p[k] for k in PARAMETER_NAMES],out)
            model_pdf = JointModel(p)
            expected = model_pdf.joint(mass,ct).sum(axis=0)
            np.testing.assert_allclose(out,expected,rtol=2e-9)
        if model != 'R6':
            assert 'scaleSlope' not in seed['fixed']
        else:
            assert p['scaleSlope'] == 0.
        me = np.linspace(2.5,3.5,21)
        te = np.array([-.03,-.01,-.001,0,.005,.04,.12])
        grid = model_pdf.rectangles(me,te)
        for axis, edges, idx in [('mass',me,2), ('ct',te,1)]:
            expected = model_pdf.counts(axis,edges)
            np.testing.assert_allclose(expected.sum(axis=1),list(p.values())[:3],rtol=1e-10)
            np.testing.assert_allclose(grid.sum(axis=idx),expected,rtol=2e-8,atol=1e-8)
    print('Validated',model,flush=True)
likelihood.close()
