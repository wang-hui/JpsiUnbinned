"""Unbinned extended J/psi likelihood on individual ReducedTree candidates."""
import ctypes as C
from pathlib import Path
import time

import numpy as np
import uproot
import ROOT
ROOT.gROOT.SetBatch(True)

HERE = Path(__file__).resolve().parent
PARAMETER_NAMES = """
prompt nonprompt background mean core wideRatio coreWeight rad radScale
bern1 bern2 bern3 offset res resRatio resWeight outer tau long
bOffset bRes bRatio bWeight bTau bLeftTau bRight bLeftConditional
tilt curve corr skew widen asym slope negTilt short
""".split()
YIELDS = PARAMETER_NAMES[:3]


def limits(count):
    # Domains of the forward signal and background parameters.
    return {
        'prompt': (0, 1.5*count), 'nonprompt': (0, 1.5*count), 'background': (0, 1.5*count),
        'mean': (3.07, 3.12), 'core': (.012, .070), 'wideRatio': (1.01, 2.5),
        'coreWeight': (.001, .999), 'rad': (.0001, .4), 'radScale': (.025, .30),
        'bern1': (-5, 4), 'bern2': (-5, 4), 'bern3': (-5, 4),
        'offset': (-.0005, .0005), 'res': (.00015, .006), 'resRatio': (1.01, 3.),
        'resWeight': (.001, .999), 'outer': (.0001, .5), 'tau': (.01, .11), 'long': (.00001, .5),
        'bOffset': (-.002, .002), 'bRes': (.0002, .009), 'bRatio': (1.01, 8.),
        'bWeight': (.001, .999), 'bTau': (.008, .18), 'bLeftTau': (.001, .05),
        'bRight': (.01, .99), 'bLeftConditional': (.0001, .99),
        'tilt': (-4., 5.), 'curve': (-4., 4.), 'corr': (-.5, .5),
        'skew': (-.25, .25), 'widen': (-.06, .45), 'asym': (-.5, .5),
        'slope': (-1., 1.), 'negTilt': (-4., 5.), 'short': (.00001, .5)
    }


def read_events(path):
    with uproot.open(path) as source:
        tree = source['ReducedTree'].arrays(['mass', 'ctau'], library='np')
    mass, ct = tree['mass'], tree['ctau']
    if mass.ndim != 1 or ct.ndim != 1:
        raise ValueError("Expected one mass and ctau value per entry")
    if not np.all(np.isfinite(mass)) or not np.all(np.isfinite(ct)):
        raise ValueError("Non-finite mass or ctau in input")
    selected = (mass >= 2.5) & (mass <= 3.5) & (ct >= -.03) & (ct <= .12)
    return mass[selected].astype('d'), ct[selected].astype('d'), len(mass)


# Quadrature is only for normalization of the smooth background on [2.5,3.5].
nodes, weights = np.polynomial.legendre.leggauss(48)
delta = nodes / 2
x = delta + .5
basis = weights / 2 * np.array([(1-x)**3, 3*x*(1-x)**2, 3*x*x*(1-x), x**3])


def background_integrals(params):
    coefficients = np.exp([0., params['bern1'], params['bern2'], params['bern3']])
    polynomial = coefficients @ basis
    tilted = polynomial * np.exp(delta * (params['tilt'] + params['curve']*delta))
    return np.array([polynomial.sum(), tilted.sum(), tilted @ np.exp(params['negTilt']*delta)])


class UnbinnedLikelihood:
    def __init__(self, mass, ct, threads):
        self.mass = np.ascontiguousarray(mass, dtype='d')
        self.ct = np.ascontiguousarray(ct, dtype='d')
        assert len(mass) == len(ct) and len(mass)
        self.lib = C.CDLL(str(HERE / 'density.so'))
        ptr = C.c_void_p
        self.lib.make_events.argtypes = [C.c_int, ptr, ptr, C.c_int]
        self.lib.make_events.restype = ptr
        self.lib.nll.argtypes = [ptr, ptr, ptr, ptr]
        self.lib.nll.restype = C.c_double
        self.lib.release.argtypes = [ptr]
        self.lib.release.restype = None
        self.handle = self.lib.make_events(len(mass), self.mass.ctypes.data, self.ct.ctypes.data, threads)

    def __call__(self, values, output=None):
        params = dict(zip(PARAMETER_NAMES, values))
        norm = background_integrals(params)
        vector = np.ascontiguousarray(values, dtype='d')
        assert vector.shape == (len(PARAMETER_NAMES),)
        if output is not None:
            assert output.shape == self.mass.shape and output.dtype == np.float64 and output.flags.c_contiguous
        value = self.lib.nll(self.handle, vector.ctypes.data, norm.ctypes.data,
                             output.ctypes.data if output is not None else None)
        if not np.isfinite(value):
            raise ArithmeticError('Nonfinite unbinned NLL')
        return value

    def close(self):
        self.lib.release(self.handle)


def minimize(likelihood, initial, attempt, strategy, refine=False):
    n = len(likelihood.mass)
    bounds = limits(n)
    fixed = initial['fixed']
    names = PARAMETER_NAMES
    assert initial['order'] == names
    seed = initial['values'].copy()
    for name in names:
        if name not in fixed:
            lower, upper = bounds[name]
            margin = 0 if refine else initial['steps'][name]
            seed[name] = float(np.clip(seed[name], lower+margin, upper-margin))
    # The first call records a fixed reference intensity for each candidate.
    # Following calls evaluate the exact log ratio, avoiding subtraction of large NLLs.
    offset = 1000.0
    start = time.time()
    calls = 0
    baseline = likelihood([seed[name] for name in names])

    def objective(values):
        nonlocal calls
        calls += 1
        loss = likelihood([values[i] for i in range(len(names))])
        if calls in (1, 20, 100) or calls % 500 == 0:
            print(f'call {calls}   deltaNLL {loss:.7f}   elapsed {time.time()-start:.2f}s', flush=True)
        return offset + loss

    minimizer = ROOT.Math.Factory.CreateMinimizer('Minuit2', 'Migrad')
    minimizer.SetMaxFunctionCalls(12000)
    minimizer.SetStrategy(strategy)
    minimizer.SetTolerance(.001)
    minimizer.SetErrorDef(.5)
    minimizer.SetPrintLevel(-1)
    function = ROOT.Math.Functor(objective, len(names))
    minimizer.SetFunction(function)
    for i, name in enumerate(names):
        if name in fixed:
            minimizer.SetFixedVariable(i, name, fixed[name])
        else:
            step = initial['steps'][name]
            minimizer.SetLimitedVariable(i, name, seed[name], step, *bounds[name])

    history = []
    for cycle in range(3):
        success = minimizer.Minimize()
        migrad = minimizer.Status()
        hesse = minimizer.Hesse()
        status = minimizer.Status()
        quality = minimizer.CovMatrixStatus()
        edm = minimizer.Edm()
        history.append(dict(cycle=cycle+1, migrad=migrad, status=status, covQual=quality,
                            hesse=bool(hesse), edm=edm, calls=calls))
        print('MIGRAD', migrad, 'HESSE', hesse, 'covQual', quality, 'EDM', edm, flush=True)
        if success and hesse and status == migrad == 0 and quality == 3 and 0 <= edm < 1.e-4:
            break
        minimizer.SetStrategy(1)
        minimizer.SetTolerance(.0005)

    values = {name: minimizer.X()[i] for i, name in enumerate(names)}
    errors = {name: minimizer.Errors()[i] for i, name in enumerate(names)}
    covariance = np.array([[minimizer.CovMatrix(i,j) for j in range(len(names))]
                           for i in range(len(names))])
    free = [i for i, name in enumerate(names) if name not in fixed]
    positive = np.all(np.linalg.eigvalsh(covariance[np.ix_(free, free)]) > 0.)
    near_limit = []
    for name in names:
        lo, hi = bounds[name]
        if name not in fixed and min(values[name]-lo, hi-values[name]) < max(.05*errors[name], 1.e-5*(hi-lo)):
            near_limit.append(name)
    delta = likelihood([values[name] for name in names])
    nll = baseline + delta
    good = bool(success and hesse and status == migrad == 0 and quality == 3 and positive
                and 0 <= edm < 1.e-4 and abs(delta+offset-minimizer.MinValue()) < 1.e-5
                and all(np.isfinite(errors[names[i]]) and errors[names[i]] > 0 for i in free))
    return dict(good=good, status=status, migrad=migrad, hesse=bool(hesse), covQual=quality,
                nll=nll, edm=edm, delta_nll=nll-baseline, calls=calls, seconds=time.time()-start,
                seed=seed, fixed=fixed, order=names, values=values, errors=errors,
                bounds=near_limit, history=history, covariance=covariance.tolist(), attempt=attempt)



def fit_start(mass, ct, threads, initial, attempt):
    """Locate a minimum, then evaluate the errors with a nearby reference."""
    likelihood = UnbinnedLikelihood(mass, ct, threads)
    try:
        first = minimize(likelihood, initial, attempt, strategy=0 if attempt < 2 else 1)
    finally:
        likelihood.close()

    # HESSE can be sensitive to the NLL offset and steps when the original
    # guess is far from the minimum. Reset both using this start's own fit.
    steps = {}
    for name, default in initial['steps'].items():
        error = first['errors'][name]
        steps[name] = .25*error if np.isfinite(error) and error > 0 else default
    improved = dict(initial, values=first['values'], steps=steps)
    likelihood = UnbinnedLikelihood(mass, ct, threads)
    try:
        final = minimize(likelihood, improved, attempt, strategy=0, refine=True)
    finally:
        likelihood.close()
    final['initial_fit'] = first
    return final
