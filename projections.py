"""Reference density and integrals for validation and display. No fitting here."""
import numpy as np
from scipy.stats import crystalball, t as student_t
from scipy.special import ndtr, log_ndtr, roots_legendre
from functools import lru_cache

MASS_MIN, MASS_MAX = 2.5, 3.5
CT_MIN, CT_MAX = -.03, .12


def mix(weight, first, second):
    return weight*first + (1-weight)*second


def normal(x, sigma, cumulative=False):
    z = x/sigma
    if cumulative:
        return ndtr(z)
    return np.exp(-.5*z*z)/(np.sqrt(2*np.pi)*sigma)


def exponential(x, sigma, lifetime, cumulative=False):
    ratio = sigma/lifetime
    term = np.exp(.5*ratio**2 - x/lifetime + log_ndtr(x/sigma - ratio))
    return ndtr(x/sigma)-term if cumulative else term/lifetime


@lru_cache(maxsize=None)
def quadrature(low, high, order=256):
    nodes, weights = roots_legendre(order)
    half = (high-low)/2
    return (low+high)/2 + nodes*half, weights*half


class JointModel:
    def __init__(self, values):
        self.p = values
        mass, weights = self.mass_nodes(MASS_MIN, MASS_MAX)
        self.mass_norm = self.mass_terms(mass) @ weights

    def mass_nodes(self, left, right):
        # Integrate on smooth subintervals between both CB transitions.
        p = self.p
        splits = list(np.linspace(left, right, 1+int(np.ceil((right-left)/.05))))
        for scale in (1., p['nonpromptScale']):
            join2 = p['mean'] - p['cbAlpha2']*p['cbSigma2']*scale
            if left < join2 < right:
                splits.append(join2)
            join = p['mean'] - p['cbAlpha']*p['cbSigma']*scale
            if left < join < right:
                splits.append(join)
        splits = sorted(set(splits))
        nodes, weights = zip(*(quadrature(a,b,48) for a,b in zip(splits,splits[1:])))
        return np.concatenate(nodes), np.concatenate(weights)

    def mass_terms(self, mass):
        p = self.p
        shift = mass-p['mean']
        def signal_shapes(scale):
            width = p['core']*scale
            second = width*p['wideRatio']
            if p['cbSigma'] > 0:
                tail = crystalball.pdf(shift, p['cbAlpha'], p['cbPower'],
                                       scale=scale*p['cbSigma'])
            else:
                tail = exponential(-shift, second, p['radScale'])
            return normal(shift,width), normal(shift,second), tail

        prompt = signal_shapes(1.)
        displaced = signal_shapes(p['nonpromptScale'])
        x = mass-MASS_MIN
        complement = 1-x
        base = (complement**3 + 3*np.exp(p['bern1'])*x*complement**2
                + 3*np.exp(p['bern2'])*x*x*complement + np.exp(p['bern3'])*x**3)
        if p['useCheb']:
            base = np.polynomial.chebyshev.chebval(2*x-1, [1.,p['cheb1'],p['cheb2'],p['cheb3']])
        delta = mass-3
        central = base*np.exp(p['tilt']*delta+p['curve']*delta**2)
        negative = central*np.exp(p['negTilt']*delta)
        return np.array([*prompt, *displaced, base, central, negative])

    def cb_term(self, mass, scale, suffix, cumulative):
        p = self.p
        shape = crystalball(p['cbAlpha'+suffix], p['cbPower'+suffix],
                            loc=p['mean'], scale=p['cbSigma'+suffix]*scale)
        left = shape.cdf(MASS_MIN)
        value = shape.cdf(mass)-left if cumulative else shape.pdf(mass)
        return value/(shape.cdf(MASS_MAX)-left)

    def conditional_mass(self, mass, ct, cumulative=False):
        """Nonprompt mass density or CDF conditioned on this decay length."""
        p = self.p
        scale = p['nonpromptScale'] * np.exp(p['scaleSlope'] * np.tanh(ct/.04))
        width = scale*p['core']
        wide = width*p['wideRatio']

        def normalized(sigma):
            left = normal(MASS_MIN-p['mean'], sigma, True)
            right = normal(MASS_MAX-p['mean'], sigma, True)
            value = normal(mass-p['mean'], sigma, cumulative)
            return (value-left if cumulative else value)/(right-left)

        peak = mix(p['coreWeight'], normalized(width), normalized(wide))
        if p['cbSigma'] == 0:
            # CDF of a reflected exponential smeared by the broad Gaussian.
            def reflected(x, cdf):
                return exponential(p['mean']-x, wide, p['radScale'], cdf)
            left = reflected(MASS_MIN, True)
            value = reflected(mass, cumulative)
            tail = (left-value if cumulative else value)/(left-reflected(MASS_MAX, True))
        else:
            tail = self.cb_term(mass, scale, '', cumulative)
            if p['cbSigma2'] > 0:
                tail = mix(p['cbFraction'], tail, self.cb_term(mass, scale, '2', cumulative))
        return mix(p['rad'], tail, peak)

    def lifetime(self, ct, cumulative=False):
        p = self.p
        fraction = p['displacedWeight']
        if fraction < 0:
            fraction = p['resWeight']
        def term(tau):
            def function(t, cdf):
                x = t - p['offset']
                return mix(fraction, exponential(x, p['res'], tau, cdf),
                           exponential(x, p['res']*p['resRatio'], tau, cdf))
            left = function(CT_MIN, True)
            value = function(ct, cumulative)
            return (value-left if cumulative else value)/(function(CT_MAX, True)-left)
        return mix(p['long'], term(2*p['tau']), term(p['tau']))

    def conditional_integral(self, masses, lo, hi, bins=False):
        """Integrate the decay distribution against normalized mass PDFs."""
        p = self.p
        offsets = p['offset'] + p['res'] * np.array([-24,-8,-3,-1,0,1,3,8,24])
        splits = [lo, *offsets[(offsets > lo) & (offsets < hi)], hi]
        nodes, weights = zip(*(quadrature(a,b,48) for a,b in zip(splits, splits[1:])))
        t = np.concatenate(nodes)
        values = self.conditional_mass(masses[None,:], t[:,None], cumulative=bins)
        if bins:
            values = np.diff(values, axis=1)
        return p['nonprompt'] * ((np.concatenate(weights)*self.lifetime(t)) @ values)

    def joint(self, mass, ct, cumulative=False):
        if cumulative and self.p['scaleSlope']:
            raise ValueError('Use rectangles for conditional probabilities')
        return self._components(mass, ct, cumulative, conditional=True)

    def _components(self, mass, ct, cumulative=False, conditional=False):
        p = self.p
        terms = self.mass_terms(mass)
        narrow, wide, low, np1, np2, np_tail, base, central, negative = terms / self.mass_norm.reshape(
            (-1,) + (1,)*(terms.ndim-1))
        if p['cbSigma2'] > 0:
            low = mix(p['cbFraction'], low, self.cb_term(mass, 1., '2', False))
            np_tail = mix(p['cbFraction'], np_tail,
                          self.cb_term(mass, p['nonpromptScale'], '2', False))
        peak = mix(p['coreWeight'], narrow, wide)
        signal = mix(p['rad'], np_tail, mix(p['coreWeight'], np1, np2))

        if conditional and p['scaleSlope']:
            signal = self.conditional_mass(mass, ct)

        def outer(x, width, cdf):
            if not p['useStudent']:
                return normal(x, width, cdf)
            return (student_t.cdf if cdf else student_t.pdf)(x, 5, scale=width)

        def window(function):
            left = function(CT_MIN, True)
            right = function(CT_MAX, True)
            value = function(ct, cumulative)
            return (value-left if cumulative else value)/(right-left)

        coordinate = 3*np.tanh((mass-p['mean'])/.12)
        def prompt_shape(t, cdf, z):
            center = p['offset'] + p['res']*(p['corr']*z + p['skew']*z**2)
            scale = p['res']*np.exp(p['widen']*z**2)
            middle_shift = (p['asym']+p['slope']*z)*scale
            outer_shift = (3*p['asym']+2*p['slope']*z)*scale
            middle = normal(t-center-middle_shift, scale*p['resRatio'], cdf)
            inner = mix(p['resWeight'], normal(t-center, scale, cdf), middle)
            return mix(p['outer'], outer(t-center-outer_shift, p['outerRatio']*scale, cdf), inner)

        def resolution(t, cdf, bkg=False, lifetime=None, direction=1):
            if bkg:
                offset, width = p['bOffset'], p['bRes']
                ratio, fraction = p['bRatio'], p['bWeight']
            else:
                offset, width = p['offset'], p['res']
                ratio, fraction = p['resRatio'], p['resWeight']
            def component(sigma):
                if lifetime is None:
                    return normal(t-offset, sigma, cdf)
                value = exponential(direction*(t-offset), sigma, lifetime, cdf)
                return direction*value if cdf else value
            return mix(fraction, component(width), component(width*ratio))

        peak_prompt = window(lambda t,cdf: prompt_shape(t,cdf,coordinate))
        low_prompt = window(lambda t,cdf: mix(p['outer'],
            outer(t-p['offset'], p['outerRatio']*p['res'], cdf), resolution(t,cdf)))
        prompt = mix(p['rad'], low*low_prompt, peak*peak_prompt)
        displaced = self.lifetime(ct, cumulative)
        short_tau = .009
        if p['shortPosition'] >= 0:
            short_tau = .001 + p['shortPosition'] * (p['bTau'] - .001)
        positive = mix(p['short'],
            window(lambda t,cdf: resolution(t,cdf,True,short_tau)),
            window(lambda t,cdf: resolution(t,cdf,True,p['bTau'])))
        backward = window(lambda t,cdf: resolution(t,cdf,True,p['bLeftTau'],-1))
        center_pdf = window(lambda t,cdf: resolution(t,cdf,True))
        background = mix(p['bRight'], base*positive,
                         mix(p['bLeftConditional'], negative*backward, central*center_pdf))
        return np.array([p['prompt']*prompt, p['nonprompt']*signal*displaced,
                         p['background']*background])

    def project_mass(self, points):
        result = self._components(points, CT_MAX, True)
        if self.p['scaleSlope']:
            result[1] = self.conditional_integral(points, CT_MIN, CT_MAX)
        return result

    def project_ct(self, points, cumulative=False):
        mass, weights = self.mass_nodes(MASS_MIN, MASS_MAX)
        # The conditional mass PDF integrates to one in mass at each ct, so its marginal is unchanged.
        return self._components(mass[None,:], points[:,None], cumulative) @ weights

    def counts(self, axis, edges):
        if axis == 'ct':
            return np.diff(self.project_ct(edges, True), axis=1)
        cells = []
        for left, right in zip(edges,edges[1:]):
            nodes, weights = self.mass_nodes(left,right)
            cells.append(self._components(nodes, CT_MAX, True) @ weights)
        result = np.stack(cells, axis=1)
        if self.p['scaleSlope']:
            result[1] = self.conditional_integral(edges, CT_MIN, CT_MAX, bins=True)
        return result

    def rectangles(self, mass_edges, ct_edges):
        """Expected counts integrated in both coordinates for the residual map."""
        cells = []
        for left, right in zip(mass_edges[:-1], mass_edges[1:]):
            nodes, weights = self.mass_nodes(left, right)
            integral = self._components(nodes[None,:], ct_edges[:,None], True) @ weights
            cells.append(np.diff(integral, axis=1))
        result = np.stack(cells, axis=1)
        if self.p['scaleSlope']:
            for i, (lo, hi) in enumerate(zip(ct_edges, ct_edges[1:])):
                result[1,:,i] = self.conditional_integral(mass_edges, lo, hi, bins=True)
        return result
