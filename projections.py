"""Reference density and integrals for validation and display. No fitting here."""
import numpy as np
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
def quadrature(low, high, order=128):
    nodes, weights = roots_legendre(order)
    half = (high-low)/2
    return (low+high)/2 + nodes*half, weights*half


class JointModel:
    def __init__(self, values):
        self.p = values
        mass, weights = quadrature(MASS_MIN, MASS_MAX)
        self.mass_norm = self.mass_terms(mass) @ weights

    def mass_terms(self, mass):
        p = self.p
        shift = mass-p['mean']
        width = p['core']*p['wideRatio']
        narrow = normal(shift, p['core'])
        wide = normal(shift, width)
        low = exponential(-shift, width, p['radScale'])
        x = mass-MASS_MIN
        complement = 1-x
        base = (complement**3 + 3*np.exp(p['bern1'])*x*complement**2
                + 3*np.exp(p['bern2'])*x*x*complement + np.exp(p['bern3'])*x**3)
        delta = mass-3
        central = base*np.exp(p['tilt']*delta+p['curve']*delta**2)
        negative = central*np.exp(p['negTilt']*delta)
        return np.array([narrow, wide, low, base, central, negative])

    def joint(self, mass, ct, cumulative=False):
        """Three yield-weighted densities or partial ct integrals at given mass."""
        p = self.p
        terms = self.mass_terms(mass)
        narrow, wide, low, base, central, negative = terms / self.mass_norm.reshape(
            (-1,) + (1,)*(terms.ndim-1))
        peak = mix(p['coreWeight'], narrow, wide)
        signal = mix(p['rad'], low, peak)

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
            return mix(p['outer'], normal(t-center-outer_shift, 3.25*scale, cdf), inner)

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
            normal(t-p['offset'], 3.25*p['res'], cdf), resolution(t,cdf)))
        prompt = mix(p['rad'], low*low_prompt, peak*peak_prompt)
        displaced = mix(p['long'],
            window(lambda t,cdf: resolution(t,cdf,False,2*p['tau'])),
            window(lambda t,cdf: resolution(t,cdf,False,p['tau'])))
        positive = mix(p['short'],
            window(lambda t,cdf: resolution(t,cdf,True,.009)),
            window(lambda t,cdf: resolution(t,cdf,True,p['bTau'])))
        backward = window(lambda t,cdf: resolution(t,cdf,True,p['bLeftTau'],-1))
        center_pdf = window(lambda t,cdf: resolution(t,cdf,True))
        background = mix(p['bRight'], base*positive,
                         mix(p['bLeftConditional'], negative*backward, central*center_pdf))
        return np.array([p['prompt']*prompt, p['nonprompt']*signal*displaced,
                         p['background']*background])

    def project_mass(self, points):
        return self.joint(points, CT_MAX, True)

    def project_ct(self, points, cumulative=False):
        mass, weights = quadrature(MASS_MIN, MASS_MAX)
        return self.joint(mass[None,:], points[:,None], cumulative) @ weights

    def counts(self, axis, edges):
        if axis == 'ct':
            return np.diff(self.project_ct(edges, True), axis=1)
        nodes, weights = quadrature(-1., 1., 12)
        half = np.diff(edges)/2
        mass = edges[:-1,None] + half[:,None]*(1+nodes)
        return (self.project_mass(mass) @ weights)*half

    def rectangles(self, mass_edges, ct_edges):
        """Expected counts integrated in both coordinates for the residual map."""
        cells = []
        for left, right in zip(mass_edges[:-1], mass_edges[1:]):
            nodes, weights = quadrature(left, right, 24)
            integral = self.joint(nodes[None,:], ct_edges[:,None], True) @ weights
            cells.append(np.diff(integral, axis=1))
        return np.stack(cells, axis=1)
