"""An independent start from unbinned counts and fixed, explicit shape defaults."""
import numpy as np


def initial_values(mass, ct, pt_midpoint, attempt=0):
    count = len(mass)
    side = (mass < 2.9) | (mass > 3.3)
    peak = (mass > 3.04) & (mass < 3.15)
    if not count or not np.any(peak):
        raise ValueError("No candidates in the J/psi peak window")
    background = np.clip(side.sum() / .60, .03*count, .8*count)
    signal = count - background
    fraction = np.clip(2*np.mean(ct[peak] < 0), .05, .95)
    width = .00046 + .019/pt_midpoint

    # Initial value and Minuit scale. These guesses do not constrain the likelihood.
    settings = {
        'prompt': (signal*fraction, .005*count),
        'nonprompt': (signal*(1-fraction), .005*count),
        'background': (background, .005*count),
        'mean': (3.092, .0002), 'core': (.03, .001), 'wideRatio': (1.45, .05),
        'coreWeight': (.45, .03), 'rad': (.055, .005), 'radScale': (.1, .005),
        'bern1': (-.22, .05), 'bern2': (-1.15, .05), 'bern3': (-1.65, .05),
        'offset': (.00004, .00001), 'res': (.76*width, .00004),
        'resRatio': (1.70, .05), 'resWeight': (.6, .02), 'outer': (.065, .01),
        'tau': (.034, .0003), 'long': (.12, .01),
        'bOffset': (.0001, .00003), 'bRes': (width, .00006), 'bRatio': (2.3, .1),
        'bWeight': (.6, .04), 'bTau': (.038, .001), 'bLeftTau': (.008, .0005),
        'bRight': (.8, .03), 'bLeftConditional': (.14, .02), 'tilt': (1.35, .05),
        'curve': (.5, .05), 'corr': (.16, .01), 'skew': (.015, .005),
        'widen': (.04, .005), 'asym': (.01, .01), 'slope': (.12, .01),
        'negTilt': (.6, .1), 'short': (.05, .01)
    }
    fixed = dict(coreWeight=.45, resRatio=1.70)
    if pt_midpoint > 20:
        fixed.update(negTilt=.6, short=.05)
    if pt_midpoint > 32:
        fixed.update(curve=0., skew=.015, asym=.01, slope=.12, radScale=.095)
    if pt_midpoint > 35:
        fixed.update(long=0.)
    if pt_midpoint > 60:
        fixed.update(bRatio=2.2, bWeight=.55, outer=.06, widen=.04, wideRatio=1.45)
    # Each start uses the same counts, with a different shape hypothesis.
    # All starts keep the same PDF, parameter limits and fixed parameters.
    values = {name: pair[0] for name, pair in settings.items()}
    steps = {name: pair[1] for name, pair in settings.items()}
    if attempt == 1:
        values.update(mean=3.094, core=.036, wideRatio=1.65, rad=.075,
                      resWeight=.48, res=.85*width, tau=.037, long=.07,
                      bWeight=.72, bRatio=2.8, bRight=.73, corr=.11)
    elif attempt == 2:
        values.update(mean=3.090, core=.032, wideRatio=1.30, rad=.04,
                      resWeight=.72, res=.68*width, tau=.031, long=.19,
                      bWeight=.45, bRatio=2.0, bRight=.85, corr=.20)
    elif attempt != 0:
        raise ValueError("Unknown start")
    values.update(fixed)
    return dict(order=list(settings), fixed=fixed, values=values, steps=steps)
