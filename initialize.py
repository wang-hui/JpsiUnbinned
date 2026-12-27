"""An independent start from unbinned counts and fixed, explicit shape defaults."""
import numpy as np


def initial_values(mass, ct, pt_midpoint, attempt=0, model='S1c'):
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
    settings['outerRatio'] = (3.25, .08)
    settings.update(nonpromptScale=(1., .015), cbSigma=(.022, .001),
                    cbAlpha=(.7, .04), cbPower=(3.5, .15),
                    scaleSlope=(0., .01), displacedWeight=(.6, .02),
                    useStudent=(0., .1), shortPosition=(.22, .02))
    for name in ('resRatio', 'coreWeight', 'wideRatio'):
        fixed.pop(name, None)
    # S1c lets the nonprompt width vary with decay length in every bin.
    # Negative fixed sentinels mean shared weight and fixed 0.009 cm lifetime.
    settings.update(cbSigma2=(.04, .001), cbAlpha2=(1.6, .04),
                    cbPower2=(6., .15), cbFraction=(.7, .02),
                    useCheb=(0., 1.), cheb1=(-.55, .02), cheb2=(.0, .02), cheb3=(.0, .02))
    fixed.update(radScale=.095, displacedWeight=-1., useStudent=0., shortPosition=-1.)
    if model != 'S1a':
        fixed.update(cbSigma2=0., cbAlpha2=1., cbPower2=3., cbFraction=1.)
    if model != 'S2':
        fixed.update(useCheb=0., cheb1=0., cheb2=0., cheb3=0.)
    if model == 'R6':
        fixed['scaleSlope'] = 0.
    elif model == 'S1b':
        del fixed['radScale']
        fixed.update(cbSigma=0., cbAlpha=1., cbPower=3.)
    elif model == 'S2':
        fixed.update(useCheb=1., bern1=0., bern2=0., bern3=0.,
                     tilt=0., curve=0., negTilt=0.)
    elif model == 'S3a':
        del fixed['displacedWeight']
    elif model == 'S3b':
        fixed['useStudent'] = 1.
    elif model == 'S4a':
        fixed['long'] = 0.
    elif model == 'S4b':
        fixed.pop('long', None)
    elif model == 'S5':
        del fixed['shortPosition']
    elif model not in ('S1a','S1c'):
        raise ValueError(model)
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
    # Estimate the mass scale in this bin independently of other fits.
    central_mass = mass[(mass > 3.01) & (mass < 3.18)]
    sigma = np.clip(np.median(np.abs(central_mass-3.095))/.67449, .016, .067)
    values['core'] = sigma * (.80, .95, .70)[attempt]
    values['nonpromptScale'] = (1., 1.20, .93)[attempt]
    if model != 'S1b':
        values.update(coreWeight=(.66, .42, .75)[attempt],
                      rad=(.12, .22, .08)[attempt],
                      cbSigma=sigma*(.8, 1.1, .65)[attempt],
                      cbAlpha=(.43, 1.4, .75)[attempt],
                      cbPower=(4., 3., 7.)[attempt])
    values['scaleSlope'] = (0., .20, -.15)[attempt]
    values['displacedWeight'] = (.60, .35, .78)[attempt]
    values['shortPosition'] = (.22, .38, .10)[attempt]
    if model == 'S1a':
        values.update(cbSigma2=sigma*(1.3,.8,1.5)[attempt],
                      cbAlpha2=(1.7,.45,1.3)[attempt],
                      cbPower2=(7.,1.7,12.)[attempt],
                      cbFraction=(.8,.42,.6)[attempt])
    if model == 'S2':
        values['cheb1'] = (-.55,-.35,-.65)[attempt]
    values.update(fixed)
    return dict(order=list(settings), fixed=fixed, values=values, steps=steps)
