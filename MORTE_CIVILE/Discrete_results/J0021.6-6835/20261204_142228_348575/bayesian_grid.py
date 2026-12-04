"""MAIN B - Bayesian inference on discrete CLOUDY models.

Input: completed Main A table, observed lines and Gaussian prior settings.
Processing: validate nodes, evaluate Gaussian prior and likelihood at each
    usable node, normalize posterior masses, compute marginal quantiles.
Output: node probabilities, MAP model, marginal summaries and line comparison.
No interpolation, MCMC or new CLOUDY calculations are performed.
"""
import numpy as np
import pandas as pd
from scipy.special import logsumexp
import config_B as cfg


def weighted_quantiles(values, weights, quantiles=(0.16, 0.5, 0.84)):
    """Return inverse discrete CDF quantiles (never interpolate coordinates)."""
    axis, inverse = np.unique(values, return_inverse=True)
    masses = np.bincount(inverse, weights=weights, minlength=len(axis))
    keep = masses > 0
    axis, masses = axis[keep], masses[keep]
    cdf = np.cumsum(masses / masses.sum())
    cdf[-1] = 1.0
    return axis[np.searchsorted(cdf, quantiles, side='left')]


def analyze_grid(table, observed, allow_non_converged=False):
    """Compute exact posterior masses conditional on the finite node set.

    Input: Astropy Table, observed DataFrame, convergence selection flag.
    Processing: use equal base mass per node and independent Gaussian priors
        in log coordinates; assume independent observational Gaussian errors.
    Output: dictionary of DataFrames and MAP/regime probability diagnostics.
    Equal base node weights are intentional: this is a discrete model, not
    quadrature of the continuous posterior on a non-uniform mesh.
    """
    if not table.meta.get('COMPLETE', False):
        raise ValueError('Main A grid is not complete')
    for key in ('NMASS', 'NMDOT', 'SWITCH', 'CFGHASH'):
        if key not in table.meta:
            raise ValueError(f'Missing FITS metadata: {key}')
    names = tuple(cfg.LINE_NAMES)
    obs_names = tuple(observed['line'])
    if not names or len(set(names)) != len(names):
        raise ValueError('Invalid configured line names')
    if not obs_names or len(set(obs_names)) != len(obs_names) or not set(obs_names) <= set(names):
        raise ValueError('Invalid observed line names')
    required = ('logM', 'logmdot', 'regime', 'converged') + tuple('L_'+n for n in names)
    for name in required:
        if name not in table.colnames:
            raise ValueError(f'Missing FITS column: {name}')
    def numeric(name):
        return np.ma.asarray(table[name], dtype=float).filled(np.nan)
    x, y = numeric('logM'), numeric('logmdot')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Invalid grid coordinates')
    if (len(np.unique(x)) != int(table.meta['NMASS']) or
        len(np.unique(y)) != int(table.meta['NMDOT']) or
        len(set(zip(x,y))) != len(table) or
        len(table) != len(np.unique(x))*len(np.unique(y))):
        raise ValueError('Incomplete or duplicated grid')
    switch = float(table.meta['SWITCH'])
    regimes = np.char.strip(np.asarray(table['regime'], dtype=str))
    if not np.isfinite(switch) or not np.array_equal(regimes, np.where(y < switch,'ADAF','SS')):
        raise ValueError('Inconsistent regime labels')
    converged = np.ma.asarray(table['converged'], dtype=bool).filled(False)
    all_lum = np.column_stack([numeric('L_'+n) for n in names])
    valid = np.isfinite(all_lum).all(axis=1) & (all_lum >= 0).all(axis=1)
    if not allow_non_converged:
        valid &= converged
    if not valid.any():
        raise ValueError('No usable CLOUDY nodes')
    obs = observed['L_obs'].to_numpy(dtype=float)
    sigma = observed['sigma_obs'].to_numpy(dtype=float)
    if not np.isfinite(obs).all() or not np.isfinite(sigma).all() or (obs <= 0).any() or (sigma <= 0).any():
        raise ValueError('Invalid observed luminosities or errors')
    mean = np.array([cfg.LOGM_PRIOR_MEAN, cfg.LOGMDOT_PRIOR_MEAN])
    sd = np.array([cfg.LOGM_PRIOR_SIGMA, cfg.LOGMDOT_PRIOR_SIGMA])
    if not np.isfinite(mean).all() or not np.isfinite(sd).all() or (sd <= 0).any():
        raise ValueError('Invalid Gaussian prior parameters')
    theta = np.column_stack([x,y])
    theory = all_lum[:, [names.index(n) for n in obs_names]]
    lp = np.full(len(table), -np.inf)
    ll = np.full(len(table), -np.inf)
    chi2 = np.full(len(table), np.nan)
    lp[valid] = (-0.5*((theta[valid]-mean)/sd)**2 - np.log(sd) - 0.5*np.log(2*np.pi)).sum(axis=1)
    with np.errstate(over='ignore'):
        chi2[valid] = np.sum(((obs-theory[valid])/sigma)**2, axis=1)
    ll[valid] = -0.5*chi2[valid] - np.sum(np.log(sigma)+0.5*np.log(2*np.pi))
    joint = lp+ll
    if not np.isfinite(joint).any():
        raise ValueError('No finite posterior values')
    prior = np.exp(lp-logsumexp(lp))
    prob = np.exp(joint-logsumexp(joint))
    best = int(np.argmax(joint))
    nodes = pd.DataFrame(dict(logM=x, logmdot=y, M_BH=10**x, mdot=10**y,
        regime=regimes, converged=converged, usable=valid, prior_mass=prior,
        chi2=chi2, log_likelihood=ll, log_posterior=joint-logsumexp(joint), posterior=prob))
    for i,n in enumerate(names):
        nodes['L_'+n] = all_lum[:,i]
    summary = []
    marginals = {}
    for name, values in [('logM',x), ('logmdot',y)]:
        lo, med, hi = weighted_quantiles(values,prob)
        summary.append(dict(parameter=name, MAP=values[best], p16=lo, median=med, p84=hi,
            error_minus=med-lo,error_plus=hi-med, mean=np.dot(values,prob),
            linear_MAP=10**values[best],linear_p16=10**lo,linear_median=10**med,linear_p84=10**hi,
            linear_error_minus=10**med-10**lo,linear_error_plus=10**hi-10**med))
        marginals[name] = nodes.groupby(name,as_index=False)['posterior'].sum()
    comparison = observed.copy().reset_index(drop=True)
    comparison['L_theory'] = theory[best]
    comparison['residual_sigma'] = (obs-theory[best])/sigma
    regime_probs = pd.DataFrame({'regime':['ADAF','SS'],
        'posterior':[prob[regimes==r].sum() for r in ('ADAF','SS')]})
    return dict(nodes=nodes,summary=pd.DataFrame(summary),marginals=marginals,
        comparison=comparison,regime_probs=regime_probs,best=best,grid_hash=str(table.meta['CFGHASH']),
        switch=switch,allow_non_converged=allow_non_converged)
