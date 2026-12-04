"""MAIN B - Bayesian inference of black-hole mass and accretion rate.

Compare observed BLR line luminosities with the theoretical luminosities
interpolated from Main A's completed FITS grid. The two free parameters
are log10(M_BH / M_sun) and log10(mdot), with dimensionless mdot.

This module implements independent Gaussian priors, a Gaussian likelihood
and posterior sampling with emcee. The theoretical predictions are
obtained by bilinear interpolation, not by Gaussian process regression.
It does not execute CLOUDY, modify Main A, or write output files.
"""

import warnings
import numpy as np
import config_B as cfg


# ============================================================
# 1. PREPARE THE OBSERVATIONAL DATA
# ============================================================

def prepare_observations(observed, model):
    """Prepare aligned arrays for the likelihood.

    Input:
        - observed: DataFrame returned by observations.load_observations.
        - model: LuminosityInterpolator returned by load_interpolator.
    Processing:
        - preserve the observed line order and check names and units;
        - require finite, positive luminosities and uncertainties.
    Output:
        - line_names, observed luminosities, uncertainties [erg/s].
    """
    names = tuple(observed['line'])
    luminosities = observed['L_obs'].to_numpy(dtype=float)
    errors = observed['sigma_obs'].to_numpy(dtype=float)
    if not names or len(set(names)) != len(names):
        raise ValueError('Observed lines must be nonempty and unique')
    if any(name not in model.line_names for name in names):
        raise ValueError('Observed line missing from theoretical grid')
    if (not np.isfinite(luminosities).all() or (luminosities <= 0).any()
            or not np.isfinite(errors).all() or (errors <= 0).any()):
        raise ValueError('Invalid observed luminosities or uncertainties')
    return names, luminosities, errors


# ============================================================
# 2. PRIOR PROBABILITY
# ============================================================

def log_gaussian_prior(value, mean, standard_deviation):
    """Compute the natural logarithm of a Gaussian probability density.

    Input:
        - value: parameter in logarithmic coordinates.
        - mean: center of the Gaussian distribution.
        - standard_deviation: positive Gaussian width in dex.
    Output:
        - log-density of the untruncated Gaussian.
    """
    return (
        -0.5 * ((value - mean) / standard_deviation)**2
        - np.log(standard_deviation)
        - 0.5 * np.log(2 * np.pi)
    )


def log_prior(theta, model):
    """Evaluate independent Gaussian priors in logarithmic coordinates.

    Input:
        - theta: (logM, logmdot).
        - model: theoretical luminosity interpolator.
    Processing:
        - reject points outside valid interpolation cells;
        - compute the Gaussian log-prior within the supported domain.
    Output:
        - natural logarithm of prior density, up to a constant.
        - negative infinity for unsupported parameter values.
    """
    logM, logmdot = theta
    if not model.contains(logM, logmdot):
        return -np.inf

    # Evaluate the two Gaussian log-densities before truncation.
    log_prior_mass = log_gaussian_prior(
        logM, cfg.LOGM_PRIOR_MEAN, cfg.LOGM_PRIOR_SIGMA
    )
    log_prior_mdot = log_gaussian_prior(
        logmdot, cfg.LOGMDOT_PRIOR_MEAN, cfg.LOGMDOT_PRIOR_SIGMA
    )

    # The original Gaussian priors are independent. The joint restriction
    # to valid cells can introduce dependence between the parameters.
    # The joint truncation normalization is constant for this fixed grid
    # and is not required for posterior sampling.
    return float(log_prior_mass + log_prior_mdot)


# ============================================================
# 3. LIKELIHOOD
# ============================================================

def log_likelihood(theta, model, line_names, L_obs, sigma_obs):
    """Evaluate a Gaussian likelihood in linear luminosity space.

    Input:
        - theta: (logM, logmdot).
        - model: theoretical luminosity interpolator.
        - line_names: canonical names in the observed line order.
        - L_obs, sigma_obs: observed luminosities and errors [erg/s].
    Processing:
        - interpolate theoretical luminosities at theta;
        - assume independent Gaussian observational errors;
        - compute the sum of squared standardized residuals (chi-square).
    Output:
        - Gaussian log-likelihood including its normalization term.

    No theoretical or interpolation uncertainty is included at present.
    Zero theoretical luminosities are allowed.
    """
    logM, logmdot = theta
    if not model.contains(logM, logmdot):
        return -np.inf
    L_theory = model.predict(logM, logmdot, line_names=line_names)
    if (not np.isfinite(L_theory).all() or (L_theory < 0).any()):
        return -np.inf
    with np.errstate(over='ignore', invalid='ignore'):
        residuals = (L_obs - L_theory) / sigma_obs
        chi_square = np.sum(residuals**2)
    if not np.isfinite(chi_square):
        return -np.inf

    # Include the Gaussian normalization as in the original analytic MCMC.
    # Evaluate log(2*pi*sigma**2) without squaring large CGS uncertainties.
    log_normalization = np.sum(np.log(2 * np.pi) + 2 * np.log(sigma_obs))
    return float(-0.5 * (chi_square + log_normalization))


# ============================================================
# 4. POSTERIOR PROBABILITY
# ============================================================

def log_posterior(theta, model, line_names, L_obs, sigma_obs):
    """Combine the log-prior and log-likelihood using Bayes' theorem."""
    lp = log_prior(theta, model)
    if not np.isfinite(lp):
        return -np.inf
    ll = log_likelihood(theta, model, line_names, L_obs, sigma_obs)
    if not np.isfinite(ll):
        return -np.inf
    return lp + ll


# ============================================================
# 5. INITIALIZE WALKERS INSIDE VALID INTERPOLATION CELLS
# ============================================================

def initialize_walkers(model, line_names, L_obs, sigma_obs, rng):
    """Generate valid initial positions for the ensemble.

    Input:
        - model and observational arrays used by the posterior.
        - rng: NumPy random generator.
    Processing:
        - distribute initial walkers across available regimes;
        - try Gaussian draws around the configured initial position;
        - if necessary, draw inside valid cells (area-weighted selection);
        - reject every position with a non-finite posterior.
    Output:
        - initial positions with shape (N_WALKERS, 2).

    Initial regime allocation is not a posterior regime probability.
    """
    regimes = tuple(model.regimes)
    if not regimes:
        raise ValueError('No valid interpolation regimes')
    positions = []
    center = [cfg.LOGM_INITIAL, cfg.LOGMDOT_INITIAL]
    spread = [cfg.LOGM_INITIAL_SIGMA, cfg.LOGMDOT_INITIAL_SIGMA]

    for k in range(cfg.N_WALKERS):
        name = regimes[k % len(regimes)]
        regime = model.regimes[name]
        cells = np.argwhere(regime.valid_cells)
        areas = (np.diff(regime.mass_axis)[cells[:, 0]]
                 * np.diff(regime.mdot_axis)[cells[:, 1]])
        weights = areas / areas.sum()
        for attempt in range(5000):
            if attempt < 200:
                theta = rng.normal(center, spread)
            else:
                i, j = cells[rng.choice(len(cells), p=weights)]
                theta = np.array([
                    rng.uniform(regime.mass_axis[i], regime.mass_axis[i+1]),
                    rng.uniform(regime.mdot_axis[j], regime.mdot_axis[j+1]),
                ])
            if model.get_regime(theta[1]) != name:
                continue
            if np.isfinite(log_posterior(theta, model, line_names, L_obs, sigma_obs)):
                positions.append(theta)
                break
        else:
            raise RuntimeError(f'Could not initialize walker {k} in {name}')
    return np.asarray(positions)


# ============================================================
# 6. RUN THE MCMC SAMPLER
# ============================================================

def run_mcmc(model, observed, progress=True):
    """Sample the posterior using emcee.EnsembleSampler.

    Input:
        - model: theoretical interpolator.
        - observed: observational DataFrame.
        - progress: display the sampler progress bar if True.
    Processing:
        - validate settings and prepare the observational arrays;
        - initialize walkers within the valid prior domain;
        - sample the posterior and discard the configured burn-in;
        - retain every THIN-th step and compute marginal percentiles.
    Output:
        - dictionary containing sampler, initial_positions, chain,
          samples, log_prob, percentiles, median, error_minus,
          error_plus, acceptance_fraction, autocorr_time, line_names
          and best_sample.
        - chain shape: (N_STEPS, N_WALKERS, 2), before burn-in.
        - samples shape: (n_retained_samples, 2), after burn-in.
    """
    import emcee

    if cfg.N_DIMENSIONS != 2 or cfg.N_WALKERS < 2 * cfg.N_DIMENSIONS:
        raise ValueError('Use two dimensions and at least four walkers')
    if not 0 <= cfg.BURN_IN < cfg.N_STEPS or cfg.THIN < 1:
        raise ValueError('Invalid burn-in, thinning or chain length')
    scales = [cfg.LOGM_PRIOR_SIGMA, cfg.LOGMDOT_PRIOR_SIGMA,
              cfg.LOGM_INITIAL_SIGMA, cfg.LOGMDOT_INITIAL_SIGMA]
    if not np.isfinite(scales).all() or min(scales) <= 0:
        raise ValueError('Prior and initialization widths must be positive')
    centers = [cfg.LOGM_PRIOR_MEAN, cfg.LOGMDOT_PRIOR_MEAN,
               cfg.LOGM_INITIAL, cfg.LOGMDOT_INITIAL]
    if not np.isfinite(centers).all():
        raise ValueError('Prior and initialization centers must be finite')
    if tuple(cfg.PERCENTILES) != (16, 50, 84):
        raise ValueError('Expected percentiles (16, 50, 84)')
    names, L_obs, sigma_obs = prepare_observations(observed, model)
    rng = np.random.default_rng(cfg.RANDOM_SEED)
    initial = initialize_walkers(model, names, L_obs, sigma_obs, rng)

    # The default stretch move can mix poorly across disconnected domains.
    if len(model.regimes) > 1:
        warnings.warn('Disconnected SS/ADAF domains: verify mode mixing before '
                      'interpreting combined percentiles or regime fractions.')
    sampler = emcee.EnsembleSampler(
        cfg.N_WALKERS, cfg.N_DIMENSIONS, log_posterior,
        args=(model, names, L_obs, sigma_obs),
    )
    # emcee uses its own legacy NumPy RNG; seed it independently.
    sampler.random_state = np.random.RandomState(cfg.RANDOM_SEED).get_state()
    sampler.run_mcmc(initial, cfg.N_STEPS, progress=progress)

    chain = sampler.get_chain()
    samples = sampler.get_chain(discard=cfg.BURN_IN, thin=cfg.THIN, flat=True)
    log_prob = sampler.get_log_prob(discard=cfg.BURN_IN, thin=cfg.THIN, flat=True)
    if not len(samples) or not np.isfinite(samples).all() or not np.isfinite(log_prob).all():
        raise RuntimeError('No valid retained posterior samples')
    percentiles = np.percentile(samples, cfg.PERCENTILES, axis=0)
    p16, p50, p84 = percentiles

    # Short chains cannot normally provide a reliable autocorrelation time.
    try:
        autocorr_time = sampler.get_autocorr_time()
    except emcee.autocorr.AutocorrError:
        autocorr_time = None
        warnings.warn('Chain too short for a reliable autocorrelation estimate')
    if not model.contains(*p50):
        warnings.warn('Marginal median pair lies outside valid cells; do not '
                      'use it as a physical model prediction.')

    return dict(sampler=sampler, initial_positions=initial, chain=chain,
                samples=samples, log_prob=log_prob, percentiles=percentiles,
                median=p50, error_minus=p50-p16, error_plus=p84-p50,
                acceptance_fraction=sampler.acceptance_fraction,
                autocorr_time=autocorr_time, line_names=names,
                best_sample=samples[np.argmax(log_prob)].copy())


# ============================================================
# 7. STANDALONE TEST USING THE REAL INPUT FILES
# ============================================================

if __name__ == '__main__':
    from observations import load_observations
    from interpolation import load_interpolator

    observed = load_observations()
    model = load_interpolator(line_names=tuple(observed['line']))
    result = run_mcmc(model, observed)
    print('\nPreliminary posterior summaries (logarithmic units):')
    for i, name in enumerate(('logM', 'logmdot')):
        print(f"{name}: {result['median'][i]:.4f} "
              f"-{result['error_minus'][i]:.4f} "
              f"+{result['error_plus'][i]:.4f}")
    print('Mean acceptance fraction:', np.mean(result['acceptance_fraction']))
    print('Retained samples:', len(result['samples']))
    print('Autocorrelation time:', result['autocorr_time'])
    print('Preliminary test only: inspect convergence before scientific use.')
