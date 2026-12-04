"""MAIN B - Inference from a precomputed CLOUDY luminosity grid.

Input:
    - config_B.py: observational and MCMC settings.
    - Tab_completa_revisione.csv: observed emission-line luminosities.
    - Grid/grid_cloudy.fits: completed theoretical grid from Main A.
Processing:
    - load observations and construct separate SS/ADAF interpolators;
    - sample the posterior of logM and logmdot using MCMC.py;
    - summarize marginal posterior distributions and compare line luminosities;
    - save the chains, results and diagnostic plots.
Output:
    - a new run directory in MCMC_results containing FITS and PNG files.

Main B never executes CLOUDY or modifies the Main A configuration.
"""

from datetime import datetime
import time
import shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Save plots without requiring a graphical display.
import matplotlib.pyplot as plt

import config_B as cfg
from observations import load_observations
from interpolation import load_interpolator
from MCMC import run_mcmc

PARAMETER_NAMES = ('logM', 'logmdot')
PARAMETER_LABELS = (r'$\log_{10}(M_{\rm BH}/M_\odot)$', r'$\log_{10}\dot{m}$')


# ============================================================
# 1. OUTPUT DIRECTORY
# ============================================================

def create_output_directory():
    """Create a unique run directory and preserve the Main B configuration.

    Input: source name and output path from config_B.py.
    Processing: create a timestamped directory without overwriting older runs.
    Output: Path of the new directory.
    """
    name = str(cfg.SOURCE_NAME)
    if not name or Path(name).name != name or name in ('.', '..'):
        raise ValueError('Invalid source name for output directory')
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    directory = cfg.OUTPUT_DIR / name / stamp
    directory.mkdir(parents=True, exist_ok=False)
    for filename in ('config_B.py', 'observations.py', 'interpolation.py',
                     'MCMC.py', 'mainB.py'):
        shutil.copy2(Path(__file__).resolve().parent / filename, directory)
    return directory


# ============================================================
# 2. COMPARE OBSERVED AND THEORETICAL LUMINOSITIES
# ============================================================

def compare_lines(model, observed, results):
    """Compare line luminosities at the highest-posterior retained sample.

    Input: interpolator, observed DataFrame, MCMC result dictionary.
    Processing: evaluate the theoretical luminosities in observed line order;
        calculate standardized residuals using observational errors only.
    Output: DataFrame containing observed and theoretical luminosities [erg/s]
        and dimensionless standardized residuals.

    The marginal median pair may fall in the gap between regimes. Use an
    actual retained sample instead; it is not necessarily the global MAP.
    """
    comparison = observed.copy()
    names = tuple(comparison['line'])
    theta = results['best_sample']
    comparison['L_theory'] = model.predict(*theta, line_names=names)
    comparison['residual_sigma'] = (
        (comparison['L_obs'] - comparison['L_theory']) / comparison['sigma_obs']
    )
    return comparison


# ============================================================
# 3. DIAGNOSTIC PLOTS
# ============================================================

def save_trace_plot(results, directory):
    """Save the full chains, including the burn-in, for every walker."""
    chain = results['chain']  # Shape: (step, walker, parameter).
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for i, ax in enumerate(axes):
        ax.plot(np.arange(chain.shape[0]), chain[:, :, i], alpha=0.65)
        ax.axvline(cfg.BURN_IN - 0.5, linestyle='--', color='black',
                   label='Burn-in boundary')
        ax.set_ylabel(PARAMETER_LABELS[i])
        ax.legend(loc='best')
    axes[-1].set_xlabel('MCMC step (zero-based)')
    fig.suptitle(f'{cfg.SOURCE_NAME} - Trace plot')
    fig.tight_layout()
    fig.savefig(directory / 'trace_plot.png', dpi=200)
    plt.close(fig)


def save_corner_plot(results, directory):
    """Save marginal and joint posterior distributions after burn-in."""
    import corner
    fig = corner.corner(results['samples'], labels=PARAMETER_LABELS,
                        quantiles=[0.16, 0.5, 0.84], show_titles=True,
                        title_fmt='.3f')
    fig.suptitle(f'{cfg.SOURCE_NAME} - Posterior samples')
    fig.savefig(directory / 'corner_plot.png', dpi=200, bbox_inches='tight')
    plt.close(fig)


def save_line_plot(comparison, directory):
    """Plot measured and predicted luminosities in linear units of 1e42 erg/s.

    A linear axis preserves zero theoretical luminosities.
    Error bars represent observational uncertainties only.
    """
    x = np.arange(len(comparison))
    scale = 1e42
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.errorbar(x - 0.08, comparison['L_obs'] / scale,
                yerr=comparison['sigma_obs'] / scale, fmt='o',
                capsize=4, label='Observed')
    ax.scatter(x + 0.08, comparison['L_theory'] / scale,
               marker='s', label='Highest-posterior sample')
    ax.set_xticks(x, comparison['line'])
    ax.set_ylabel(r'Line luminosity [$10^{42}$ erg/s]')
    ax.set_title(cfg.SOURCE_NAME)
    ax.legend()
    fig.tight_layout()
    fig.savefig(directory / 'line_comparison.png', dpi=200)
    plt.close(fig)


# ============================================================
# 4. SAVE RESULTS IN FITS FORMAT
# ============================================================

def save_results(model, results, comparison, directory):
    """Write a multi-extension FITS file with posterior and diagnostic data.

    Input: model, MCMC results, line comparison and output directory.
    Processing: construct Astropy tables and record the grid signature,
        sampling settings and allowed regimes in the primary header.
    Output: results.fits, containing SUMMARY, SAMPLES, CHAIN, LINES, WALKERS.
    """
    from astropy.table import Table
    from astropy.io import fits
    from astropy import units as u

    p16, p50, p84 = results['percentiles']
    best = results['best_sample']
    # Transform quantiles individually to obtain asymmetric linear intervals.
    summary = Table(dict(
        parameter=PARAMETER_NAMES, p16=p16, median=p50, p84=p84,
        error_minus=p50-p16, error_plus=p84-p50, best_sample=best,
        linear_p16=10**p16, linear_median=10**p50, linear_p84=10**p84,
        linear_unit=['Msun', 'dimensionless'],
    ))
    samples = results['samples']
    posterior = Table(dict(logM=samples[:, 0], logmdot=samples[:, 1],
                           M_BH=10**samples[:, 0], mdot=10**samples[:, 1],
                           log_posterior=results['log_prob'],
                           regime=[model.get_regime(v) for v in samples[:, 1]]))
    posterior['M_BH'].unit = u.solMass
    chain = results['chain']
    n_steps, n_walkers, _ = chain.shape
    step, walker = np.indices((n_steps, n_walkers))
    full_chain = Table(dict(step=step.ravel(), walker=walker.ravel(),
                            logM=chain[:, :, 0].ravel(),
                            logmdot=chain[:, :, 1].ravel()))
    lines = Table.from_pandas(comparison.reset_index(drop=True))
    for col in ('L_obs', 'sigma_obs', 'L_theory'):
        lines[col].unit = u.erg / u.s
    walkers = Table(dict(walker=np.arange(n_walkers),
                         initial_logM=results['initial_positions'][:, 0],
                         initial_logmdot=results['initial_positions'][:, 1],
                         acceptance_fraction=results['acceptance_fraction']))

    primary = fits.PrimaryHDU()
    header = primary.header
    header['SOURCE'] = str(cfg.SOURCE_NAME)
    header['CFGHASH'] = str(model.grid_hash)
    header['GRIDFILE'] = str(cfg.GRID_FILE)
    header['OBSFILE'] = str(cfg.OBSERVATIONS_FILE)
    header['REGIMES'] = ','.join(model.regimes)
    header['NONCONV'] = bool(cfg.ALLOW_NON_CONVERGED)
    header['NWALKERS'] = n_walkers
    header['NSTEPS'] = n_steps
    header['BURNIN'] = cfg.BURN_IN
    header['THIN'] = cfg.THIN
    header['SEED'] = cfg.RANDOM_SEED
    header['NSAMPLES'] = len(samples)
    header['BESTREG'] = model.get_regime(best[1])
    header['BESTLP'] = float(np.max(results['log_prob']))
    header['CHI2'] = float(np.sum(comparison['residual_sigma']**2))
    header['MEDVALID'] = bool(model.contains(*p50))
    header['MEANACC'] = float(np.mean(results['acceptance_fraction']))
    tau = results['autocorr_time']
    if tau is not None and np.isfinite(tau).all():
        header['TAUMASS'] = float(tau[0])
        header['TAUMDOT'] = float(tau[1])
    header['HISTORY'] = 'Posterior log densities are up to an additive constant.'
    header['HISTORY'] = 'Inspect mixing and convergence before scientific interpretation.'
    tables = [('SUMMARY', summary), ('SAMPLES', posterior), ('CHAIN', full_chain),
              ('LINES', lines), ('WALKERS', walkers)]
    hdus = [primary] + [fits.BinTableHDU(t, name=n) for n, t in tables]
    path = directory / 'results.fits'
    with fits.HDUList(hdus) as hdul:
        hdul.writeto(path, overwrite=False, checksum=True)
    return path


# ============================================================
# 5. PRINT POSTERIOR SUMMARY
# ============================================================

def print_results(model, results, comparison):
    """Print marginal intervals, sample diagnostics and line comparison."""
    print('\nPOSTERIOR SUMMARY (logarithmic coordinates)')
    for i, name in enumerate(PARAMETER_NAMES):
        print(f"{name} = {results['median'][i]:.5f} "
              f"-{results['error_minus'][i]:.5f} +{results['error_plus'][i]:.5f}")
    p16, p50, p84 = 10**results['percentiles']
    for i, name in enumerate(('M_BH [Msun]', 'mdot [dimensionless]')):
        print(f'{name} = {p50[i]:.6e} -{p50[i]-p16[i]:.6e} +{p84[i]-p50[i]:.6e}')
    print('\nHighest-posterior retained sample:', results['best_sample'])
    print('Regime:', model.get_regime(results['best_sample'][1]))
    print('Chi-square at this sample:', np.sum(comparison['residual_sigma']**2))
    print(comparison[['line', 'L_obs', 'sigma_obs', 'L_theory',
                      'residual_sigma']].to_string(index=False))
    print('Retained samples:', len(results['samples']))
    print('Mean acceptance fraction:', np.mean(results['acceptance_fraction']))
    print('Autocorrelation time:', results['autocorr_time'])
    if not model.contains(*results['median']):
        print('WARNING: marginal median pair is outside the valid grid.')
    if len(model.regimes) > 1:
        print('WARNING: disconnected regimes; combined intervals require mixing checks.')
    print('Check chain convergence before using results for scientific inference.')


# ============================================================
# 6. MAIN B
# ============================================================

def main():
    """Coordinate the observational comparison and posterior inference."""
    start = time.perf_counter()
    print('=' * 65)
    print('MAIN B - MCMC ANALYSIS OF BLR EMISSION LINES')
    print('Source:', cfg.SOURCE_NAME)
    print('Theoretical grid:', cfg.GRID_FILE)
    print('Allow non-converged CLOUDY models:', cfg.ALLOW_NON_CONVERGED)
    if not cfg.GRID_FILE.is_file():
        raise FileNotFoundError(f'Completed Main A FITS not found: {cfg.GRID_FILE}')
    if not cfg.OBSERVATIONS_FILE.is_file():
        raise FileNotFoundError(f'Observational CSV not found: {cfg.OBSERVATIONS_FILE}')

    # 6.1 Select observed emission lines and their uncertainties.
    observed = load_observations()
    print('\nObserved emission lines:\n', observed.to_string(index=False))

    # 6.2 Read the completed theoretical grid, using only observed lines.
    model = load_interpolator(line_names=tuple(observed['line']))
    print('Available regimes:', ', '.join(model.regimes))
    print('Main A grid signature:', model.grid_hash)
    for name, regime in model.regimes.items():
        print(f'{name}: {regime.n_valid_cells} valid interpolation cells')
    if cfg.ALLOW_NON_CONVERGED:
        print('WARNING: non-converged models may contribute to interpolation.')

    # 6.3 Sample the posterior. No new CLOUDY run is required.
    results = run_mcmc(model, observed)
    comparison = compare_lines(model, observed, results)
    print_results(model, results, comparison)

    # 6.4 Save numerical data before plotting, so a plot failure does not
    # discard the completed MCMC results.
    directory = create_output_directory()
    path = save_results(model, results, comparison, directory)
    print('\nFITS saved:', path)
    save_trace_plot(results, directory)
    save_line_plot(comparison, directory)
    try:
        save_corner_plot(results, directory)
    except ImportError as exc:
        print(f'WARNING: corner plot not generated: {exc}')
    except ValueError as exc:
        print(f'WARNING: corner plot not generated (check chain variation): {exc}')
    print('Output directory:', directory)
    print(f'Execution time: {time.perf_counter()-start:.2f} s')
    print('MAIN B COMPLETED')


if __name__ == '__main__':
    main()
