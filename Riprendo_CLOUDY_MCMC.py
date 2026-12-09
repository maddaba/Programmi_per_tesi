"""Resume the J0021.6-6835 Bentz MCMC without resetting its HDF5 chain."""
from pathlib import Path
import os
import shutil
import time
import json
from datetime import datetime
import numpy as np
import pandas as pd
import emcee

# The original script uses Path.cwd() to locate its inputs.
os.chdir(Path(__file__).resolve().parent)
import Esercizio_CLOUDY_MCMC as original


def convergence_reason(exc):
    message = str(exc)
    if message.startswith('Root did not converge'):
        return 'ADAF ROOT NON CONVERGENTE', 'Root ADAF'
    if message.startswith('CLOUDY non convergente'):
        return 'CLOUDY NON CONVERGENTE', 'Iterazioni globali'
    if (message.startswith('CLOUDY failed') and
            'nPres2Ioniz exceeds limPres2Ioniz' in message):
        return 'CLOUDY NON CONVERGENTE', 'Limite interno di ionizzazione'
    return None


def report_failure(theta, cfg, exc, phase='MCMC'):
    failure = convergence_reason(exc)
    if failure is None:
        return False
    tag, reason = failure
    x, y = theta
    regime = 'ADAF' if y < cfg['logmdot_switch'] else 'SS'
    action = ('Proposta rifiutata. MCMC continua.' if phase == 'MCMC'
              else 'Verifica finale non disponibile.')
    message = (f'[{tag}] {phase}; {regime}; logM={x:.10f}; '
               f'logmdot={y:.10f}; M={10**x:.6e} Msun; '
               f'mdot={10**y:.6e}; Motivo: {reason}. {action}')
    original.progress(message)
    with (original.OUTPUT_DIR / 'convergence_failures.log').open('a') as f:
        f.write(message + '\n' + str(exc) + '\n\n')
    return True


def log_posterior(theta, obs, cfg):
    # Same prior and Gaussian likelihood as the original script.
    # Handle known numerical failures here, without editing the original.
    original.N_POSTERIOR += 1
    original.progress(f'Valutazione posterior #{original.N_POSTERIOR}')
    if not all(lo <= x <= hi for x, (lo, hi) in zip(
            theta, [cfg['bounds_logm'], cfg['bounds_logmdot']])):
        original.progress('Proposta fuori bounds: rifiutata')
        return -np.inf
    prior = original.log_prior(theta, cfg)
    if not np.isfinite(prior):
        return -np.inf
    try:
        model, _ = original.predict_lines_from_cloudy(
            theta, obs.line_name.tolist(), cfg)
    except RuntimeError as exc:
        if report_failure(theta, cfg, exc):
            return -np.inf
        raise
    sigma = obs.sigma_L.to_numpy()
    residual = (obs.L_line_obs.to_numpy() - model) / sigma
    chi2 = np.sum(residual**2)
    posterior = prior - .5*np.sum(residual**2 + 2*np.log(sigma) + np.log(2*np.pi))
    original.progress(f'chi2={chi2:.5g}; log_prior={prior:.5g}; log_posterior={posterior:.5g}')
    return posterior


def main():
    cfg = original.CFG.copy()
    # Verify the configuration against the interrupted run's traceback.
    expected = dict(label_target='J0021.6-6835', exclude_lines=['Hg'],
        file_linee='Tab_completa_revisione.csv', rel_err=.05, luminosity_scale=1e42,
        prior_logm_mu=8.6, prior_logm_sigma=.6, prior_logmdot_mu=-1.9,
        prior_logmdot_sigma=.4, bounds_logm=(5.,12.), bounds_logmdot=(-5.,0.),
        nwalkers=8, nsteps=30, burn_in=10, thin=1, logmdot_switch=-2.,
        bentz_K=-21.2, bentz_alpha=.518, iterate_command='iterate to convergence',
        timeout_s=1800, eta=.083, Nr=80, Nnu_ss=120, nu_min_ss=1e13,
        nu_max_ss=1e17, alfa=.3, rmin=3., rmax=1000., delta=0.,
        beta_adaf=.5, c1=.5, c3=.3, tnorm=1.68e-10, Nnu_adaf=120,
        nu_min_adaf=1e10, nu_max_adaf=1e17, root_y0=[.5,1.,.99], root_tol=1e-10)
    for key, value in expected.items():
        if key not in cfg or not np.array_equal(cfg[key], value):
            raise ValueError(f'Configurazione diversa dal run originale: {key}: '
                             f'{cfg.get(key)!r}, atteso {value!r}')
    for key, value in dict(LOG_N_H=10., LOG_COLUMN=23., COVERING_FACTOR=.1,
                           APPLY_CF_TO_INTENSITY=False).items():
        if getattr(original, key) != value:
            raise ValueError(f'Parametro BLR diverso: {key}')
    path = original.OUTPUT_DIR / 'chain.h5'
    if not path.is_file():
        raise FileNotFoundError(path)
    if not original.CLOUDY_EXE.is_file():
        raise FileNotFoundError(original.CLOUDY_EXE)
    obs = original.prepare_observations(cfg)
    if (obs.line_name.tolist() != ['Hbeta','Hdelta'] or
        not np.allclose(obs.L_line_obs, [6.569277e42,1.343418e42], rtol=2e-6, atol=0) or
        not np.allclose(obs.sigma_L, [2.015364e41,9.248666e40], rtol=2e-6, atol=0)):
        raise ValueError('Osservazioni diverse dal run originale')
    reader = emcee.backends.HDFBackend(str(path), read_only=True)
    completed = reader.iteration
    total = cfg['nsteps']
    if reader.shape != (cfg['nwalkers'],2) or not 10 <= completed <= total:
        raise ValueError(f'Catena incompatibile: shape={reader.shape}, steps={completed}')
    state = reader.get_last_sample()
    if not np.isfinite(state.coords).all() or not np.isfinite(state.log_prob).all():
        raise ValueError('Ultimo stato non valido')
    if state.random_state is None:
        raise ValueError('Stato del generatore casuale non salvato')
    # Keep a fresh, uniquely named backup before any writes.
    backup = path.with_name('chain_before_resume_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.h5')
    shutil.copy2(path, backup)
    print(f'Backup: {backup}', flush=True)
    original.START_TIME = time.monotonic()
    original.N_MODEL = original.N_CLOUDY = original.N_POSTERIOR = 0
    original.PHASE = 'RIPRESA'
    backend = emcee.backends.HDFBackend(str(path))
    sampler = emcee.EnsembleSampler(cfg['nwalkers'],2,log_posterior,
                                    args=(obs,cfg),backend=backend)
    original.progress(f'Steps salvati: {completed}; rimanenti: {total-completed}')
    print(obs.to_string(index=False), flush=True)
    for i, (theta, lp) in enumerate(zip(state.coords,state.log_prob),1):
        print(f'Walker {i}: logM={theta[0]:.5f}; logmdot={theta[1]:.5f}; logposterior={lp:.5f}',flush=True)
    if completed < total:
        original.PHASE = f'MCMC step {completed+1}/{total}'
        for step, state in enumerate(sampler.sample(state, iterations=total-completed,
                                                     progress=False), completed+1):
            original.progress(f'STEP {step}/{total} completato ({100*step/total:.1f}%); '
                              f'acceptance media={np.mean(sampler.acceptance_fraction):.3f}; '
                              f'nuove simulazioni CLOUDY={original.N_CLOUDY}')
            original.PHASE = f'MCMC step {step+1}/{total}'
    original.PHASE = 'POSTERIOR'
    samples = sampler.get_chain(discard=cfg['burn_in'],thin=cfg['thin'],flat=True)
    lp = sampler.get_log_prob(discard=cfg['burn_in'],thin=cfg['thin'],flat=True)
    valid = np.isfinite(lp) & np.isfinite(samples).all(axis=1)
    samples, lp = samples[valid], lp[valid]
    if not len(samples):
        raise ValueError('Nessun campione valido dopo il burn-in')
    summary = original.summarize_posterior(samples,cfg)
    print(summary,flush=True)
    output = original.OUTPUT_DIR
    pd.DataFrame(samples,columns=['logM','logmdot']).assign(log_posterior=lp).to_csv(output/'posterior.csv',index=False)
    (output/'summary.json').write_text(json.dumps(summary,indent=2))
    for label,theta in [('median',np.median(samples,axis=0)),('MAP_sample',samples[np.argmax(lp)])]:
        original.PHASE = f'VERIFICA {label}'
        try:
            model,meta = original.predict_lines_from_cloudy(theta,obs.line_name.tolist(),cfg,keep=True)
        except RuntimeError as exc:
            if report_failure(theta,cfg,exc,phase=f'VERIFICA {label}'):
                continue
            raise
        check = obs.assign(L_line_mod=model)
        check['residual_sigma'] = (check.L_line_obs-model)/check.sigma_L
        check['chi2_line'] = check.residual_sigma**2
        check.to_csv(output/f'comparison_{label}.csv',index=False)
        print(label,meta,'chi2=',check.chi2_line.sum(),flush=True)
        print(check.to_string(index=False),flush=True)
    original.PHASE = 'RISULTATI'
    original.print_mcmc_diagnostics(sampler,cfg)
    original.plot_emcee_trace(sampler,cfg,title=cfg['label_target'])
    original.plot_emcee_corner(samples,cfg,title=cfg['label_target'])
    original.progress('FINE PROGRAMMA')


if __name__ == '__main__':
    main()
