import numpy as np
import pandas as pd
import json
import emcee
from config import CFG, CLOUDY_EXE, OUTPUT_DIR
from CLOUDY import predict_lines_from_cloudy
from observations import prepare_observations
from mcmc_utils import log_prior, summarize_posterior, print_mcmc_diagnostics, plot_emcee_trace, plot_emcee_corner
from grid_cloudy import GridModel

def log_posterior(theta, obs, cfg, grid=None):#calcola il logaritmo della probabilità a posteriori per un dato set di parametri theta, osservazioni obs, configurazione cfg e griglia opzionale grid.
    if not all(lo <= x <= hi for x,(lo,hi) in zip(theta,[cfg['bounds_logm'],cfg['bounds_logmdot']])):
        return -np.inf
    prior = log_prior(theta, cfg)
    if not np.isfinite(prior):
        return -np.inf
    # Non nascondere errori di CLOUDY o parsing: interrompere 
    try:
        model, _ = (predict_lines_from_cloudy(theta, obs.line_name.tolist(), cfg) if grid is None else grid.predict(theta, obs.line_name.tolist()))
    except RuntimeError as exc:
        if str(exc).startswith('Root did not converge'):
            with (OUTPUT_DIR/'root_failures.log').open('a') as f:
                f.write(f'{theta}: {exc}\n')
            return -np.inf
        raise
    sigma = obs.sigma_L.to_numpy()
    residual = (obs.L_line_obs.to_numpy()-model)/sigma
    return prior - .5*np.sum(residual**2 + 2*np.log(sigma)+np.log(2*np.pi))


def main(cfg=CFG):   #main function that performs the MCMC fitting procedure using the provided configuration cfg.
    if not CLOUDY_EXE.is_file():
        raise FileNotFoundError(CLOUDY_EXE)
    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
    if cfg['radius_mode'] not in ('original','sed'):
        raise ValueError('radius_mode non valido')
    obs = prepare_observations(cfg)
    print(obs.to_string(index=False))
    center = [cfg['guess_logm'],cfg['guess_logmdot']]
    grid = GridModel(cfg) if cfg.get("use_grid", False) else None
    if grid is None: print('Test iniziale CLOUDY:', predict_lines_from_cloudy(center, obs.line_name.tolist(), cfg, keep=True))
    rng = np.random.default_rng(cfg['random_seed'])
    np.random.seed(cfg['random_seed'])
    positions = []
    for _ in range(1000):
        theta = rng.normal(center,[cfg['spread_logm'],cfg['spread_logmdot']])
        if np.isfinite(log_posterior(theta,obs,cfg,grid)):
            positions.append(theta)
        if len(positions)==cfg['nwalkers']:
            break
    if len(positions)!=cfg['nwalkers']:
        raise RuntimeError('Impossibile inizializzare walkers validi')
    if (OUTPUT_DIR/'chain.h5').exists():
        raise FileExistsError('chain.h5 gia presente: spostarlo prima di un nuovo fit')
    backend = emcee.backends.HDFBackend(str(OUTPUT_DIR/'chain.h5'))
    backend.reset(cfg['nwalkers'],2)
    sampler = emcee.EnsembleSampler(cfg['nwalkers'],2,log_posterior,args=(obs,cfg,grid),backend=backend)
    sampler.run_mcmc(np.array(positions),cfg['nsteps'],progress=True)
    samples = sampler.get_chain(discard=cfg['burn_in'],thin=cfg['thin'],flat=True)
    lp = sampler.get_log_prob(discard=cfg['burn_in'],thin=cfg['thin'],flat=True)
    valid = np.isfinite(lp) & np.isfinite(samples).all(axis=1)
    samples, lp = samples[valid], lp[valid]
    if not len(samples): raise RuntimeError("Posterior vuoto")
    summary = summarize_posterior(samples,cfg)
    print(summary)
    pd.DataFrame(samples,columns=['logM','logmdot']).assign(log_posterior=lp).to_csv(OUTPUT_DIR/'posterior.csv',index=False)
    (OUTPUT_DIR/'summary.json').write_text(json.dumps(summary,indent=2))
    for label,theta in [('median',np.median(samples,axis=0)),('MAP_sample',samples[np.argmax(lp)])]:
        model,meta = predict_lines_from_cloudy(theta,obs.line_name.tolist(),cfg,keep=True)
        check = obs.assign(L_line_mod=model)
        check['residual_sigma'] = (check.L_line_obs-model)/check.sigma_L
        check['chi2_line'] = check.residual_sigma**2
        check.to_csv(OUTPUT_DIR/f'comparison_{label}.csv',index=False)
        print(label,meta,'chi2=',check.chi2_line.sum())
        print(check.to_string(index=False))
    print_mcmc_diagnostics(sampler,cfg)
    plot_emcee_trace(sampler,cfg,title=cfg['label_target'])
    plot_emcee_corner(samples,cfg,title=cfg['label_target'])
    return dict(sampler=sampler,flat_samples=samples,summary=summary,df_observed=obs)



if __name__ == "__main__":
    fit_results = main()
