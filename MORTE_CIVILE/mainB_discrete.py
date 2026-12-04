"""MAIN B DISCRETE - exact posterior on the precomputed CLOUDY nodes.

Input: config_B.py, observational catalogue and completed theoretical FITS.
Processing: load inputs, evaluate discrete posterior, save summaries and plots.
Output: separate Discrete_results directory; no changes to Main A or MCMC.
"""
import argparse
from datetime import datetime
from pathlib import Path
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import config_B as cfg
from observations import load_observations
from bayesian_grid import analyze_grid


def save_plots(result, directory):
    """Plot exact node masses, discrete marginals and MAP line comparison."""
    n = result['nodes']
    valid = n[n.usable]
    best = n.iloc[result['best']]
    fig,ax = plt.subplots(figsize=(8,6))
    ax.scatter(n.loc[~n.usable,'logM'], n.loc[~n.usable,'logmdot'], marker='x', color='gray',label='Excluded nodes')
    pts = ax.scatter(valid.logM,valid.logmdot,c=valid.posterior, s=90, cmap='viridis',vmin=0,vmax=max(valid.posterior),zorder=3)
    ax.scatter(best.logM,best.logmdot,marker='*',s=240,facecolors='none',edgecolors='red',label='MAP',zorder=4)
    ax.axhline(result['switch'],ls='--',color='gray',label='SS/ADAF switch')
    ax.set(xlabel=r'$\log_{10}(M_{\rm BH}/M_\odot)$',ylabel=r'$\log_{10}\dot m$',title=cfg.SOURCE_NAME+' - Discrete posterior')
    ax.legend(); fig.colorbar(pts,ax=ax,label='Posterior probability per node')
    fig.tight_layout(); fig.savefig(directory/'posterior_grid.png',dpi=200); plt.close(fig)
    fig,axes = plt.subplots(1,2,figsize=(10,4))
    for ax,(name,m) in zip(axes,result['marginals'].items()):
        ax.stem(m[name],m.posterior,basefmt=' ')
        row=result['summary'].set_index('parameter').loc[name]
        ax.axvspan(row.p16,row.p84,alpha=.12,label='16th–84th percentile')
        ax.axvline(row['median'],ls='--',label='Median')
        ax.set(xlabel=name,ylabel='Marginal probability',ylim=(0,1.05)); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(directory/'marginals.png',dpi=200); plt.close(fig)
    c=result['comparison']; x=np.arange(len(c)); scale=1e42
    fig,ax=plt.subplots(figsize=(8,4.5))
    ax.errorbar(x-.08,c.L_obs/scale,yerr=c.sigma_obs/scale,fmt='o',capsize=4,label='Observed')
    ax.scatter(x+.08,c.L_theory/scale,marker='s',label='CLOUDY MAP node')
    ax.set_xticks(x,c.line); ax.set_ylabel(r'Line luminosity [$10^{42}$ erg/s]'); ax.legend(); ax.set_title(cfg.SOURCE_NAME)
    fig.tight_layout(); fig.savefig(directory/'line_comparison.png',dpi=200); plt.close(fig)


def save_results(result, directory):
    """Save all node probabilities, summaries and observed/theory comparison."""
    from astropy.table import Table
    from astropy.io import fits
    primary=fits.PrimaryHDU()
    primary.header['CFGHASH']=result['grid_hash']
    primary.header['SOURCE']=str(cfg.SOURCE_NAME)
    primary.header['NONCONV']=result['allow_non_converged']
    primary.header['SWITCH']=result['switch']
    primary.header['WEIGHTS']='EQUALNODE'
    primary.header['PMUMEAN']=float(cfg.LOGM_PRIOR_MEAN)
    primary.header['PMUSIG']=float(cfg.LOGM_PRIOR_SIGMA)
    primary.header['PDMU']=float(cfg.LOGMDOT_PRIOR_MEAN)
    primary.header['PDSIG']=float(cfg.LOGMDOT_PRIOR_SIGMA)
    frames={'NODES':result['nodes'],'SUMMARY':result['summary'],'LINES':result['comparison'],
            'REGIMES':result['regime_probs'],'MARG_M':result['marginals']['logM'],'MARG_D':result['marginals']['logmdot']}
    hdus=[primary]
    for name,frame in frames.items():
        frame.to_csv(directory/(name.lower()+'.csv'),index=False)
        table=Table.from_pandas(frame)
        for col in table.colnames:
            if col.startswith('L_') or col=='sigma_obs':
                table[col].unit='erg / s'
            elif col=='M_BH':
                table[col].unit='solMass'
        hdus.append(fits.BinTableHDU(table,name=name))
    fits.HDUList(hdus).writeto(directory/'results.fits')


def main():
    """Run independent discrete analysis, using the existing Main B settings."""
    from astropy.table import Table
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--include-non-converged',dest='allow',action='store_true')
    mode.add_argument('--only-converged',dest='allow',action='store_false')
    parser.set_defaults(allow=cfg.ALLOW_NON_CONVERGED)
    args=parser.parse_args()
    print('MAIN B - DISCRETE BAYESIAN GRID')
    print('Source:',cfg.SOURCE_NAME,'\nGrid:',cfg.GRID_FILE)
    print('Allow non-converged:',args.allow)
    if args.allow:
        print('WARNING: non-converged models enabled; preliminary analysis only.')
    observed=load_observations()
    print(observed.to_string(index=False))
    result=analyze_grid(Table.read(cfg.GRID_FILE,format='fits'),observed,args.allow)
    nodes=result['nodes']; best=nodes.iloc[result['best']]
    print('\nGrid signature:',result['grid_hash'])
    print(f'Usable nodes: {nodes.usable.sum()}/{len(nodes)}')
    print('MAP model:')
    print(best[['logM','logmdot','M_BH','mdot','regime','converged','chi2','posterior']].to_string())
    print('\nMarginal quantiles (16,50,84):')
    for _,r in result['summary'].iterrows():
        print(f"{r.parameter} = {r['median']:.6g} -{r.error_minus:.6g} +{r.error_plus:.6g}")
        if r.p16==r.p84:
            print('WARNING: interval collapsed to one node; not zero physical uncertainty.')
    print(result['regime_probs'].to_string(index=False))
    print(result['comparison'].to_string(index=False))
    if best.logM in (nodes.logM.min(),nodes.logM.max()) or best.logmdot in (nodes.logmdot.min(),nodes.logmdot.max()):
        print('WARNING: MAP on outer grid boundary; consider extending grid.')
    name=str(cfg.SOURCE_NAME)
    if not name or Path(name).name!=name or name in ('.','..'):
        raise ValueError('Invalid source name')
    directory=cfg.ROOT/'Discrete_results'/name/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    directory.mkdir(parents=True,exist_ok=False)
    for filename in ('config_B.py','observations.py','bayesian_grid.py','mainB_discrete.py'):
        shutil.copy2(Path(__file__).resolve().parent/filename,directory)
    save_results(result,directory); save_plots(result,directory)
    print('\nOutput directory:',directory)
    print('MAIN B DISCRETE COMPLETED')


if __name__=='__main__':
    main()
