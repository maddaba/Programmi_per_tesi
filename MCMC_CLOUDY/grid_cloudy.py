"""Griglia persistente, separata per regime. Nessuna estrapolazione."""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.interpolate import RegularGridInterpolator
import config as C
from CLOUDY import predict_lines_from_cloudy


def signature(cfg):
    """
    Compute a unique signature for the grid based on the configuration parameters."""
    keys = 'eta Nr Nnu_ss nu_min_ss nu_max_ss alfa rmin rmax delta beta_adaf c1 c3 tnorm Nnu_adaf nu_min_adaf nu_max_adaf root_y0 root_tol logmdot_switch radius_mode iterate_command bounds_logm bounds_logmdot'.split()   #crea una lista di chiavi che rappresentano i parametri della configurazione cfg che influenzano la griglia di modelli. Questi parametri includono proprietà fisiche del modello, come l'efficienza radiativa, il numero di punti radiali e di frequenza, i limiti di frequenza, i parametri del modello ADAF e SS, e altre impostazioni rilevanti per la simulazione.
    payload = [dict((k,cfg[k]) for k in keys), C.LINES, C.TOLERANCE_A, C.LOG_N_H, C.LOG_COLUMN, C.COVERING_FACTOR, C.APPLY_CF_TO_INTENSITY]  #fa una lista chiamata payload che contiene un dizionario con i parametri della configurazione cfg selezionati dalle chiavi definite in precedenza, insieme ad altre costanti e impostazioni rilevanti per la simulazione, come le linee di emissione, le tolleranze, la densità del gas e il fattore di copertura.
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()   


def evaluate(job):
    """
    Esegue una singola valutazione della griglia per un dato set di parametri."""   
    theta, cfg, path = job  #crea una tupla contenente i parametri theta, la configurazione cfg e il percorso del file path
    if path.exists(): return np.load(path)  #se il file esiste già, carica i valori salvati e li restituisce
    values, _ = predict_lines_from_cloudy(theta, list(C.LINES), cfg)  #chiama la funzione predict_lines_from_cloudy per ottenere i valori delle linee di emissione previste da CLOUDY per i parametri theta e la configurazione cfg
    np.save(path, values)
    return values  


def build(cfg, nm, nd, workers):
    """
    Build a grid of CLOUDY models for different black-hole masses and accretion rates."""
    C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    folder = C.OUTPUT_DIR / ('grid_' + signature(cfg)[:16]); folder.mkdir(exist_ok=True)
    m = np.linspace(*cfg['bounds_logm'], nm)
    switch = cfg['logmdot_switch']; lo, hi = cfg['bounds_logmdot']
    if not lo < switch < hi: raise ValueError('La griglia richiede entrambi i regimi')
    result = dict(m=m, signature=signature(cfg), names=list(C.LINES))
    for regime, rates in [('ADAF', np.linspace(lo, np.nextafter(switch, -np.inf), nd)), ('SS', np.linspace(switch, hi, nd))]:  #se il regime è ADAF, crea un array di tassi di accrescimento che vanno dal limite inferiore fino a poco prima del valore di switch; se il regime è SS, crea un array di tassi di accrescimento che vanno dal valore di switch fino al limite superiore.
        jobs = [((float(x),float(y)),cfg,folder / (f'{regime}_{x.hex()}_{y.hex()}.npy')) for x in m for y in rates]  #crea una lista di lavori (jobs) che rappresentano tutte le combinazioni possibili di massa del buco nero (x) e tasso di accrescimento (y) per il regime corrente. Ogni lavoro è una tupla contenente i parametri theta (x, y), la configurazione cfg e il percorso del file in cui salvare i risultati della simulazione.
        with ProcessPoolExecutor(max_workers=workers) as pool:  #crea un pool di processi per eseguire i lavori in parallelo, utilizzando il numero massimo di processi specificato da workers.
            vals = []
            for i,v in enumerate(pool.map(evaluate,jobs),1):  
                vals.append(v); print(f'{regime}: {i}/{len(jobs)}',flush=True)
        result[regime+'_rates'] = rates   #salva i tassi di accrescimento per il regime corrente nel dizionario result, utilizzando la chiave corrispondente al regime (ad esempio, 'ADAF_rates' o 'SS_rates').
        result[regime+'_values'] = np.array(vals).reshape(nm,nd,len(C.LINES))
    np.savez_compressed(C.OUTPUT_DIR/'grid.npz', **result)


class GridModel:
    """
    Class representing a grid of precomputed CLOUDY models for different black-hole masses and accretion rates."""
    def __init__(self,cfg):
        self.switch=cfg['logmdot_switch']
        with np.load(C.OUTPUT_DIR/'grid.npz') as data:
            if str(data['signature']) != signature(cfg): raise ValueError('Griglia incompatibile con config.py')
            self.names=list(data['names']); self.models={}
            for regime in ('ADAF','SS'):
                values=data[regime+'_values']
                if not np.isfinite(values).all() or (values<0).any(): raise ValueError('Griglia non valida')
                # Interpolazione lineare in luminosita: conserva anche gli zeri.
                self.models[regime]=RegularGridInterpolator((data['m'],data[regime+'_rates']),values,bounds_error=True)
    def predict(self,theta,names):
        regime='ADAF' if theta[1]<self.switch else 'SS'
        values=self.models[regime](np.asarray(theta))[0]
        return values[[self.names.index(n) for n in names]], {'regime':regime}


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--nm',type=int,default=5); p.add_argument('--nd',type=int,default=5); p.add_argument('--workers',type=int,default=1); a=p.parse_args()
    if min(a.nm,a.nd)<2 or a.workers<1: p.error('dimensioni >= 2, workers >= 1')
    build(C.CFG,a.nm,a.nd,a.workers)
