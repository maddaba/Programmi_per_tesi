from pathlib import Path  #
import numpy as np

c = 2.99792458e10
G = 6.67430e-8
h = 6.62607015e-27
kB = 1.380649e-16
sigma_sb = 5.670374419e-5
Msun = 1.98847e33
RYD_ERG = 13.605693122994 * 1.602176634e-12  #energy of 1 Rydberg in erg
ROOT = Path(__file__).resolve().parent  #trova da sola il path della cartella TESI/MCMC_CLOUDY
CLOUDY_EXE = Path('/home/maddaba/c25.00/source/cloudy.exe')  #dice dove è l'eseguibile della versione C25 di CLOUDY
OUTPUT_DIR = ROOT / 'MCMC_CLOUDY_runs'   #ecco dove vengono salvati i risultati

LOG_N_H = 10.0  #nuemro di nuclei di idrogeno per unità di volme
LOG_COLUMN = 23.0  #densità colonnare idrogeno
COVERING_FACTOR = 0.1

APPLY_CF_TO_INTENSITY = False  #tengo solo CLOUDY interno

LINES = {  #elemento, stadio di ionizzazione, lunghezza d'onda in Angstrom
    'Halpha': ('H', 1, 6562.80),
    'Hbeta': ('H', 1, 4861.32),
    'Hdelta': ('H', 1, 4101.73),
    'CIII': ('C', 3, 1908.73),
    'CIV': ('Blnd', 0, 1549.0,),    
    'HeII': ('He', 2, 1640.41),   
    'MgII': ('Blnd', 0, 2798.0),  
}
TOLERANCE_A = {'Halpha':0.001, 'Hbeta': 0.001, 'Hdelta': 0.001,
               'CIII': 0.001, 'CIV': 0.001, 'HeII': 0.001, 'MgII': 0.001}    #piccola così permette di distinguere lambda vicine

CFG = {#parametri dei modelli di accrescimento
    'eta': 0.083, 'Nr': 80, 'Nnu_ss': 120,  #numero di frequenze considerate in SS
    'nu_min_ss': 1e13, 'nu_max_ss': 1e17,
    'alfa': 0.3, 'rmin': 3.0, 'rmax': 1000.0,
    'delta': 0.0, 'beta_adaf': 0.5,
    'c1': 0.5, 'c3': 0.3, 'tnorm': 1.68e-10,
    'Nnu_adaf': 120, 'nu_min_adaf': 1e10, 'nu_max_adaf': 1e17,
    'root_y0': [0.5, 1.0, 0.99], 'root_tol': 1e-10,
    'logmdot_switch': -2.0,
    # BLR radius-luminosity relation (Bentz et al. 2009)
    "blr_K": -21.3,
    "blr_alpha": 0.519,
    "blr_lambda_A": 5100.0,
}


CFG.update({  #configurazione per il MCMC
    "file_linee": str(ROOT / "Tab_completa_revisione.csv"),
    "label_target": "J152422.56",  ##################################################################
    "exclude_lines": ["Hd"],
    "rel_err": 0.05,
    "luminosity_scale": 1e42,

    "prior_logm_mu": 8.6, "prior_logm_sigma": 0.6,
    "prior_logmdot_mu": -1.9, "prior_logmdot_sigma": 0.4,
    "guess_logm": np.log10(1e9),       #inizializzazione dei walker
    "guess_logmdot": np.log10(1e-2),
    "spread_logm": 0.15, "spread_logmdot": 0.15, #walker estratti da gaus centrate nei valori ma con disperisone 

    # Temporary bounds for a quick MCMC test
    "bounds_logm": (8., 9.),
    "bounds_logmdot": (-2.5, -1.),

    "nwalkers": 8, "nsteps": 30, "burn_in": 10, "thin": 1,   #thin=1 vuol dire che conservo ogni campione
    "random_seed": 42,  #per riprodurre inizializzaz e campionamento
    # 'original': Ldisk = mdot Ledd in entrambi i regimi, come primo script.
    # 'sed': Ldisk = integrale Lnu (anche ADAF), scelta alternativa.
    "radius_mode": "original",
    "iterate_command": "",  #così 1 sola iterazione
    "require_convergence": True,  #true=interrompe il calcolo in caso di mancata convergenza, false=stampa warning e prosegue
    "timeout_s": 300,  #tempo max in sec consentito per singola esecuzione cloudy
})


# Attivare soltanto dopo aver costruito e validato grid.npz.
CFG['use_grid'] = True   #false=> calcolo CLOUDY per ogni campione, true=>uso griglia pre-calcolata
