import numpy as np
import pandas as pd
import re, subprocess, tempfile, json  #servono per eseguire CLOUDY e leggere i file di output
from pathlib import Path
from config import c, h, RYD_ERG, CLOUDY_EXE, OUTPUT_DIR, LOG_N_H, LOG_COLUMN, COVERING_FACTOR, APPLY_CF_TO_INTENSITY, LINES, TOLERANCE_A
from spectrum import build_unified_spectrum

def save_sed(nu, lnu, path):
    """
    Save the spectral energy distribution to a file in CLOUDY format.
    """
    nu = np.asarray(nu, dtype=float)  #input diventano array numerici
    lnu = np.asarray(lnu, dtype=float)
    good = np.isfinite(nu) & np.isfinite(lnu) & (nu > 0) & (lnu > 0)  #per ogni coppia frequenza-luminosità, seleziona solo quelle finite e positive
    nu, lnu = nu[good], lnu[good]   #prende solo quelle buone
    ix = np.argsort(nu)  #ordina le frequenze in ordine crescente
    nu, lnu = nu[ix], lnu[ix]  #ri-ordina array usando gli stessi indici
    if len(nu) < 3 or np.any(np.diff(nu) <= 0): 
        raise ValueError('SED non valida')
    lint = float(np.trapz(lnu, nu))  #L_SED!!!!!!!!!!!!!!!!!!!!
    if not np.isfinite(lint) or lint <= 0:
        raise ValueError('Luminosita integrata non valida')
    with path.open('w') as f:   #creo file per la SED in formato CLOUDY
        f.write('# E(Ryd)  Lnu/max(Lnu)\n')
        for v, l in zip(nu, lnu):
            f.write(f'{h*v/RYD_ERG:.12e} {l/lnu.max():.12e}\n')
        f.write('***\n')
    return lint


def parse_intensita_cloudy(path):
    """
    Function to parse the output of CLOUDY and extract the emission line intensities.
    NB: parse=analizza
    """
    text = path.read_text(errors='replace') #legge int e lo memorizza in stringa text  #eventuali errori di codifica vengono sostituiti con carattere speciale

    if not text or 'per unit inner area' not in text.splitlines()[0].lower():  #verifica unità misura inetsità in .int
        raise ValueError(f'Unita del file .int non verificate: {path}')

    if 'begin emission lines' not in text.lower(): #controlla se file è vuoto
        raise ValueError('Manca begin emission lines nel file .int')

    text = re.split(  #divide testo in righe singole
        r'begin emission lines', text, flags=re.I
    )[-1] # -1= prende l'ultima parte del testo dopo la divisione, che contiene le righe di emissione

    rows = []  #crea lista vuota dove ci andranno le righe di emiss riconsociute dal parser

    pat = re.compile(  #prepara modello testuale per riconoscere righe di emissione ioniche
        r'^\s*([A-Za-z]{1,2})\s+(\d+)\s+(?:(.*?)\s+)?'
        r'(\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?[Amun])\s+'
        r'([+-]?\d+(?:\.\d*)?(?:[Ee][+-]?\d+)?)\s*$'
    )#-->elemento, stadio, descrittore, lambda, intensità

    # Riconosce la voce autonoma Blnd 1549.00A e quella di MgII
    pat_blend = re.compile(
        r'^\s*Blnd\s+(1549\.00|2798\.00)A\s+'
        r'([+-]?\d+(?:\.\d*)?(?:[Ee][+-]?\d+)?)\s*$'
    )

    for raw in text.splitlines():#ciclo scorre una per una tutte le righe testauli nella zona emissioni

        # Prima cerca il blend 
        m_blend = pat_blend.match(raw)

        if m_blend:
            rows.append((
                'Blnd', #identificativo
                0,#stadio
                float(m_blend.group(1)),#lambda
                float(m_blend.group(2)),#intensità
                'Blnd' #descrittore
            ))
            continue

        # Poi legge le normali righe ioniche
        m = pat.match(raw)  #pat->prima, match=verifica se riga corrente corrisponde al modello di riga ionica

        if not m:#se riga non corrisponde al modello, passa alla successiva
            continue

        element, stage, descriptor, wave, intensity = m.groups()  #estrazione dei gruppi catturati dal modello regex: elemento, stadio, descrittore, lunghezza d'onda, intensità

        # Mantiene solo le righe senza descrittore, così da evitare righe di emissione complesse o multiple
        if descriptor and descriptor.strip():
            continue

        unit = wave[-1] #estrazione dell'ultimo carattere della lunghezza d'onda, che indica l'unità di misura (A, m, u, n)
        wavelength = float(wave[:-1])  #estrazione della lunghezza d'onda numerica, convertendo la parte della stringa senza l'ultimo carattere in un numero float

        if unit in ('m', 'u'): #se l'unità è metri o micrometri, converte la lunghezza d'onda in Angstrom
            wavelength *= 1e4
        elif unit == 'n':#se l'unità è nanometri, converte la lunghezza d'onda in Angstrom
            wavelength *= 10
        elif unit != 'A':#se l'unità non è Angstrom, metri, micrometri o nanometri, solleva un errore
            continue

        rows.append((#aggiunge la riga riconosciuta alla lista rows
            element.capitalize(),
            int(stage),
            wavelength,
            float(intensity),
            ''   #descrittore vuoto per righe normali
        ))

    if not rows:
        raise ValueError(
            f'Nessuna riga totale riconosciuta in {path}'
        )

    return pd.DataFrame(  #converte la lista di righe riconosciute in un DataFrame pandas, con colonne per elemento, stadio, lunghezza d'onda, intensità e descrittore
        rows,
        columns=[
            'element',
            'stage',
            'wavelength_A',
            'I_area',
            'descriptor'
        ]
    )


def extract_line(df, name, specification): 
    """
    Estract the intensity of a specific emission line from the parsed CLOUDY output.
    """

    elem, stage, wavelength = specification

    # Seleziona elemento e stadio ionico
    candidates = df[
        (df.element == elem) &
        (df.stage == stage)
    ].copy()

    # Calcola la distanza dalla lunghezza d'onda richiesta
    candidates['delta_A'] = abs(
        candidates.wavelength_A - wavelength
    )

    # Applica la tolleranza
    candidates = candidates[
        candidates.delta_A <= TOLERANCE_A[name]
    ]

    # Deve esistere una sola corrispondenza
    if len(candidates) != 1:
        details = candidates[
            ['element', 'wavelength_A', 'I_area']
        ].to_dict('records')

        raise ValueError(
            f'{name} {wavelength} A: '
            f'{len(candidates)} corrispondenze: {details}'
        )

    return float(candidates.iloc[0].I_area)


def predict_lines_from_cloudy(theta, names, cfg, keep=False):
    """
    Predict emission line luminosities using CLOUDY for given parameters.
    """
    logm, logmdot = theta  #input parameters: log of mass and log of accretion rate
    mass, mdot = 10.**logm, 10.**logmdot
    nu, lnu, _, info = build_unified_spectrum(logm, logmdot, cfg)  #invoke the function to build the unified spectrum based on the input parameters and configuration
    
    with tempfile.TemporaryDirectory(prefix='cloudy_', dir=OUTPUT_DIR) as tmp:  #crea la directory temporanea per i file di input/output di CLOUDY
        directory = Path(tmp)  #converte percorso in oggetto path

        lint = save_sed(nu, lnu, directory/'model.sed')  #pone il file della SED in formato CLOUDY nella directory temporanea e restituisce la luminosità integrata
        ldisk = mdot * 1.3e38 * mass if cfg['radius_mode'] == 'original' else lint  #calcola la luminosità del disco in base al regime di calcolo scelto (originale o basato sulla SED)
        lbol = 2 * ldisk   
        lambda_ref = cfg["blr_lambda_A"] * 1e-8  #pone la lunghezza d'onda di riferimento per il calcolo del raggio della BLR in cm (5100 A = 5100 * 1e-8 cm)
        nu_ref = c / lambda_ref

        # Check that the reference frequency is inside the SED
        if not nu.min() <= nu_ref <= nu.max():
            raise ValueError("5100 A outside the SED frequency range")

        # Interpolate Lnu at 5100 A [erg/s/Hz]
        lnu_5100 = np.interp(nu_ref, nu, lnu)
        # Units: erg/s
        L5100 = nu_ref * lnu_5100
        # Check luminosity
        if not np.isfinite(L5100) or L5100 <= 0:
            raise ValueError("Invalid luminosity at 5100 A")
        
        # BLR radius-luminosity relation (Bentz et al. 2009)
        # Radius in light-days
        logR_lightdays = (
            cfg["blr_K"]
            + cfg["blr_alpha"] * np.log10(L5100))
        R_lightdays = 10**logR_lightdays
        # Convert BLR radius from light-days to cm
        radius = R_lightdays * c * 86400  #86400 = seconds in a day
        # Logarithmic radius [cm] for CLOUDY
        #logr = float(f'{np.log10(radius):.12f}')

        # TEMPORARY TEST: fixed BLR radius
        logr = 17.0

        # Prepare CLOUDY input commands
        commands = ['title MCMC CLOUDY', 'table SED "model.sed"',
                    f'luminosity total {np.log10(lint):.9f}', f'radius {logr:.12f}',
                    f'hden {LOG_N_H:.4f}', f'stop column density {LOG_COLUMN:.4f}',
                    f'covering factor {COVERING_FACTOR:.6f}', cfg['iterate_command'],
                    'save last lines intensity "model.int" emergent column all',
                    'save last lines labels "model.labels"', 'database print', 'print citation']
        # Remove empty commands from the CLOUDY input
        commands = [cmd for cmd in commands if cmd.strip()]
        (directory/'model.in').write_text('\n'.join(commands)+'\n')
        # Run CLOUDY
        run = subprocess.run([str(CLOUDY_EXE), '-r', 'model'], cwd=directory,
                             capture_output=True, text=True, timeout=cfg['timeout_s']) #dove: cap..=memorizza output e lo fa come testo (text)
        out = directory/'model.out'
        text = out.read_text(errors='replace') if out.exists() else ''
        if run.returncode or 'Cloudy exited OK' not in text:
            raise RuntimeError('CLOUDY failed: '+run.stderr[-1000:]+text[-2000:])
        
        if (
            'another iteration is needed' in text.lower()
            or 'iterate to convergence did not converge' in text.lower()
        ):
            print(
                f'WARNING: CLOUDY non convergente: '
                f'logM={logm:.4f}, '
                f'logmdot={logmdot:.4f}, '
                f'regime={info["regime"]}',
                flush=True
            )
        
        df = parse_intensita_cloudy(directory/'model.int')  #estrae le intensità delle righe di emissione dal file .int generato da CLOUDY
        area = 4*np.pi*(10.**logr)**2  #calcola l'area della superficie sferica corrispondente al raggio della BLR in cm^2
        scale = COVERING_FACTOR if APPLY_CF_TO_INTENSITY else 1.  #cf esterno applicato o no
        values = np.array([extract_line(df, n, LINES[n])*area*scale for n in names])  #luminosità
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError('Luminosita CLOUDY non valide')

        meta = dict(
            MASS=mass,
            MDOT=mdot,
            L_DISK=ldisk,
            LBOL=lbol,
            L_SED=lint,
            L5100=L5100,
            R_BLR_lightdays=R_lightdays,
            R_BLR=10.**logr,
            regime=info['regime'])

        if keep:  #salva la directory temporanea con i file di input/output di CLOUDY in una nuova directory all'interno di OUTPUT_DIR, con un nome che inizia con 'best_'
            import shutil  #shutil=modulo per operazioni di copia e rimozione file/directory
            dest = Path(tempfile.mkdtemp(prefix='best_', dir=OUTPUT_DIR))  #crea una nuova directory temporanea all'interno di OUTPUT_DIR con prefisso 'best_'
            shutil.copytree(directory, dest, dirs_exist_ok=True)# copia tutti i file dalla directory temporanea di CLOUDY alla nuova directory creata, sovrascrivendo eventuali file esistenti
            (dest/'parameters.json').write_text(json.dumps(meta, indent=2))  #salva i parametri di input e output in un file JSON all'interno della nuova directory creata
        return values, meta


