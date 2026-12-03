from pathlib import Path
import re
import subprocess
import numpy as np
import pandas as pd

c = 2.99792458e10
G = 6.67430e-8
h = 6.62607015e-27
kB = 1.380649e-16
sigma_sb = 5.670374419e-5
Msun = 1.98847e33
RYD_ERG = 13.605693122994 * 1.602176634e-12

ROOT = Path.cwd()
CLOUDY_EXE = Path('/home/maddaba/c25.00/source/cloudy.exe')
OUTPUT_DIR = ROOT / 'test_column_cloudy_runs'
RESULT_FILE = ROOT / 'luminosita_vs_column.txt'
MASS = 5e8  # Msun
MDOT = 5e-2  # Eddington-scaled
LOG_COLUMNS = np.linspace(21.0, 25.0, 5)  # log10(N_H / cm^-2)
LOG_RADIUS = 18.0  # raggio fisso: R = 10^18 cm
LOG_N_H = 10.0  # log10(n_H / cm^-3), fisso
COVERING_FACTOR = 0.1
APPLY_CF_TO_INTENSITY = False

LINES = {
    'Halpha': ('H', 1, 6564.0),
    'Hbeta': ('H', 1, 4861.0),
    'Hdelta': ('H', 1, 4102.0),
    'CIII': ('C', 3, 1909.0),
    'CIV': ('Blnd', 0, 1549.0),
    'HeII': ('He', 2, 228.855),
    'MgII': ('Mg', 2, 2798.0),
}
TOLERANCE_A = {'Halpha': 2.0, 'Hbeta': 1.0, 'Hdelta': 1.0,
               'CIII': 0.5, 'CIV': 0.001, 'HeII': 0.001, 'MgII': 0.001}
CFG = {
    'eta': 0.083, 'Nr': 80, 'Nnu_ss': 120,
    'nu_min_ss': 1e13, 'nu_max_ss': 1e17,
}

def build_ss_spectrum(
    black_hole_mass_solar,
    eddington_accretion_rate,
    cfg
):
    """
    Compute the spectral energy distribution of a
    Shakura-Sunyaev thin accretion disk.

    Input:
        - black_hole_mass_solar:
          black-hole mass in solar masses

        - eddington_accretion_rate:
          accretion rate normalized to the Eddington value

        - cfg:
          configuration dictionary containing numerical
          and physical model parameters

    Processing:
        - compute Eddington luminosity
        - derive physical mass accretion rate
        - construct radial disk grid
        - compute disk temperature profile
        - evaluate blackbody emission at each radius
        - integrate emission over the entire disk

    Output:
        - frequency array
        - monochromatic luminosity spectrum (Lnu)
        - spectral energy distribution (nuLnu)
        - dictionary containing model information
    """

    # Convert black-hole mass from solar masses to CGS units
    black_hole_mass = black_hole_mass_solar * Msun

    # Retrieve model parameters from configuration
    radiative_efficiency = cfg["eta"]

    number_radial_points = cfg["Nr"]

    number_frequency_points = cfg["Nnu_ss"]

    minimum_frequency = cfg["nu_min_ss"]
    maximum_frequency = cfg["nu_max_ss"]

    # Compute Eddington luminosity
    eddington_luminosity = (
        1.3e38 * black_hole_mass_solar
    )

    # Compute total disk luminosity
    disk_luminosity = (
        eddington_accretion_rate
        * eddington_luminosity
    )

    # Convert luminosity into physical mass accretion rate
    mass_accretion_rate = (
        disk_luminosity
        / (radiative_efficiency * c**2)
    )

    # Compute characteristic disk radii
    schwarzschild_radius = (
        2 * G * black_hole_mass
        / c**2
    )

    inner_radius = 3 * schwarzschild_radius

    outer_radius = 3000 * schwarzschild_radius

    # Construct logarithmically spaced radial grid
    radius_grid = np.logspace(
        np.log10(inner_radius),
        np.log10(outer_radius),
        number_radial_points
    )

    # Inner-boundary correction factor
    boundary_factor = (
        1.0
        - np.sqrt(inner_radius / radius_grid)
    )

    boundary_factor = np.clip(
        boundary_factor,
        0.0,
        None
    )

    # Compute effective temperature profile
    temperature_profile = (
        (
            3
            * G
            * black_hole_mass
            * mass_accretion_rate
        )
        /
        (
            8
            * np.pi
            * sigma_sb
            * radius_grid**3
        )
        * boundary_factor
    )**0.25

    # Construct frequency grid
    frequency_grid = np.logspace(
        np.log10(minimum_frequency),
        np.log10(maximum_frequency),
        number_frequency_points
    )

    # Allocate Planck-function matrix
    planck_function = np.zeros(
        (
            number_frequency_points,
            number_radial_points
        )
    )

    # Evaluate blackbody emission at each radius
    for j in range(number_radial_points):

        if temperature_profile[j] <= 0:
            continue

        x = (
            h * frequency_grid
            /
            (
                kB
                * temperature_profile[j]
            )
        )

        # Prevent numerical overflow
        x = np.clip(
            x,
            1e-12,
            700.0
        )

        planck_function[:, j] = (
            (
                2
                * h
                * frequency_grid**3
                / c**2
            )
            /
            (
                np.exp(x) - 1.0
            )
        )

    # Integrate the contribution of all disk annuli
    integrand = (
        radius_grid[None, :]
        * planck_function
    )

    integrated_intensity = np.trapz(
        integrand,
        radius_grid,
        axis=1
    )

    # Convert intensity into luminosity
    luminosity_spectrum = (
        4                                        
        * np.pi**2
        * integrated_intensity
    )

    # Compute spectral energy distribution
    spectral_energy_distribution = (
        frequency_grid
        * luminosity_spectrum
    )

    # Store additional physical information
    model_info = {

        "regime": "SS",

        "black_hole_mass_solar":
            black_hole_mass_solar,

        "eddington_accretion_rate":
            eddington_accretion_rate,

        "eddington_luminosity":
            eddington_luminosity,

        "disk_luminosity":
            disk_luminosity,

        "mass_accretion_rate_cgs":
            mass_accretion_rate
    }

    return (
        frequency_grid,
        luminosity_spectrum,
        spectral_energy_distribution,
        model_info
    )


def save_sed(nu, lnu, path):
    nu = np.asarray(nu, dtype=float)
    lnu = np.asarray(lnu, dtype=float)
    good = np.isfinite(nu) & np.isfinite(lnu) & (nu > 0) & (lnu > 0)
    nu, lnu = nu[good], lnu[good]
    ix = np.argsort(nu)
    nu, lnu = nu[ix], lnu[ix]
    if len(nu) < 3 or np.any(np.diff(nu) <= 0):
        raise ValueError('SED non valida')
    lint = float(np.trapz(lnu, nu))
    if not np.isfinite(lint) or lint <= 0:
        raise ValueError('Luminosita integrata non valida')
    with path.open('w') as f:
        f.write('# E(Ryd)  Lnu/max(Lnu)\n')
        for v, l in zip(nu, lnu):
            f.write(f'{h*v/RYD_ERG:.12e} {l/lnu.max():.12e}\n')
        f.write('***\n')
    return lint



def parse_intensita_cloudy(path):
    text = path.read_text(errors='replace')

    if not text or 'per unit inner area' not in text.splitlines()[0].lower():
        raise ValueError(f'Unita del file .int non verificate: {path}')

    if 'begin emission lines' not in text.lower():
        raise ValueError('Manca begin emission lines nel file .int')

    text = re.split(
        r'begin emission lines', text, flags=re.I
    )[-1]

    rows = []

    pat = re.compile(
        r'^\s*([A-Za-z]{1,2})\s+(\d+)\s+(.*?)\s+'
        r'(\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?[Amun])\s+'
        r'([+-]?\d+(?:\.\d*)?(?:[Ee][+-]?\d+)?)\s*$'
    )

    # Riconosce la voce autonoma Blnd 1549.00A
    pat_blend = re.compile(
        r'^\s*Blnd\s+1549\.00A\s+'
        r'([+-]?\d+(?:\.\d*)?(?:[Ee][+-]?\d+)?)\s*$'
    )

    for raw in text.splitlines():

        # Prima cerca il blend CIV
        m_blend = pat_blend.match(raw)

        if m_blend:
            rows.append((
                'Blnd', 0, 1549.0,
                float(m_blend.group(1)), 'Blnd'
            ))
            continue

        # Poi legge le normali righe ioniche
        m = pat.match(raw)

        if not m:
            continue

        element, stage, descriptor, wave, intensity = m.groups()

        # Mantiene solo le righe senza descrittore
        if descriptor.strip():
            continue

        unit = wave[-1]
        wavelength = float(wave[:-1])

        if unit in ('m', 'u'):
            wavelength *= 1e4
        elif unit == 'n':
            wavelength *= 10
        elif unit != 'A':
            continue

        rows.append((
            element.capitalize(),
            int(stage),
            wavelength,
            float(intensity),
            ''
        ))

    if not rows:
        raise ValueError(
            f'Nessuna riga totale riconosciuta in {path}'
        )

    return pd.DataFrame(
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





def run_one_column(log_column, nu, lnu, lint):
    """Esegue CLOUDY per una colonna di idrogeno, con tutti gli altri parametri fissi."""
    stem = f'SS_logNH_{log_column:.2f}'.replace('.', 'p')
    directory = OUTPUT_DIR / stem
    directory.mkdir(parents=True, exist_ok=True)
    save_sed(nu, lnu, directory / f'{stem}.sed')

    commands = [
        f'title SS M={MASS:.6e} mdot={MDOT:.6e} logNH={log_column:.4f}',
        f'table SED "{stem}.sed"',
        f'luminosity total {np.log10(lint):.9f}',
        f'radius {LOG_RADIUS:.4f}',
        f'hden {LOG_N_H:.4f}',
        f'stop column density {log_column:.4f}',
        f'covering factor {COVERING_FACTOR:.6f}',
        'iterate',
        f'save last lines intensity "{stem}.int" emergent column all',
        f'save last lines labels "{stem}.labels"',
        'database print',
        'print citation',
    ]
    (directory / f'{stem}.in').write_text('\n'.join(commands) + '\n')

    run = subprocess.run(
        [str(CLOUDY_EXE), '-r', stem], cwd=directory,
        capture_output=True, text=True
    )
    out = directory / f'{stem}.out'
    outtext = out.read_text(errors='replace') if out.exists() else ''
    if run.returncode != 0 or 'Cloudy exited OK' not in outtext:
        raise RuntimeError(
            f'CLOUDY fallito per logNH={log_column:.2f}\n'
            + run.stderr[-2000:] + '\n'
            + '\n'.join(outtext.splitlines()[-30:])
        )

    df = parse_intensita_cloudy(directory / f'{stem}.int')
    radius = 10.0 ** LOG_RADIUS
    area = 4.0 * np.pi * radius**2
    cf_scale = COVERING_FACTOR if APPLY_CF_TO_INTENSITY else 1.0

    result = {}
    for name, spec in LINES.items():
        try:
            intensity = extract_line(df, name, spec)
            result[name] = area * cf_scale * intensity
        except ValueError as exc:
            print('ATTENZIONE:', exc)
            result[name] = np.nan
    return result


def main():
    if not CLOUDY_EXE.is_file():
        raise FileNotFoundError(f'Eseguibile CLOUDY non trovato: {CLOUDY_EXE}')
    if not 0 < COVERING_FACTOR <= 1:
        raise ValueError('Covering factor deve essere in (0, 1]')

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    nu, lnu, _, _ = build_ss_spectrum(MASS, MDOT, CFG)
    common_sed = OUTPUT_DIR / 'continuo_SS_comune.sed'
    lint = save_sed(nu, lnu, common_sed)

    with RESULT_FILE.open('w') as f:
        f.write(f'# Modello SS; M={MASS:.8e} Msun; mdot={MDOT:.8e}\n')
        f.write(f'# logR_cm={LOG_RADIUS}; log_nH={LOG_N_H}; Cf={COVERING_FACTOR}\n')
        f.write('# Luminosita delle righe in erg/s; nan = riga non identificata o run fallito\n')
        f.write('# logNH_cm-2 NH_cm-2 ' + ' '.join(LINES) + '\n')
        for log_column in LOG_COLUMNS:
            print(f'Avvio CLOUDY: logNH={log_column:.2f}, NH={10**log_column:.4e} cm^-2')
            try:
                values = run_one_column(log_column, nu, lnu, lint)
            except Exception as exc:
                print(f'ERRORE: logNH={log_column:.2f}: {exc}')
                values = {name: np.nan for name in LINES}
            f.write(f'{log_column:.4f} {10**log_column:.8e} '
                    + ' '.join(f'{values[name]:.8e}' for name in LINES) + '\n')
            f.flush()
    print(f'Risultati salvati in: {RESULT_FILE}')


if __name__ == '__main__':
    main()
