"""
MAIN A - Configuration file

Define the physical and numerical parameters, the CLOUDY settings
and the mass and accretion rate grids required to construct
the theoretical BLR emission-line luminosity grid.
"""

import numpy as np
from pathlib import Path


# ============================================================
# 1. FILE PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent

# CLOUDY executable
CLOUDY_EXE = Path("/home/maddaba/c25.00/source/cloudy.exe")

# Theoretical grid directory
GRID_DIR = ROOT / "Grid"

# Final theoretical grid
GRID_FILE = GRID_DIR / "grid_cloudy.fits"

# Previous theoretical grid to be reused
PREVIOUS_GRID_FILE = GRID_DIR / "grid_cloudy_6x6.fits"


# ============================================================
# 2. PHYSICAL CONSTANTS (CGS UNITS)
# ============================================================

c = 2.99792458e10

G = 6.67430e-8

h = 6.62607015e-27

kB = 1.380649e-16

sigma_sb = 5.670374419e-5

Msun = 1.98847e33

# Conversion from Rydberg to erg
RYD_ERG = 13.605693122994 * 1.602176634e-12


# ============================================================
# 3. SHAKURA-SUNYAEV MODEL PARAMETERS
# ============================================================

CFG = {

    # Radiative efficiency
    "eta": 0.083,

    # Number of radial grid points
    "Nr": 80,

    # Number of frequency grid points
    "Nnu_ss": 120,

    # Frequency range [Hz]
    "nu_min_ss": 1e13,

    "nu_max_ss": 1e17
}


# ============================================================
# 4. ADAF MODEL PARAMETERS
# ============================================================

CFG.update({

    # Viscosity parameter
    "alfa": 0.3,

    # Inner and outer radii
    "rmin": 3.0,

    "rmax": 1000.0,

    # Fraction of viscous heating deposited into electrons
    "delta": 0.0,

    # Gas-pressure fraction
    "beta_adaf": 0.5,

    # ADAF structure coefficients
    "c1": 0.5,

    "c3": 0.3,

    # Electron temperature normalization
    "tnorm": 1.68e-10,

    # Frequency grid
    "Nnu_adaf": 120,

    "nu_min_adaf": 1e10,

    "nu_max_adaf": 1e17,

    # Initial guess for the nonlinear solver
    "root_y0": [0.5, 1.0, 0.99],

    # Numerical tolerance
    "root_tol": 1e-10
})


# ============================================================
# 5. ADAF / SS TRANSITION
# ============================================================

# logmdot < -2.0  -> ADAF
# logmdot >= -2.0 -> SS

CFG["logmdot_switch"] = -2.0


# ============================================================
# 6. CLOUDY PHYSICAL PARAMETERS
# ============================================================

# Hydrogen number density: log10(n_H / cm^-3)
LOG_N_H = 10.0

# Hydrogen column density: log10(N_H / cm^-2)
LOG_COLUMN = 23.0

# BLR covering factor
COVERING_FACTOR = 0.1

# Whether to apply an additional covering factor
# when converting CLOUDY intensities into luminosities
APPLY_CF_TO_INTENSITY = False


# ============================================================
# 7. CLOUDY NUMERICAL PARAMETERS
# ============================================================

CFG.update({

    # CLOUDY iteration command
    "iterate_command": "iterate to convergence",

    # Save non-converged models with an explicit flag
    "require_convergence": False,

    # Maximum execution time per simulation [s]
    "timeout_s": 1800
})


# ============================================================
# 8. EMISSION LINES
# ============================================================

# Each line is identified by:
# (element, ionization stage, wavelength [Angstrom])

LINES = {

    "Halpha": ("H", 1, 6562.80),

    "Hbeta": ("H", 1, 4861.32),

    "Hdelta": ("H", 1, 4101.73),

    "CIII": ("C", 3, 1908.73),

    "CIV": ("Blnd", 0, 1549.0),

    "HeII": ("He", 2, 1640.41),

    "MgII": ("Blnd", 0, 2798.0)
}

# Wavelength tolerance used to identify CLOUDY emission lines
TOLERANCE_A = {

    name: 0.001

    for name in LINES
}


# ============================================================
# 9. BLR RADIUS
# ============================================================

CFG.update({

    # Bentz radius-luminosity relation:
    # log10(R_BLR / light-day) = K + alpha * log10(L5100)

    "blr_K": -21.2,

    "blr_alpha": 0.518,

    # Reference continuum wavelength [Angstrom]
    "blr_lambda_A": 5100.0,

    # Radius prescription: "bentz" or "fixed"
    "blr_radius_mode": "bentz",

    # Fixed radius [cm], used only in fixed-radius mode
    "blr_fixed_radius": 1e17
})


# ============================================================
# 10. BLACK-HOLE MASS GRID
# ============================================================

# Preserve the original six logarithmic mass values.

LOGM_MIN = 8.0

LOGM_MAX = 9.2

N_MASS = 6

LOGM_GRID = np.linspace(
    LOGM_MIN,
    LOGM_MAX,
    N_MASS
)

# Black-hole masses in solar masses
MASS_GRID = 10**LOGM_GRID


# ============================================================
# 11. DIMENSIONLESS ACCRETION RATE GRID
# ============================================================

# Preserve the original six logarithmic accretion rates.

LOGMDOT_MIN = -3.0

LOGMDOT_MAX = -1.0

N_MDOT_ORIGINAL = 6

LOGMDOT_GRID_ORIGINAL = np.linspace(
    LOGMDOT_MIN,
    LOGMDOT_MAX,
    N_MDOT_ORIGINAL
)

# Add two new accretion rates close to the ADAF/SS transition.
#
# -2.01: ADAF regime
# -2.00: SS regime

LOGMDOT_GRID_NEW = np.array([
    -2.01,
    -2.00
])

# Combine the original and new accretion rate values.
# np.unique removes duplicates and sorts the grid.

LOGMDOT_GRID = np.unique(
    np.concatenate([
        LOGMDOT_GRID_ORIGINAL,
        LOGMDOT_GRID_NEW
    ])
)

# Total number of accretion rate values
N_MDOT = len(LOGMDOT_GRID)

# Dimensionless accretion rates
MDOT_GRID = 10**LOGMDOT_GRID