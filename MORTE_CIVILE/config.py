from pathlib import Path
import numpy as np


# ============================================================
# 1. PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent

CLOUDY_EXE = Path("/home/maddaba/c25.00/source/cloudy.exe")

GRID_DIR = ROOT / "Grid"

GRID_FILE = GRID_DIR / "grid_cloudy.fits"


# ============================================================
# 2. PHYSICAL CONSTANTS (CGS units)
# ============================================================

c = 2.99792458e10
G = 6.67430e-8
h = 6.62607015e-27
kB = 1.380649e-16
sigma_sb = 5.670374419e-5
Msun = 1.98847e33

# Energy of one Rydberg in erg
RYD_ERG = 13.605693122994 * 1.602176634e-12


# ============================================================
# 3. SHAKURA-SUNYAEV ACCRETION DISK PARAMETERS
# ============================================================

CFG = {

    "eta": 0.083,

    "Nr": 80,

    "Nnu_ss": 120,
    "nu_min_ss": 1e13,
    "nu_max_ss": 1e17,
}


# ============================================================
# 4. ADAF PARAMETERS
# ============================================================

CFG.update({

    "alfa": 0.3,
    "rmin": 3.0,
    "rmax": 1000.0,

    "delta": 0.0,
    "beta_adaf": 0.5,

    "c1": 0.5,
    "c3": 0.3,
    "tnorm": 1.68e-10,

    "Nnu_adaf": 120,
    "nu_min_adaf": 1e10,
    "nu_max_adaf": 1e17,

    # Parameters of the nonlinear root solver
    "root_y0": [0.5, 1.0, 0.99],
    "root_tol": 1e-10,
})


# ============================================================
# 5. ACCRETION REGIME TRANSITION
# ============================================================

CFG["logmdot_switch"] = -2.0


# ============================================================
# 6. CLOUDY PARAMETERS
# ============================================================

LOG_N_H = 10.0

LOG_COLUMN = 23.0

COVERING_FACTOR = 0.1

APPLY_CF_TO_INTENSITY = False

CFG.update({

    "iterate_command": "iterate to convergence",

    "require_convergence": False,

    "timeout_s": 1800,
})


# ============================================================
# 7. EMISSION LINES
# ============================================================

# Each line is identified by:
# (element, ionization stage, wavelength in Angstrom)

LINES = {

    "Halpha": ("H", 1, 6562.80),

    "Hbeta": ("H", 1, 4861.32),

    "Hdelta": ("H", 1, 4101.73),

    "CIII": ("C", 3, 1908.73),

    "CIV": ("Blnd", 0, 1549.0),

    "HeII": ("He", 2, 1640.41),

    "MgII": ("Blnd", 0, 2798.0),
}


# Wavelength tolerance in Angstrom

TOLERANCE_A = {

    "Halpha": 0.001,
    "Hbeta": 0.001,
    "Hdelta": 0.001,
    "CIII": 0.001,
    "CIV": 0.001,
    "HeII": 0.001,
    "MgII": 0.001,
}


# ============================================================
# 8. BLR RADIUS-LUMINOSITY RELATION
# ============================================================

CFG.update({

    "blr_K": -21.2,

    "blr_alpha": 0.518,

    "blr_lambda_A": 5100.0,

    # BLR radius prescription: "fixed" or "bentz"
    "blr_radius_mode": "bentz",

    # Fixed BLR radius [cm]
    "blr_fixed_radius": 1e17,

})


# ============================================================
# 9. BLACK-HOLE MASS AND ACCRETION RATE GRID
# ============================================================

# Black-hole mass grid in logarithmic scale

LOGM_MIN = 8.0
LOGM_MAX = 9.2
N_MASS = 6

LOGM_GRID = np.linspace(
    LOGM_MIN,
    LOGM_MAX,
    N_MASS
)


# Accretion rate grid in logarithmic scale

LOGMDOT_MIN = -3.0
LOGMDOT_MAX = -1.0
N_MDOT = 6

LOGMDOT_GRID = np.linspace(
    LOGMDOT_MIN,
    LOGMDOT_MAX,
    N_MDOT
)


# Convert logarithmic grids into physical values

MASS_GRID = 10**LOGM_GRID

MDOT_GRID = 10**LOGMDOT_GRID
