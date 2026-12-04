"""
MAIN A - Unified accretion spectrum

Select the appropriate accretion regime (SS or ADAF) according to the dimensionless accretion rate and compute the corresponding
spectral energy distribution.
"""

import numpy as np
from SS import build_ss_spectrum
from ADAF import build_adaf_spectrum


def build_unified_spectrum(
    log_black_hole_mass,
    log_accretion_rate,
    cfg
):
    """
    Build the accretion spectrum using either the
    Shakura-Sunyaev or ADAF model.

    Input:
        - log_black_hole_mass:
          base-10 logarithm of black-hole mass in solar masses

        - log_accretion_rate:
          base-10 logarithm of dimensionless accretion rate

        - cfg:
          configuration dictionary containing physical
          and numerical parameters

    Processing:
        - validate input parameters
        - convert logarithmic parameters into linear values
        - select the accretion regime
        - compute the corresponding accretion spectrum

    Output:
        - frequency_grid [Hz]
        - luminosity_spectrum [erg/s/Hz]
        - spectral_energy_distribution [erg/s]
        - model_info: dictionary of physical parameters
    """

    # ========================================================
    # 1. INPUT PARAMETERS
    # ========================================================

    if not np.isfinite(log_black_hole_mass):
        raise ValueError("Invalid logarithmic black-hole mass")

    if not np.isfinite(log_accretion_rate):
        raise ValueError("Invalid logarithmic accretion rate")

    # Convert logarithmic parameters into linear values
    black_hole_mass = 10.0**log_black_hole_mass

    accretion_rate = 10.0**log_accretion_rate

    # Read the transition threshold from config
    logmdot_switch = cfg["logmdot_switch"]


    # ========================================================
    # 2. SELECT THE ACCRETION REGIME
    # ========================================================

    if log_accretion_rate < logmdot_switch:

        # ADAF regime

        (
            frequency_grid,
            luminosity_spectrum,
            spectral_energy_distribution,
            model_info
        ) = build_adaf_spectrum(
            black_hole_mass_solar=black_hole_mass,
            eddington_accretion_rate=accretion_rate,
            cfg=cfg
        )

        regime = "ADAF"

    else:

        # Shakura-Sunyaev regime

        (
            frequency_grid,
            luminosity_spectrum,
            spectral_energy_distribution,
            model_info
        ) = build_ss_spectrum(
            black_hole_mass_solar=black_hole_mass,
            eddington_accretion_rate=accretion_rate,
            cfg=cfg
        )

        regime = "SS"


    # ========================================================
    # 3. MODEL INFORMATION
    # ========================================================

    model_info["regime"] = regime

    model_info["log_black_hole_mass"] = log_black_hole_mass

    model_info["log_accretion_rate"] = log_accretion_rate


    # ========================================================
    # 4. OUTPUT
    # ========================================================

    return (
        frequency_grid,
        luminosity_spectrum,
        spectral_energy_distribution,
        model_info
    )
