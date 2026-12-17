
from pathlib import Path
import tempfile
import os
import argparse
import hashlib
from multiprocessing import Pool
from functools import partial
import fcntl
import time
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import emcee
import corner
import re
import subprocess
import numpy as np
import pandas as pd
from scipy.optimize import root
from scipy.special import kv
from pathlib import Path

c = 2.99792458e10
G = 6.67430e-8
h = 6.62607015e-27
kB = 1.380649e-16
sigma_sb = 5.670374419e-5
Msun = 1.98847e33
RYD_ERG = 13.605693122994 * 1.602176634e-12

ROOT = Path.cwd()
CLOUDY_EXE = Path('/home/maddaba/c25.00/source/cloudy.exe')
OUTPUT_DIR = ROOT / 'MCMC_CLOUDY_runs_RMID17_Bentz_turb30_parallel'


# Parametri BLR fissi
LOG_N_H = 10.0
LOG_COLUMN = 23.0
COVERING_FACTOR = 0.1
APPLY_CF_TO_INTENSITY = False
TURBULENT_VELOCITY = 30.0

# Transizioni singole, eccetto i blend espliciti CIV e MgII.
# Le lunghezze sono in Angstrom, ricercate entro una tolleranza esplicita.
LINES = {
    'Halpha': ('H', 1, 6562.80),
    'Hbeta': ('H', 1, 4861.32),
    'Hdelta': ('H', 1, 4101.73),
    'CIII': ('C', 3, 1908.73),
    'CIV': ('Blnd', 0, 1549.0,),     ######################################################ERRORE 1549.0   ma in realtà era giusto e poi messo tolleranza a 0.001 --> mi da corretto ma luminosità viene 0
    'HeII4686': ('He', 2, 4685.68),  
    'HeII': ('He', 2, 1640.41),   ######################################################ERRORE 228.85  --> ok se messo a 228.855 e tolleranza 0.001
    'MgII': ('Blnd', 0, 2798.0),   ######################################################ERRORE 2798.0  --> ok se messo a 2798 e tolleranza 0.001
}
# I valori richiesti sono approssimati: NON selezionare un multipletto ambiguo    
TOLERANCE_A = {'Halpha':0.001, 'Hbeta': 0.001, 'Hdelta': 0.001,
               'CIII': 0.001, 'CIV': 0.001, 'HeII': 0.001, 'HeII4686': 0.001, 'MgII': 0.001}    

CFG = {
    'eta': 0.083, 'Nr': 80, 'Nnu_ss': 120,
    'nu_min_ss': 1e13, 'nu_max_ss': 1e17,
    'alfa': 0.3, 'rmin': 3.0, 'rmax': 1000.0,
    'delta': 0.0, 'beta_adaf': 0.5,
    'c1': 0.5, 'c3': 0.3, 'tnorm': 1.68e-10,
    'Nnu_adaf': 120, 'nu_min_adaf': 1e10, 'nu_max_adaf': 1e17,
    'root_y0': [0.5, 1.0, 0.99], 'root_tol': 1e-10,
    'logmdot_switch': -2.0,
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

def bessel_k(order, argument):
    """
    Compute the modified Bessel function of the second kind.

    Input:
        - order: order of the Bessel function
        - argument: value at which the function is evaluated

    Output:
        - value of the modified Bessel function
    """

    return kv(order, argument)

def adaf_thermal_function(theta_e):
    """
    Compute the ADAF thermal correction function.

    Input:
        - theta_e: dimensionless electron temperature

    Processing:
        - evaluate the Bessel function required by the ADAF model
        - check that the result is finite and physically valid
        - compute the thermal correction term

    Output:
        - thermal correction factor
    """

    bessel_value = bessel_k(2, 1.0 / theta_e)

    if not np.isfinite(bessel_value) or bessel_value <= 0:
        return np.nan

    return (
        (1.0 / bessel_value)
        * (2.0 + 2.0 * theta_e + 1.0 / theta_e)
        * np.exp(-1.0 / theta_e)
    )

def adaf_temperature_equations(
    variables,
    accretion_rate,
    black_hole_mass,
    beta,
    cfg
):
    """
    Define the nonlinear ADAF equations solved by the root finder.

    Input:
        - variables: numerical variables explored by the solver
        - accretion_rate: Eddington-scaled accretion rate
        - black_hole_mass: black-hole mass in solar masses
        - beta: gas-to-total pressure parameter
        - cfg: configuration dictionary

    Processing:
        - transform solver variables into physical quantities
        - compute heating and cooling terms
        - compute synchrotron, Compton, and bremsstrahlung contributions
        - return the residuals of the ADAF balance equations

    Output:
        - list of three residuals to be driven close to zero
    """

    # Reject invalid numerical inputs
    if not np.all(np.isfinite(variables)):
        return [1e99, 1e99, 1e99]

    # Reject non-physical model parameters
    if (
        accretion_rate <= 0
        or black_hole_mass <= 0
        or beta <= 0
        or beta >= 1
    ):
        return [1e99, 1e99, 1e99]

    # Avoid extreme solver excursions
    if np.any(np.abs(variables) > 1e3):
        return [1e99, 1e99, 1e99]

    alpha = cfg["alfa"]
    inner_radius = cfg["rmin"]
    outer_radius = cfg["rmax"]
    electron_heating_fraction = cfg["delta"]
    c1 = cfg["c1"]
    c3 = cfg["c3"]
    temperature_normalization = cfg["tnorm"]

    # Squared variables guarantee positive physical quantities
    advection_fraction = variables[2]**2
    synchrotron_parameter = 1e3 * variables[1]**2
    theta_e = variables[0]**2

    if (
        advection_fraction <= 0
        or synchrotron_parameter <= 0
        or theta_e <= 1e-12
    ):
        return [1e99, 1e99, 1e99]

    thermal_factor = adaf_thermal_function(theta_e)

    if not np.isfinite(thermal_factor):
        return [1e99, 1e99, 1e99]

    # ADAF scaling coefficients
    synchrotron_scale_1 = (
        1.42e9
        * alpha**(-0.5)
        * np.sqrt(1 - beta)
        * c1**(-0.5)
        * c3**0.5
    )

    synchrotron_scale_2 = (
        1.19e-13
        * synchrotron_parameter
    )

    # Ion heating term
    ion_heating = (
        1.2e4
        * thermal_factor
        * alpha**(-2)
        * c1**(-2)
        * c3
        * beta
        * black_hole_mass
        * accretion_rate**2
        / inner_radius
    )

    # Direct electron heating term
    electron_heating = (
        electron_heating_fraction
        * 9.39e4
        * ((1 - beta) / advection_fraction)
        * c3
        * black_hole_mass
        * accretion_rate
        / inner_radius
    )

    total_heating = ion_heating + electron_heating

    peak_synchrotron_frequency = (
        synchrotron_scale_1
        * synchrotron_scale_2
        * black_hole_mass**(-0.5)
        * accretion_rate**0.5
        * (theta_e / temperature_normalization)**2
        * inner_radius**(-5/4)
    )

    if (
        not np.isfinite(peak_synchrotron_frequency)
        or peak_synchrotron_frequency <= 0
    ):
        return [1e99, 1e99, 1e99]

    synchrotron_power = (
        53.0
        * (synchrotron_parameter / 1000.0)**3
        * (theta_e / (1e9 * temperature_normalization))**7
        * black_hole_mass**0.5
        * accretion_rate**1.5
    )

    compton_amplification = (
        1
        + 4 * theta_e
        + 16 * theta_e**2
    )

    optical_depth = (
        23.87
        * accretion_rate
    )

    if optical_depth <= 0 or compton_amplification <= 1:
        return [1e99, 1e99, 1e99]

    compton_slope = (
        -np.log(optical_depth)
        / np.log(compton_amplification)
    )

    try:
        compton_base = (
            6.2e7
            * (theta_e / (1e9 * temperature_normalization))
            / (peak_synchrotron_frequency * 1e-12)
        )

        if (
            compton_base <= 0
            or not np.isfinite(compton_base)
        ):
            return [1e99, 1e99, 1e99]

        compton_factor = (
            compton_base**(1 - compton_slope)
            - 1
        )

        compton_power = (
            (synchrotron_power / 0.71)
            / (1 - compton_slope)
            * compton_factor
        )

    except Exception:
        return [1e99, 1e99, 1e99]

    # Bremsstrahlung correction factor
    if theta_e < 1:
        bremsstrahlung_factor = (
            4
            * np.sqrt(2 * theta_e / np.pi**3)
            * (1 + 1.781 * theta_e**1.34)
        )

    else:
        bremsstrahlung_factor = (
            (9 * theta_e / (2 * np.pi))
            * (
                np.log(1.123 * theta_e + 0.48)
                + 1.5
            )
        )

    bremsstrahlung_power = (
        4.78
        * alpha**(-2)
        * c1**(-2)
        * np.log(outer_radius / inner_radius)
        * bremsstrahlung_factor
        * black_hole_mass
        * accretion_rate**2
    )

    # First residual: heating minus total cooling
    residual_energy = (
        total_heating
        - synchrotron_power
        - compton_power
        - bremsstrahlung_power
    )

    # Second residual: advected energy balance
    residual_advection = (
        (1 - advection_fraction)
        * 9.39e4
        * ((1 - beta) / advection_fraction)
        * c3
        * black_hole_mass
        * accretion_rate
        / inner_radius
        - total_heating
    )

    bessel_value = bessel_k(2, 1 / theta_e)
    logarithm_argument = theta_e**3 * bessel_value

    if (
        not np.isfinite(logarithm_argument)
        or logarithm_argument <= 0
    ):
        return [1e99, 1e99, 1e99]

    transformed_synchrotron_parameter = (
        synchrotron_parameter**(1/3)
    )

    # Third residual: synchrotron self-absorption condition
    residual_synchrotron = (
        transformed_synchrotron_parameter
        + 1.852 * np.log(transformed_synchrotron_parameter)
        - 10.36
        - 0.26 * np.log(black_hole_mass * accretion_rate)
        + 0.26 * np.log(logarithm_argument)
    )

    residuals = np.array(
        [
            residual_energy,
            residual_synchrotron,
            residual_advection
        ],
        dtype=float
    )

    if not np.all(np.isfinite(residuals)):
        return [1e99, 1e99, 1e99]

    return residuals.tolist()

def build_adaf_spectrum_from_solution(
    electron_temperature,
    advection_fraction,
    synchrotron_parameter,
    black_hole_mass,
    accretion_rate,
    beta,
    cfg
):
    """
    Compute the ADAF spectrum after the physical solution is found.

    Input:
        - electron_temperature: electron temperature parameter
        - advection_fraction: fraction of energy advected inward
        - synchrotron_parameter: synchrotron self-absorption parameter
        - black_hole_mass: black-hole mass in solar masses
        - accretion_rate: Eddington-scaled accretion rate
        - beta: gas-to-total pressure parameter
        - cfg: configuration dictionary

    Processing:
        - build the frequency grid
        - compute synchrotron emission
        - compute Comptonized synchrotron emission
        - compute bremsstrahlung emission
        - sum all components

    Output:
        - logarithmic frequency grid
        - logarithmic spectral energy distribution
    """

    alpha = cfg["alfa"]
    inner_radius = cfg["rmin"]
    outer_radius = cfg["rmax"]
    c1 = cfg["c1"]
    c3 = cfg["c3"]
    temperature_normalization = cfg["tnorm"]

    minimum_frequency = cfg["nu_min_adaf"]
    maximum_frequency = cfg["nu_max_adaf"]
    number_frequency_points = cfg["Nnu_adaf"]

    log_frequency_grid = np.linspace(
        np.log10(minimum_frequency),
        np.log10(maximum_frequency),
        number_frequency_points
    )

    frequency_grid = 10**log_frequency_grid

    theta_e = (
        temperature_normalization
        * electron_temperature
    )

    if electron_temperature <= 0 or theta_e <= 0:
        raise RuntimeError("Invalid ADAF temperature")

    synchrotron_scale_1 = (
        1.42e9
        * alpha**(-0.5)
        * np.sqrt(1 - beta)
        * c1**(-0.5)
        * c3**0.5
    )

    synchrotron_scale_2 = (
        1.19e-13
        * synchrotron_parameter
    )

    synchrotron_scale_3 = 1.05e-24

    compton_amplification = (
        1
        + 4 * theta_e
        + 16 * theta_e**2
    )

    optical_depth = (
        23.87
        * accretion_rate
    )

    if optical_depth <= 0 or compton_amplification <= 1:
        raise RuntimeError("Invalid ADAF Compton parameters")

    compton_slope = (
        -np.log(optical_depth)
        / np.log(compton_amplification)
    )

    log_peak_synchrotron_frequency = np.log10(
        synchrotron_scale_1
        * synchrotron_scale_2
        * black_hole_mass**(-0.5)
        * accretion_rate**0.5
        * electron_temperature**2
        * inner_radius**(-5/4)
    )

    log_maximum_compton_frequency = (
        np.log10(electron_temperature)
        + 10.796
    )

    log_synchrotron_peak_luminosity = (
        3 * np.log10(synchrotron_scale_1 * synchrotron_scale_2)
        + np.log10(synchrotron_scale_3)
        - (7/4) * np.log10(inner_radius)
        + np.log10(black_hole_mass**0.5 * accretion_rate**1.5)
        + 7 * np.log10(electron_temperature)
    )

    log_synchrotron_luminosity = np.zeros(
        number_frequency_points
    )

    log_compton_luminosity = np.zeros(
        number_frequency_points
    )

    log_bremsstrahlung_luminosity = np.zeros(
        number_frequency_points
    )

    if theta_e < 1:
        bremsstrahlung_factor = (
            4
            * np.sqrt(2 * theta_e / np.pi**3)
            * (1 + 1.781 * theta_e**1.34)
        )

    else:
        bremsstrahlung_factor = (
            (9 * theta_e / (2 * np.pi))
            * (
                np.log(1.123 * theta_e + 0.48)
                + 1.5
            )
        )

    for i in range(number_frequency_points):

        # Synchrotron component below the peak frequency
        if log_frequency_grid[i] < log_peak_synchrotron_frequency:

            log_synchrotron_luminosity[i] = (
                np.log10(synchrotron_scale_3)
                + (8/5) * np.log10(
                    synchrotron_scale_1
                    * synchrotron_scale_2
                )
                + np.log10(
                    black_hole_mass**(6/5)
                    * accretion_rate**(4/5)
                )
                + (21/5) * np.log10(electron_temperature)
                + (2/5) * log_frequency_grid[i]
            )

        # Comptonized synchrotron component above the peak
        if log_frequency_grid[i] > log_peak_synchrotron_frequency:

            compton_base = (
                log_synchrotron_peak_luminosity
                + (compton_slope - 1)
                * log_peak_synchrotron_frequency
                - compton_slope
                * log_frequency_grid[i]
            )

            compton_cutoff = (
                -(
                    10**(
                        log_frequency_grid[i]
                        - log_maximum_compton_frequency
                    )
                )
                / np.log(10)
            )

            log_compton_luminosity[i] = (
                compton_base
                + compton_cutoff
            )

        bremsstrahlung_base = (
            24.36
            - 2 * np.log10(alpha * c1)
            + np.log10(
                np.log(outer_radius / inner_radius)
                * bremsstrahlung_factor
            )
            - np.log10(electron_temperature)
            + np.log10(
                black_hole_mass
                * accretion_rate**2
            )
        )

        bremsstrahlung_cutoff = (
            -(
                4.8e-11
                * frequency_grid[i]
                / electron_temperature
            )
            / np.log(10)
        )

        log_bremsstrahlung_luminosity[i] = (
            bremsstrahlung_base
            + bremsstrahlung_cutoff
        )

    # Total ADAF emission from all components
    total_flux = (
        10**log_synchrotron_luminosity
        + 10**log_compton_luminosity
        + 10**log_bremsstrahlung_luminosity
    )

    if (
        not np.all(np.isfinite(total_flux))
        or np.any(total_flux < 0)
    ):
        raise RuntimeError("Invalid ADAF flux")

    log_spectral_energy_distribution = (
        log_frequency_grid
        + np.log10(total_flux)
    )

    return (
        log_frequency_grid,
        log_spectral_energy_distribution
    )

def compute_adaf_spectral_data(
    black_hole_mass,
    accretion_rate,
    beta,
    cfg,
    verbose=False
):
    """
    Solve the ADAF equations and build the corresponding spectrum.

    Input:
        - black_hole_mass: black-hole mass in solar masses
        - accretion_rate: Eddington-scaled accretion rate
        - beta: gas-to-total pressure parameter
        - cfg: configuration dictionary
        - verbose: if True, print the current model parameters

    Processing:
        - initialize the root solver
        - solve the ADAF nonlinear equations
        - recover the physical ADAF quantities
        - compute the spectral energy distribution
        - convert logarithmic quantities into physical luminosities

    Output:
        - frequency grid
        - monochromatic luminosity spectrum
        - spectral energy distribution
        - model information dictionary
    """

    if verbose:
        print(
            f"ADAF -> m={black_hole_mass:.3e}, "
            f"mdot={accretion_rate:.3e}, beta={beta}"
        )

    initial_solution = cfg["root_y0"]

    solution = root(
        adaf_temperature_equations,
        initial_solution,
        args=(
            accretion_rate,
            black_hole_mass,
            beta,
            cfg
        ),
        tol=cfg["root_tol"]
    )

    if not solution.success:
        raise RuntimeError(
            f"Root did not converge for "
            f"m={black_hole_mass:.3e}, "
            f"mdot={accretion_rate:.3e}"
        )

    solver_variables = solution.x

    theta_e = solver_variables[0]**2

    electron_temperature = (
        theta_e
        / cfg["tnorm"]
    )

    synchrotron_parameter = (
        1e3
        * solver_variables[1]**2
    )

    advection_fraction = (
        solver_variables[2]**2
    )

    (
        log_frequency_grid,
        log_spectral_energy_distribution
    ) = build_adaf_spectrum_from_solution(
        electron_temperature,
        advection_fraction,
        synchrotron_parameter,
        black_hole_mass,
        accretion_rate,
        beta,
        cfg
    )

    frequency_grid = 10**log_frequency_grid

    log_luminosity_spectrum = (
        log_spectral_energy_distribution
        - log_frequency_grid
    )

    luminosity_spectrum = (
        10**log_luminosity_spectrum          
    )

    spectral_energy_distribution = (
        frequency_grid
        * luminosity_spectrum
    )

    model_info = {

        "regime": "ADAF",

        "black_hole_mass":
            black_hole_mass,

        "accretion_rate":
            accretion_rate,

        "beta":
            beta,

        "electron_temperature":
            electron_temperature,

        "synchrotron_parameter":
            synchrotron_parameter,

        "advection_fraction":
            advection_fraction,

        "root_success":
            solution.success
    }

    return (
        frequency_grid,
        luminosity_spectrum,
        spectral_energy_distribution,
        model_info
    )

def build_adaf_spectrum(
    black_hole_mass_solar,
    eddington_accretion_rate,
    cfg
):
    """
    High-level wrapper for the ADAF spectrum.

    Input:
        - black_hole_mass_solar: black-hole mass in solar masses
        - eddington_accretion_rate: Eddington-scaled accretion rate
        - cfg: configuration dictionary

    Processing:
        - read the ADAF beta parameter from the configuration
        - solve the ADAF physical equations
        - remove invalid numerical values
        - sort the spectrum by increasing frequency

    Output:
        - cleaned frequency grid
        - cleaned luminosity spectrum
        - cleaned spectral energy distribution
        - ADAF model information
    """

    beta = cfg["beta_adaf"]

    (
        frequency_grid,
        luminosity_spectrum,
        spectral_energy_distribution,
        model_info
    ) = compute_adaf_spectral_data(
        black_hole_mass=black_hole_mass_solar,
        accretion_rate=eddington_accretion_rate,
        beta=beta,
        cfg=cfg,
        verbose=False
    )

    # Keep only finite and physically meaningful values
    valid_mask = (
        np.isfinite(frequency_grid)
        & np.isfinite(luminosity_spectrum)
        & np.isfinite(spectral_energy_distribution)
        & (frequency_grid > 0)
        & (luminosity_spectrum >= 0)
    )

    frequency_grid = frequency_grid[valid_mask]
    luminosity_spectrum = luminosity_spectrum[valid_mask]
    spectral_energy_distribution = (
        spectral_energy_distribution[valid_mask]
    )

    if len(frequency_grid) < 2:
        raise RuntimeError(
            "Invalid ADAF spectrum after filtering"
        )

    sorting_index = np.argsort(frequency_grid)

    return (
        frequency_grid[sorting_index],
        luminosity_spectrum[sorting_index],
        spectral_energy_distribution[sorting_index],
        model_info
    )

def build_unified_spectrum(
    log_black_hole_mass,
    log_accretion_rate,
    cfg
):
    """
    Build the continuum spectrum using either the ADAF or SS model.

    Input:
        - log_black_hole_mass: base-10 logarithm of black-hole mass
        - log_accretion_rate: base-10 logarithm of accretion rate
        - cfg: configuration dictionary

    Processing:
        - convert logarithmic parameters into physical values
        - compare the accretion rate with the regime threshold
        - use the ADAF spectrum at low accretion rate
        - use the SS spectrum at high accretion rate

    Output:
        - frequency grid
        - luminosity spectrum
        - spectral energy distribution
        - model information dictionary
    """

    black_hole_mass = 10**log_black_hole_mass
    accretion_rate = 10**log_accretion_rate

    # Select the accretion regime according to the accretion rate
    if log_accretion_rate < cfg["logmdot_switch"]:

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

    model_info["regime"] = regime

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
        r'^\s*([A-Za-z]{1,2})\s+(\d+)\s+(?:(.*?)\s+)?'
        r'(\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?[Amun])\s+'
        r'([+-]?\d+(?:\.\d*)?(?:[Ee][+-]?\d+)?)\s*$'
    )

    # Riconosce la voce autonoma Blnd 1549.00A e .....
    pat_blend = re.compile(
        r'^\s*Blnd\s+(1549\.00|2798\.00)A\s+'
        r'([+-]?\d+(?:\.\d*)?(?:[Ee][+-]?\d+)?)\s*$'
    )

    for raw in text.splitlines():

        # Prima cerca il blend CIV
        m_blend = pat_blend.match(raw)

        if m_blend:
            rows.append((
                'Blnd',
                0,
                float(m_blend.group(1)),
                float(m_blend.group(2)),
                'Blnd'
            ))
            continue

        # Poi legge le normali righe ioniche
        m = pat.match(raw)

        if not m:
            continue

        element, stage, descriptor, wave, intensity = m.groups()

        # Mantiene solo le righe senza descrittore
        if descriptor and descriptor.strip():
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






def find_column(df, possible_names, required=True):
    """
    Search for a column name among several allowed alternatives.

    Input:
        - df: input DataFrame
        - possible_names: list of candidate column names
        - required: if True, raise an error when no match is found

    Output:
        - name of the matching column
    """

    for name in possible_names:
        if name in df.columns:
            return name

    if required:
        raise ValueError(
            f"None of the following columns were found: {possible_names}"
        )

    return None


def extract_observed_lines(row, norm_columns, relative_error):
    """
    Extract all valid observed emission lines for one source.

    Input:
        - row: selected blazar entry
        - norm_columns: columns containing normalized line luminosities
        - relative_error: default fractional uncertainty

    Processing:
        - discard missing or non-physical measurements
        - convert normalized luminosities into physical units
        - recover measured uncertainties when available
        - otherwise assign a default relative uncertainty

    Output:
        - DataFrame containing observed line luminosities
    """

    results = []

    for column in norm_columns:

        value = row[column]

        # Ignore missing or non-positive measurements
        if pd.isna(value) or value <= 0:
            continue

        line_name = column.replace("_norm", "")
        uncertainty_column = f"{line_name}_norm_unc"

        # Convert luminosity to physical units
        line_luminosity = value * 1e42                    ##################################################################################################################################
        #line_luminosity = value   #per quelli di gaia, sorgenti di neutrini

        # Use measured uncertainty if available
        if (
            uncertainty_column in row.index
            and pd.notna(row[uncertainty_column])
            and row[uncertainty_column] > 0
        ):
            sigma_luminosity = row[uncertainty_column] * 1e42               ##################################################################################################################
            #sigma_luminosity = row[uncertainty_column] 

        # Otherwise adopt a fixed relative uncertainty
        else:
            sigma_luminosity = relative_error * line_luminosity

        results.append({
            "line_name": line_name,
            "norm_value": value,
            "L_line_obs": line_luminosity,
            "sigma_L": sigma_luminosity
        })

    return pd.DataFrame(results)



def log_gaussian_prior(value, mean, standard_deviation):
    """
    Compute the logarithm of a Gaussian prior probability.

    Input:
        - value: parameter value to be evaluated
        - mean: mean value of the Gaussian prior
        - standard_deviation: width of the Gaussian prior

    Processing:
        - measure the distance between the parameter value and the prior mean
        - normalize this distance by the prior standard deviation
        - compute the logarithm of the Gaussian probability density

    Output:
        - log-prior probability for the input value
    """

    return (
        -0.5
        * ((value - mean) / standard_deviation)**2
        - np.log(
            standard_deviation
            * np.sqrt(2 * np.pi)
        )
    )


def log_prior(parameter_vector, cfg):
    """
    Compute the total log-prior probability of the model parameters.

    Input:
        - parameter_vector: pair containing log black-hole mass
          and log accretion rate
        - cfg: configuration dictionary containing the prior parameters

    Processing:
        - extract log black-hole mass and log accretion rate
        - evaluate a Gaussian prior on each parameter
        - assume that the two priors are independent
        - sum the two log-prior probabilities

    Output:
        - total log-prior probability
    """

    (
        log_black_hole_mass,
        log_accretion_rate
    ) = parameter_vector

    # Gaussian prior on black-hole mass
    log_prior_mass = log_gaussian_prior(
        log_black_hole_mass,
        cfg["prior_logm_mu"],
        cfg["prior_logm_sigma"]
    )

    # Gaussian prior on accretion rate
    log_prior_accretion_rate = log_gaussian_prior(
        log_accretion_rate,
        cfg["prior_logmdot_mu"],
        cfg["prior_logmdot_sigma"]
    )

    # Since the priors are independent, their logarithms are summed
    return (
        log_prior_mass
        + log_prior_accretion_rate
    )


def classify_regime_from_samples(samples, cfg):
    """
    Classify each posterior sample as ADAF or SS.

    Input:
        - samples: flattened posterior samples
        - cfg: configuration dictionary containing the regime threshold

    Processing:
        - extract the sampled log accretion rates
        - compare each value with the ADAF/SS threshold
        - compute the posterior fraction of each regime

    Output:
        - regime label for each sample
        - posterior ADAF fraction
        - posterior SS fraction
    """

    log_accretion_rate = samples[:, 1]

    regimes = np.where(
        log_accretion_rate < cfg["logmdot_switch"],
        "ADAF",
        "SS"
    )

    fraction_adaf = np.mean(regimes == "ADAF")
    fraction_ss = np.mean(regimes == "SS")

    return (
        regimes,
        fraction_adaf,
        fraction_ss
    )


def summarize_posterior(samples, cfg):
    """
    Summarize the posterior distribution.

    Input:
        - samples: flattened posterior samples
        - cfg: configuration dictionary

    Processing:
        - extract sampled log black-hole mass
        - extract sampled log accretion rate
        - compute median values
        - compute 16th and 84th percentiles
        - convert logarithmic medians into physical values
        - determine the regime associated with the median accretion rate

    Output:
        - dictionary containing posterior summary statistics
    """

    log_black_hole_mass = samples[:, 0]
    log_accretion_rate = samples[:, 1]

    (
        regimes,
        fraction_adaf,
        fraction_ss
    ) = classify_regime_from_samples(
        samples,
        cfg
    )

    summary = {
        "log_black_hole_mass_median":
            np.median(log_black_hole_mass),

        "log_black_hole_mass_p16":
            np.percentile(log_black_hole_mass, 16),

        "log_black_hole_mass_p84":
            np.percentile(log_black_hole_mass, 84),

        "log_accretion_rate_median":
            np.median(log_accretion_rate),

        "log_accretion_rate_p16":
            np.percentile(log_accretion_rate, 16),

        "log_accretion_rate_p84":
            np.percentile(log_accretion_rate, 84),

        "fraction_adaf":
            fraction_adaf,

        "fraction_ss":
            fraction_ss
    }

    summary["black_hole_mass_median"] = (
        10**summary["log_black_hole_mass_median"]
    )

    summary["accretion_rate_median"] = (
        10**summary["log_accretion_rate_median"]
    )

    if (
        summary["log_accretion_rate_median"]
        < cfg["logmdot_switch"]
    ):
        summary["median_regime"] = "ADAF"

    else:
        summary["median_regime"] = "SS"

    return summary


def plot_emcee_trace(
    sampler,
    cfg,
    title=""
):
    """
    Plot the MCMC trace for each parameter.

    Input:
        - sampler: emcee sampler object
        - cfg: configuration dictionary
        - title: optional plot title

    Processing:
        - extract the full MCMC chain
        - plot walker evolution for log black-hole mass
        - plot walker evolution for log accretion rate
        - mark the burn-in region
        - mark the ADAF/SS transition threshold

    Output:
        - trace plot displayed on screen
    """

    chain = sampler.get_chain()

    (
        number_steps,
        number_walkers,
        number_dimensions
    ) = chain.shape

    figure, axes = plt.subplots(
        2,
        1,
        figsize=(10, 6),
        sharex=True
    )

    for i in range(number_walkers):

        axes[0].plot(
            chain[:, i, 0],
            alpha=0.35,
            lw=0.7
        )

        axes[1].plot(
            chain[:, i, 1],
            alpha=0.35,
            lw=0.7
        )

    axes[0].axvline(
        cfg["burn_in"],
        color="red",
        linestyle="--"
    )

    axes[1].axvline(
        cfg["burn_in"],
        color="red",
        linestyle="--"
    )

    axes[1].axhline(
        cfg["logmdot_switch"],
        color="blue",
        linestyle=":",
        label="ADAF/SS switch"
    )

    axes[0].set_ylabel("log10(m)")
    axes[1].set_ylabel("log10(mdot)")
    axes[1].set_xlabel("Step")
    axes[1].legend()

    figure.suptitle(title)

    plt.tight_layout()
    figure.savefig(
        OUTPUT_DIR / "trace_plot.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(figure)


def plot_emcee_corner(
    samples,
    cfg,
    title=""
):
    """
    Plot the posterior corner diagram.

    Input:
        - samples: flattened posterior samples
        - cfg: configuration dictionary
        - title: optional plot title

    Processing:
        - remove invalid samples
        - plot one-dimensional marginal distributions
        - plot two-dimensional parameter correlations
        - mark the ADAF/SS transition threshold

    Output:
        - corner plot displayed on screen
    """

    samples = np.asarray(samples)

    samples = samples[
        np.all(
            np.isfinite(samples),
            axis=1
        )
    ]

    if len(samples) == 0:

        print("Empty samples: skipping corner plot.")
        return

    figure = corner.corner(
        samples,
        labels=[
            "log10(m)",
            "log10(mdot)"
        ],
        quantiles=[
            0.16,
            0.50,
            0.84
        ],
        show_titles=True,
        title_kwargs={
            "fontsize": 12
        }
    )

    axes = np.array(
        figure.axes
    ).reshape((2, 2))

    axes[1, 0].axhline(
        cfg["logmdot_switch"],
        color="blue",
        linestyle=":"
    )

    axes[1, 1].axvline(
        cfg["logmdot_switch"],
        color="blue",
        linestyle=":"
    )

    figure.suptitle(
        title,
        y=1.02
    )

    figure.savefig(
        OUTPUT_DIR / "corner_plot.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(figure)


def print_mcmc_diagnostics(
    sampler,
    cfg
):
    """
    Print basic MCMC convergence diagnostics.

    Input:
        - sampler: emcee sampler object
        - cfg: configuration dictionary

    Processing:
        - compute the mean acceptance fraction
        - try to estimate the autocorrelation time
        - compare the total number of steps with the autocorrelation time

    Output:
        - diagnostic values printed on screen
    """

    acceptance_fraction = np.mean(
        sampler.acceptance_fraction
    )

    print(
        f"Mean acceptance fraction = "
        f"{acceptance_fraction:.3f}"
    )

    try:

        autocorrelation_time = (
            sampler.get_autocorr_time()
        )

        print(
            "Autocorrelation time:",
            autocorrelation_time
        )

        print(
            "Number of steps / autocorrelation time:",
            cfg["nsteps"] / autocorrelation_time
        )

    except Exception as error:

        print(
            "Autocorrelation time could not be estimated:"
        )

        print(error)




CFG.update({
    "file_linee": "Tab_nuova.csv",
    "label_target": "RMID_17",  
    "exclude_lines": [],
    "rel_err": 0.05,
    "luminosity_scale": 1e42,
    "prior_logm_mu": 8.6, "prior_logm_sigma": 0.6,
    "prior_logmdot_mu": -1.9, "prior_logmdot_sigma": 0.4,
    "guess_logm": np.log10(1e9),
    "guess_logmdot": np.log10(1e-2),
    "spread_logm": 0.15, "spread_logmdot": 0.15,
    "bounds_logm": (5., 12.), "bounds_logmdot": (-5., 0.),
    "nwalkers": 8, "nsteps": 30, "burn_in": 10, "thin": 1,
    "random_seed": 42,
    # Bentz et al. (2006)
    "bentz_K": -21.2,
    "bentz_alpha": 0.518,
    "iterate_command": "iterate to convergence max=10",
    "n_processes": 2, ###################################################################################
    "timeout_s": 1800,   #max simulaz singola: 30 minuti
    "heartbeat_s": 5,
})


def prepare_observations(cfg):
    df = pd.read_csv(cfg['file_linee'])
    col = find_column(df, ['label','file_name','name','nome','blazar'])
    match = df[df[col].astype(str).str.strip().str.casefold() == cfg['label_target'].strip().casefold()]
    if len(match) != 1:
        raise ValueError(f"Serve una label univoca: {cfg['label_target']}; trovate {len(match)}")
    obs = extract_observed_lines(match.iloc[0], [c for c in df if c.endswith('_norm')], cfg['rel_err'])
    if obs.empty:
        raise ValueError('Nessuna luminosita osservata')
    aliases = {'ha':'Halpha','hb':'Hbeta','hd':'Hdelta', **{k.lower():k for k in LINES}}
    canonical = lambda x: aliases.get(str(x).strip().lower(), str(x).strip())
    obs['line_name'] = obs.line_name.map(canonical)
    excluded = {canonical(x) for x in cfg['exclude_lines']}
    obs = obs[~obs.line_name.isin(excluded)].copy()
    unsupported = set(obs.line_name) - set(LINES)
    if unsupported:
        raise ValueError(f'Righe non supportate: {unsupported}; aggiungerle a exclude_lines oppure a LINES')
    if obs.empty or obs.line_name.duplicated().any():
        raise ValueError('Righe assenti o duplicate')
    obs[['L_line_obs','sigma_L']] *= cfg['luminosity_scale']/1e42
    if not np.isfinite(obs[['L_line_obs','sigma_L']]).all().all() or (obs.sigma_L <= 0).any():
        raise ValueError('Dati osservativi non validi')
    expected = {'Halpha', 'Hbeta', 'MgII', 'HeII4686'}
    if set(obs.line_name) != expected:
        raise ValueError(f'Expected four observed lines {expected}; found {set(obs.line_name)}. Check Tab_nuova.csv.')
    return obs.reset_index(drop=True)


def compute_bentz_radius(nu, lnu, cfg):
    """Return L_5100 [erg/s] and R_BLR [cm] from Bentz et al. (2006).

    Linear interpolation of L_nu at the rest-frame frequency of 5100 A.
    log10(R_BLR / light-day) = K + alpha * log10(L_5100 / (erg/s)).
    """
    nu = np.asarray(nu, dtype=float)
    lnu = np.asarray(lnu, dtype=float)
    good = np.isfinite(nu) & np.isfinite(lnu) & (nu > 0) & (lnu > 0)
    nu, lnu = nu[good], lnu[good]
    order = np.argsort(nu)
    nu, lnu = nu[order], lnu[order]
    nu_5100 = c / (5100.0 * 1e-8)
    if len(nu) < 2 or np.any(np.diff(nu) <= 0):
        raise ValueError('SED non valida per interpolazione a 5100 A')
    if not nu[0] <= nu_5100 <= nu[-1]:
        raise ValueError('5100 A fuori dalla griglia spettrale')
    lnu_5100 = np.interp(nu_5100, nu, lnu)
    L_5100 = float(nu_5100 * lnu_5100)
    if not np.isfinite(L_5100) or L_5100 <= 0:
        raise ValueError('L_5100 non valida')
    log_r_ld = cfg['bentz_K'] + cfg['bentz_alpha'] * np.log10(L_5100)
    radius = float(10.**log_r_ld * c * 86400.)
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError('R_BLR Bentz non valido')
    return L_5100, radius


# Monitoring only: no changes to the physical model or posterior.
START_TIME = time.monotonic()
PHASE = "START"
N_MODEL = 0
N_CLOUDY = 0
N_POSTERIOR = 0


def progress(message):
    elapsed = time.monotonic() - START_TIME
    print(f"[{time.strftime('%H:%M:%S')} | +{elapsed:.1f}s | PID={os.getpid()} | {PHASE}] {message}", flush=True)


def run_cloudy_monitored(directory, cfg):
    global N_CLOUDY
    N_CLOUDY += 1
    start = time.monotonic()
    progress(f"CLOUDY #{N_CLOUDY}: avvio (timeout {cfg['timeout_s']} s)")
    with subprocess.Popen([str(CLOUDY_EXE), '-r', 'model'], cwd=directory,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as proc:
        try:
            while True:
                remaining = cfg['timeout_s'] - (time.monotonic() - start)
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(proc.args, cfg['timeout_s'])
                try:
                    stdout, stderr = proc.communicate(timeout=min(cfg['heartbeat_s'], remaining))
                    break
                except subprocess.TimeoutExpired:
                    #out = directory / 'model.out'
                    #size = out.stat().st_size if out.exists() else 0
                    #progress(f"CLOUDY #{N_CLOUDY} ancora in esecuzione: {time.monotonic()-start:.1f} s; model.out: {size} byte")
                    pass
        except BaseException:
            proc.kill()
            proc.communicate()
            progress(f"CLOUDY #{N_CLOUDY}: interrotto")
            raise
        result = subprocess.CompletedProcess(proc.args, proc.returncode, stdout, stderr)
    progress(f"CLOUDY #{N_CLOUDY}: processo terminato in {time.monotonic()-start:.1f} s; codice={result.returncode}")
    return result


def predict_lines_from_cloudy(theta, names, cfg, keep=False):
    global N_MODEL
    N_MODEL += 1
    progress(f"Modello #{N_MODEL}: logM={theta[0]:.5f}, logmdot={theta[1]:.5f}")
    progress("Calcolo spettro " + ("ADAF" if theta[1] < cfg['logmdot_switch'] else "SS"))
    logm, logmdot = theta
    mass, mdot = 10.**logm, 10.**logmdot
    nu, lnu, _, info = build_unified_spectrum(logm, logmdot, cfg)
    with tempfile.TemporaryDirectory(prefix='cloudy_', dir=OUTPUT_DIR) as tmp:
        directory = Path(tmp)
        progress("Spettro calcolato: scrittura SED e raggio Bentz")
        lint = save_sed(nu, lnu, directory/'model.sed')
        L_5100, radius = compute_bentz_radius(nu, lnu, cfg)
        print(f'{info["regime"]}: M={mass:.3e}, mdot={mdot:.3e}, '
              f'L_5100={L_5100:.6e} erg/s, R_BLR={radius:.6e} cm', flush=True)
        logr = float(f'{np.log10(radius):.12f}')
        commands = ['title MCMC CLOUDY', 'table SED "model.sed"',
                    f'luminosity total {np.log10(lint):.9f}', f'radius {logr:.12f}',
                    f'hden {LOG_N_H:.4f}', f'stop column density {LOG_COLUMN:.4f}',
                    f'covering factor {COVERING_FACTOR:.6f}',
                    f'turbulence {TURBULENT_VELOCITY:.4f}', cfg['iterate_command'],
                    'save last lines intensity "model.int" emergent column all',
                    'save last lines labels "model.labels"', 'database print', 'print citation']
        (directory/'model.in').write_text('\n'.join(commands)+'\n')
        run = run_cloudy_monitored(directory, cfg)
        out = directory/'model.out'
        text = out.read_text(errors='replace') if out.exists() else ''
        if run.returncode or 'Cloudy exited OK' not in text:
            raise RuntimeError('CLOUDY failed: '+run.stderr[-1000:]+text[-2000:])
        if any(marker in text.lower() for marker in ('another iteration is needed', 'iterate to convergence did not converge')):
            raise RuntimeError('CLOUDY non convergente: aumentare iterate_command')
        progress('CLOUDY convergente: lettura model.int')
        df = parse_intensita_cloudy(directory/'model.int')
        area = 4*np.pi*(10.**logr)**2
        scale = COVERING_FACTOR if APPLY_CF_TO_INTENSITY else 1.
        values = np.array([extract_line(df, n, LINES[n])*area*scale for n in names])
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError('Luminosita CLOUDY non valide')
        meta = dict(MASS=mass, MDOT=mdot, L_5100=L_5100, L_SED=lint,
                    R_BLR=10.**logr, regime=info['regime'],
                    bentz_K=cfg['bentz_K'], bentz_alpha=cfg['bentz_alpha'])
        if keep:
            import shutil
            dest = Path(tempfile.mkdtemp(prefix='best_', dir=OUTPUT_DIR))
            shutil.copytree(directory, dest, dirs_exist_ok=True)
            (dest/'parameters.json').write_text(json.dumps(meta, indent=2))
        for name, value in zip(names, values):
            progress(f"{name}: L_mod={value:.6e} erg/s")
        progress(f"Modello #{N_MODEL} completato")
        return values, meta


def log_posterior(theta, obs, cfg):
    global N_POSTERIOR
    N_POSTERIOR += 1
    progress(f"Valutazione posterior #{N_POSTERIOR}")
    if not all(lo <= x <= hi for x,(lo,hi) in zip(theta,[cfg['bounds_logm'],cfg['bounds_logmdot']])):
        progress("Proposta fuori bounds: rifiutata")
        return -np.inf
    prior = log_prior(theta, cfg)
    if not np.isfinite(prior):
        return -np.inf
    
    try:
        model, _ = predict_lines_from_cloudy(
            theta, obs.line_name.tolist(), cfg
        )

    except (RuntimeError, subprocess.TimeoutExpired) as exc:

        error_message = str(exc)

        logM, logmdot = theta

        # 1. ADAF root not converged
        if error_message.startswith("Root did not converge"):

            tag = "ADAF ROOT NON CONVERGENTE"
            reason = "ADAF root convergence failure"

        # 2. CLOUDY global iterations not converged
        elif error_message.startswith("CLOUDY non convergente"):

            tag = "CLOUDY NON CONVERGENTE"
            reason = "Global iteration convergence failure"

        # 3. CLOUDY internal ionization solver failure
        elif (
            error_message.startswith("CLOUDY failed")
            and "nPres2Ioniz exceeds limPres2Ioniz" in error_message
        ):

            tag = "CLOUDY NON CONVERGENTE"
            reason = "Internal ionization solver limit exceeded"

        # 4. Energy conservation failure
        elif (
            error_message.startswith("CLOUDY failed")
            and "did not conserve energy" in error_message.lower()
        ):
            tag = "CLOUDY ENERGY FAILURE"
            reason = "Energy conservation failure"

        # 5. CLOUDY timeout
        elif isinstance(exc, subprocess.TimeoutExpired):

            tag = "CLOUDY TIMEOUT"
            reason = "Maximum execution time exceeded"

        # 6. Other CLOUDY execution failures
        elif error_message.startswith("CLOUDY failed"):

            tag = "CLOUDY FAILED"
            reason = "Other CLOUDY execution failure"

        # Unexpected programming errors
        else:
            raise

        # Print warning
        print(
            f"[{tag}] "
            f"logM={logM:.5f}; "
            f"logmdot={logmdot:.5f}; "
            f"M={10**logM:.4e} Msun; "
            f"mdot={10**logmdot:.4e}; "
            f"Motivo: {reason}. "
            "Proposta rifiutata. MCMC continua.",
            flush=True
        )

        # Save failed parameter combinations
        with (OUTPUT_DIR / f"convergence_failures_{os.getpid()}.log").open("a") as f:

            f.write(
                f"{tag}; "
                f"logM={logM:.10f}; "
                f"logmdot={logmdot:.10f}; "
                f"M={10**logM:.6e}; "
                f"mdot={10**logmdot:.6e}; "
                f"reason={reason}\n"
            )

        # Reject proposal without stopping MCMC
        return -np.inf

        
    sigma = obs.sigma_L.to_numpy()
    residual = (obs.L_line_obs.to_numpy()-model)/sigma
    posterior = prior - .5*np.sum(residual**2 + 2*np.log(sigma)+np.log(2*np.pi))
    progress(f"chi2={np.sum(residual**2):.5g}; log_prior={prior:.5g}; log_posterior={posterior:.5g}")
    return posterior


def run_signature(cfg, obs):
    # Exclude execution-only settings; preserve the target distribution.
    settings = {k: v for k, v in cfg.items()
                if k not in ('n_processes', 'nsteps', 'burn_in', 'thin', 'heartbeat_s')}
    return dict(settings=settings, observations=obs.to_dict('records'),
                density=LOG_N_H, column=LOG_COLUMN, covering=COVERING_FACTOR,
                apply_cf=APPLY_CF_TO_INTENSITY, turbulence=TURBULENT_VELOCITY,
                lines=LINES, tolerances=TOLERANCE_A,
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def main(cfg=CFG, resume=False, adopt_legacy=False):
    global START_TIME, PHASE, N_MODEL, N_CLOUDY, N_POSTERIOR
    START_TIME = time.monotonic()
    N_MODEL = N_CLOUDY = N_POSTERIOR = 0
    PHASE = "PREPARAZIONE"
    if not CLOUDY_EXE.is_file():
        raise FileNotFoundError(CLOUDY_EXE)
    if cfg['nwalkers'] < 4 or cfg['nwalkers'] % 2 or cfg['n_processes'] < 1:
        raise ValueError('Use an even number of walkers >= 4 and at least one process')
    if not 0 <= cfg['burn_in'] < cfg['nsteps'] or cfg['thin'] < 1:
        raise ValueError('Invalid burn-in or thinning')
    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
    # Lock held by the parent for the entire fit. Legacy scripts do not honor it.
    with (OUTPUT_DIR/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run_fit(cfg, resume, adopt_legacy)


def run_fit(cfg, resume, adopt_legacy):
    global PHASE
    obs = prepare_observations(cfg)
    print(obs.to_string(index=False), flush=True)
    chain = OUTPUT_DIR/'chain.h5'
    manifest = OUTPUT_DIR/'run_signature.json'
    signature = json.loads(json.dumps(run_signature(cfg, obs), sort_keys=True))
    backend = emcee.backends.HDFBackend(str(chain))
    nproc = min(cfg['n_processes'], cfg['nwalkers']//2)
    progress(f"Sorgente: {cfg['label_target']}; walkers={cfg['nwalkers']}; steps={cfg['nsteps']}; processi={nproc}")
    if resume:
        if not chain.is_file() or not backend.initialized:
            raise ValueError('No initialized checkpoint')
        if backend.shape != (cfg['nwalkers'], 2) or backend.iteration < 1:
            raise ValueError('Incompatible or empty checkpoint')
        if manifest.exists():
            if json.loads(manifest.read_text()) != signature:
                raise ValueError('Checkpoint signature mismatch')
        elif not adopt_legacy:
            raise ValueError('Legacy checkpoint: verify physics and observations, then use --adopt-legacy with --resume')
        else:
            progress('WARNING: legacy checkpoint provenance manually attested; not independently verified')
            manifest.write_text(json.dumps(signature, indent=2))
        initial_state = backend.get_last_sample()
        completed = backend.iteration
        if completed > cfg['nsteps']:
            raise ValueError('Checkpoint already exceeds requested total steps')
        progress(f'Ripresa da step {completed}/{cfg["nsteps"]}')
    else:
        if chain.exists() or manifest.exists():
            raise FileExistsError('Existing run: use --resume or choose a new output directory')
        center = [cfg['guess_logm'], cfg['guess_logmdot']]
        PHASE = 'TEST INIZIALE'
        print('Test iniziale CLOUDY:', predict_lines_from_cloudy(center, obs.line_name.tolist(), cfg, keep=True))
        rng = np.random.default_rng(cfg['random_seed'])
        np.random.seed(cfg['random_seed'])
        PHASE = 'INIZIALIZZAZIONE'
        positions, log_probs = [], []
        evaluate = partial(log_posterior, obs=obs, cfg=cfg)
        with Pool(processes=nproc) as pool:
            attempts = 0
            while len(positions) < cfg['nwalkers'] and attempts < 1000:
                count = min(cfg['nwalkers']-len(positions), 1000-attempts)
                candidates = rng.normal(center, [cfg['spread_logm'], cfg['spread_logmdot']], size=(count, 2))
                for theta, lp in zip(candidates, pool.map(evaluate, candidates)):
                    if np.isfinite(lp):
                        positions.append(theta)
                        log_probs.append(lp)
                attempts += count
                progress(f'Walkers validi {len(positions)}/{cfg["nwalkers"]}')
        if len(positions) != cfg['nwalkers']:
            raise RuntimeError('Impossibile inizializzare walkers validi')
        initial_state = emcee.State(np.asarray(positions), log_prob=np.asarray(log_probs))
        backend.reset(cfg['nwalkers'], 2)
        manifest.write_text(json.dumps(signature, indent=2))
        completed = 0
    PHASE = 'MCMC'
    with Pool(processes=nproc) as pool:
        sampler = emcee.EnsembleSampler(cfg['nwalkers'], 2, log_posterior,
                                        args=(obs,cfg), backend=backend, pool=pool)
        remaining = cfg['nsteps'] - completed
        if remaining:
            for step, state in enumerate(sampler.sample(initial_state, iterations=remaining, progress=False), completed+1):
                progress(f"STEP {step}/{cfg['nsteps']} completato ({100*step/cfg['nsteps']:.1f}%); "
                         f"acceptance media={np.mean(sampler.acceptance_fraction):.3f}")
    sampler.pool = None
    PHASE = 'POSTERIOR'
    progress("Campionamento completato: estrazione posterior")
    samples = sampler.get_chain(discard=cfg['burn_in'],thin=cfg['thin'],flat=True)
    lp = sampler.get_log_prob(discard=cfg['burn_in'],thin=cfg['thin'],flat=True)
    valid = np.isfinite(lp) & np.isfinite(samples).all(axis=1)
    samples, lp = samples[valid], lp[valid]
    if not len(samples):
        raise ValueError("No valid posterior samples after burn-in")
    summary = summarize_posterior(samples,cfg)
    print(summary)
    pd.DataFrame(samples,columns=['logM','logmdot']).assign(log_posterior=lp).to_csv(OUTPUT_DIR/'posterior.csv',index=False)
    (OUTPUT_DIR/'summary.json').write_text(json.dumps(summary,indent=2))
    for label,theta in [('median',np.median(samples,axis=0)),('MAP_sample',samples[np.argmax(lp)])]:
        PHASE = f"VERIFICA {label}"
        model,meta = predict_lines_from_cloudy(theta,obs.line_name.tolist(),cfg,keep=True)
        check = obs.assign(L_line_mod=model)
        check['residual_sigma'] = (check.L_line_obs-model)/check.sigma_L
        check['chi2_line'] = check.residual_sigma**2
        check.to_csv(OUTPUT_DIR/f'comparison_{label}.csv',index=False)
        print(label,meta,'chi2=',check.chi2_line.sum())
        print(check.to_string(index=False))
    PHASE = "RISULTATI"
    progress(f"File salvati in {OUTPUT_DIR}; contatori del solo processo principale: modelli={N_MODEL}; CLOUDY={N_CLOUDY}; posterior={N_POSTERIOR}")
    print_mcmc_diagnostics(sampler,cfg)
    progress("Visualizzazione trace plot e corner plot (chiudere le finestre per proseguire)")
    plot_emcee_trace(sampler,cfg,title=cfg['label_target'])
    plot_emcee_corner(samples,cfg,title=cfg['label_target'])
    return dict(sampler=sampler,flat_samples=samples,summary=summary,df_observed=obs)

if __name__ == '__main__':
    try:
        parser = argparse.ArgumentParser()
        parser.add_argument('--processes', type=int, default=CFG['n_processes'])
        parser.add_argument('--steps', type=int, default=CFG['nsteps'], help='Total steps including checkpoint')
        parser.add_argument('--output', type=Path, default=OUTPUT_DIR)
        parser.add_argument('--check-only', action='store_true', help='Validate observations without running CLOUDY')
        parser.add_argument('--resume', action='store_true')
        parser.add_argument('--adopt-legacy', action='store_true')
        args = parser.parse_args()
        if args.adopt_legacy and not args.resume:
            parser.error('--adopt-legacy requires --resume')
        OUTPUT_DIR = args.output.resolve()
        CFG.update(n_processes=args.processes, nsteps=args.steps)
        if args.check_only:
            print(prepare_observations(CFG).to_string(index=False))
            print('CHECK ONLY: no CLOUDY simulations executed.')
        else:
            fit_results = main(resume=args.resume, adopt_legacy=args.adopt_legacy)
        progress('FINE PROGRAMMA')
    except BaseException as exc:
        progress(f'PROGRAMMA INTERROTTO: {type(exc).__name__}: {exc}')
        raise
