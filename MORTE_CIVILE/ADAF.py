"""
MAIN A - Advection-dominated accretion flow model

Compute the spectral energy distribution of a radiatively inefficient accretion flow, including synchrotron emission,
Compton scattering and bremsstrahlung emission.
"""




import numpy as np
from scipy.optimize import root
from scipy.special import kv


# ============================================================
# 1. BESSEL FUNCTION
# ============================================================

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


# ============================================================
# 2. ADAF THERMAL CORRECTION
# ============================================================

def adaf_thermal_function(theta_e):
    """
    Compute the ADAF thermal correction function.

    Input:
        - theta_e: dimensionless electron temperature

    Processing:
        - evaluate the modified Bessel function
        - check its numerical validity
        - compute the thermal correction factor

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


# ============================================================
# 3. ADAF NONLINEAR EQUATIONS
# ============================================================

def adaf_temperature_equations(
    variables,
    accretion_rate,
    black_hole_mass,
    beta,
    cfg
):
    """
    Define the nonlinear equations of the ADAF model.

    Input:
        - variables: variables explored by the root solver
        - accretion_rate: dimensionless accretion rate
        - black_hole_mass: black-hole mass in solar masses
        - beta: gas-to-total pressure parameter
        - cfg: configuration dictionary

    Processing:
        - recover physical quantities from solver variables
        - compute heating and cooling processes
        - evaluate the energy balance equations
        - evaluate the synchrotron self-absorption condition

    Output:
        - three residuals to be minimized by the root solver
    """

    # Reject invalid numerical inputs
    if not np.all(np.isfinite(variables)):
        return [1e99, 1e99, 1e99]

    if (
        accretion_rate <= 0
        or black_hole_mass <= 0
        or beta <= 0
        or beta >= 1
    ):
        return [1e99, 1e99, 1e99]

    if np.any(np.abs(variables) > 1e3):
        return [1e99, 1e99, 1e99]


    # --------------------------------------------------------
    # Physical parameters
    # --------------------------------------------------------

    alpha = cfg["alfa"]

    inner_radius = cfg["rmin"]
    outer_radius = cfg["rmax"]

    electron_heating_fraction = cfg["delta"]

    c1 = cfg["c1"]
    c3 = cfg["c3"]

    temperature_normalization = cfg["tnorm"]


    # --------------------------------------------------------
    # Recover physical quantities
    # --------------------------------------------------------

    # Squared variables guarantee positive quantities
    theta_e = variables[0]**2

    synchrotron_parameter = 1e3 * variables[1]**2

    advection_fraction = variables[2]**2

    if (
        theta_e <= 1e-12
        or synchrotron_parameter <= 0
        or advection_fraction <= 0
    ):
        return [1e99, 1e99, 1e99]


    # --------------------------------------------------------
    # Thermal correction
    # --------------------------------------------------------

    thermal_factor = adaf_thermal_function(theta_e)

    if not np.isfinite(thermal_factor):
        return [1e99, 1e99, 1e99]


    # --------------------------------------------------------
    # Synchrotron scaling coefficients
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # Heating processes
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # Synchrotron emission
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # Compton emission
    # --------------------------------------------------------

    compton_amplification = (
        1
        + 4 * theta_e
        + 16 * theta_e**2
    )

    optical_depth = (
        23.87 * accretion_rate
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


    # --------------------------------------------------------
    # Bremsstrahlung emission
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # First equation: energy balance
    # --------------------------------------------------------

    residual_energy = (
        total_heating
        - synchrotron_power
        - compton_power
        - bremsstrahlung_power
    )


    # --------------------------------------------------------
    # Second equation: advected energy balance
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # Third equation: synchrotron self-absorption
    # --------------------------------------------------------

    bessel_value = bessel_k(2, 1 / theta_e)

    logarithm_argument = (
        theta_e**3 * bessel_value
    )

    if (
        not np.isfinite(logarithm_argument)
        or logarithm_argument <= 0
    ):
        return [1e99, 1e99, 1e99]

    transformed_synchrotron_parameter = (
        synchrotron_parameter**(1/3)
    )

    residual_synchrotron = (
        transformed_synchrotron_parameter
        + 1.852 * np.log(transformed_synchrotron_parameter)
        - 10.36
        - 0.26 * np.log(black_hole_mass * accretion_rate)
        + 0.26 * np.log(logarithm_argument)
    )


    # --------------------------------------------------------
    # Return the residuals
    # --------------------------------------------------------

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


# ============================================================
# 4. BUILD THE ADAF SPECTRUM
# ============================================================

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
    Compute the ADAF spectrum from the physical solution.

    Input:
        - electron_temperature [K]
        - advection_fraction: fraction of advected energy
        - synchrotron_parameter
        - black_hole_mass: black-hole mass in solar masses
        - accretion_rate: dimensionless accretion rate
        - beta: gas-to-total pressure parameter
        - cfg: configuration dictionary

    Processing:
        - construct the frequency grid
        - compute synchrotron emission
        - compute Comptonized synchrotron emission
        - compute bremsstrahlung emission
        - sum the three spectral components

    Output:
        - logarithmic frequency grid
        - logarithmic spectral energy distribution
    """

    # --------------------------------------------------------
    # Physical and numerical parameters
    # --------------------------------------------------------

    alpha = cfg["alfa"]

    inner_radius = cfg["rmin"]
    outer_radius = cfg["rmax"]

    c1 = cfg["c1"]
    c3 = cfg["c3"]

    temperature_normalization = cfg["tnorm"]

    minimum_frequency = cfg["nu_min_adaf"]
    maximum_frequency = cfg["nu_max_adaf"]

    number_frequency_points = cfg["Nnu_adaf"]


    # --------------------------------------------------------
    # Frequency grid
    # --------------------------------------------------------

    log_frequency_grid = np.linspace(
        np.log10(minimum_frequency),
        np.log10(maximum_frequency),
        number_frequency_points
    )

    frequency_grid = 10**log_frequency_grid


    # --------------------------------------------------------
    # Dimensionless electron temperature
    # --------------------------------------------------------

    theta_e = (
        temperature_normalization
        * electron_temperature
    )

    if electron_temperature <= 0 or theta_e <= 0:
        raise RuntimeError("Invalid ADAF temperature")


    # --------------------------------------------------------
    # Synchrotron scaling coefficients
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # Compton parameters
    # --------------------------------------------------------

    compton_amplification = (
        1
        + 4 * theta_e
        + 16 * theta_e**2
    )

    optical_depth = (
        23.87 * accretion_rate
    )

    if optical_depth <= 0 or compton_amplification <= 1:
        raise RuntimeError("Invalid ADAF Compton parameters")

    compton_slope = (
        -np.log(optical_depth)
        / np.log(compton_amplification)
    )


    # --------------------------------------------------------
    # Characteristic frequencies
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # Synchrotron peak luminosity
    # --------------------------------------------------------

    log_synchrotron_peak_luminosity = (
        3 * np.log10(synchrotron_scale_1 * synchrotron_scale_2)
        + np.log10(synchrotron_scale_3)
        - (7/4) * np.log10(inner_radius)
        + np.log10(
            black_hole_mass**0.5
            * accretion_rate**1.5
        )
        + 7 * np.log10(electron_temperature)
    )


    # --------------------------------------------------------
    # Initialize the three spectral components
    # --------------------------------------------------------

    # The arrays contain logarithmic luminosities.
    # An absent component must correspond to zero luminosity:
    # 10**(-inf) = 0

    log_synchrotron_luminosity = np.full(
        number_frequency_points,
        -np.inf
    )

    log_compton_luminosity = np.full(
        number_frequency_points,
        -np.inf
    )

    log_bremsstrahlung_luminosity = np.full(
        number_frequency_points,
        -np.inf
    )


    # --------------------------------------------------------
    # Bremsstrahlung correction factor
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # Compute emission at each frequency
    # --------------------------------------------------------

    for i in range(number_frequency_points):

        # SYNCHROTRON COMPONENT
        # Below the synchrotron peak frequency

        if log_frequency_grid[i] <= log_peak_synchrotron_frequency:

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


        # COMPTON COMPONENT
        # Above the synchrotron peak frequency

        else:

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


        # BREMSSTRAHLUNG COMPONENT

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


    # --------------------------------------------------------
    # Total ADAF monochromatic luminosity
    # --------------------------------------------------------

    luminosity_spectrum = (
        10**log_synchrotron_luminosity
        + 10**log_compton_luminosity
        + 10**log_bremsstrahlung_luminosity
    )

    if (
        not np.all(np.isfinite(luminosity_spectrum))
        or np.any(luminosity_spectrum < 0)
    ):
        raise RuntimeError("Invalid ADAF luminosity")


    # --------------------------------------------------------
    # Spectral energy distribution
    # --------------------------------------------------------

    with np.errstate(divide="ignore"):

        log_spectral_energy_distribution = (
            log_frequency_grid
            + np.log10(luminosity_spectrum)
        )

    return (
        log_frequency_grid,
        log_spectral_energy_distribution
    )


# ============================================================
# 5. SOLVE THE ADAF EQUATIONS
# ============================================================

def compute_adaf_spectral_data(
    black_hole_mass,
    accretion_rate,
    beta,
    cfg,
    verbose=False
):
    """
    Solve the ADAF equations and construct the spectrum.

    Input:
        - black_hole_mass: black-hole mass in solar masses
        - accretion_rate: dimensionless accretion rate
        - beta: gas-to-total pressure parameter
        - cfg: configuration dictionary
        - verbose: print model parameters if True

    Processing:
        - initialize the root solver
        - solve the nonlinear ADAF equations
        - recover the physical solution
        - compute the spectrum
        - convert logarithmic quantities into linear units

    Output:
        - frequency_grid [Hz]
        - luminosity_spectrum [erg/s/Hz]
        - spectral_energy_distribution [erg/s]
        - model_info: dictionary of physical parameters
    """

    if verbose:

        print(
            f"ADAF -> M={black_hole_mass:.3e}, "
            f"mdot={accretion_rate:.3e}, "
            f"beta={beta}"
        )


    # --------------------------------------------------------
    # Root solver
    # --------------------------------------------------------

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
            f"M={black_hole_mass:.3e}, "
            f"mdot={accretion_rate:.3e}"
        )


    # --------------------------------------------------------
    # Recover physical quantities
    # --------------------------------------------------------

    solver_variables = solution.x

    theta_e = solver_variables[0]**2

    electron_temperature = (
        theta_e / cfg["tnorm"]
    )

    synchrotron_parameter = (
        1e3 * solver_variables[1]**2
    )

    advection_fraction = (
        solver_variables[2]**2
    )


    # --------------------------------------------------------
    # Build the ADAF spectrum
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # Convert logarithmic quantities into linear units
    # --------------------------------------------------------

    frequency_grid = (
        10**log_frequency_grid
    )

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


    # --------------------------------------------------------
    # Model information
    # --------------------------------------------------------

    model_info = {

        "regime": "ADAF",

        "black_hole_mass_solar":
            black_hole_mass,

        "eddington_accretion_rate":
            accretion_rate,

        "beta":
            beta,

        "electron_temperature":
            electron_temperature,

        "theta_e":
            theta_e,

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


# ============================================================
# 6. MAIN ADAF FUNCTION
# ============================================================

def build_adaf_spectrum(
    black_hole_mass_solar,
    eddington_accretion_rate,
    cfg
):
    """
    Build the ADAF accretion spectrum.

    Input:
        - black_hole_mass_solar:
          black-hole mass in solar masses

        - eddington_accretion_rate:
          dimensionless accretion rate

        - cfg:
          configuration dictionary

    Processing:
        - validate input parameters
        - read beta from the configuration
        - solve the ADAF physical equations
        - remove invalid numerical values
        - sort the spectrum by increasing frequency

    Output:
        - frequency_grid [Hz]
        - luminosity_spectrum [erg/s/Hz]
        - spectral_energy_distribution [erg/s]
        - model_info: dictionary of physical parameters
    """

    if (
        not np.isfinite(black_hole_mass_solar)
        or black_hole_mass_solar <= 0
    ):
        raise ValueError("Black-hole mass must be positive")

    if (
        not np.isfinite(eddington_accretion_rate)
        or eddington_accretion_rate <= 0
    ):
        raise ValueError("Accretion rate must be positive")


    # Read beta from config
    beta = cfg["beta_adaf"]


    # Solve the physical equations and build the spectrum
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


    # Keep only valid numerical values
    valid_mask = (
        np.isfinite(frequency_grid)
        & np.isfinite(luminosity_spectrum)
        & np.isfinite(spectral_energy_distribution)
        & (frequency_grid > 0)
        & (luminosity_spectrum >= 0)
    )

    frequency_grid = frequency_grid[valid_mask]

    luminosity_spectrum = (
        luminosity_spectrum[valid_mask]
    )

    spectral_energy_distribution = (
        spectral_energy_distribution[valid_mask]
    )

    if len(frequency_grid) < 2:
        raise RuntimeError("Invalid ADAF spectrum after filtering")


    # Sort by increasing frequency
    sorting_index = np.argsort(frequency_grid)


    # Return the same output structure as SS.py
    return (
        frequency_grid[sorting_index],
        luminosity_spectrum[sorting_index],
        spectral_energy_distribution[sorting_index],
        model_info
    )
