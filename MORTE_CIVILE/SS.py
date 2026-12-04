"""
MAIN A - Shakura-Sunyaev accretion disc model

Compute the spectral energy distribution of a geometrically thin and optically thick accretion disc as a function of black-hole
mass and dimensionless accretion rate.
"""




import numpy as np
from config import c, G, h, kB, sigma_sb, Msun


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
          dimensionless accretion rate

        - cfg:
          configuration dictionary containing physical
          and numerical model parameters

    Processing:
        - compute the Eddington luminosity
        - compute the disk luminosity
        - derive the physical mass accretion rate
        - construct the radial disk grid
        - compute the disk temperature profile
        - evaluate blackbody emission at each radius
        - integrate the emission over the disk

    Output:
        - frequency_grid [Hz]
        - luminosity_spectrum [erg/s/Hz]
        - spectral_energy_distribution [erg/s]
        - model_info: dictionary of physical parameters
    """

    # ========================================================
    # 1. PHYSICAL AND NUMERICAL PARAMETERS
    # ========================================================

    if black_hole_mass_solar <= 0:
        raise ValueError("Black-hole mass must be positive")

    if eddington_accretion_rate <= 0:
        raise ValueError("Accretion rate must be positive")

    # Convert black-hole mass to CGS units
    black_hole_mass = black_hole_mass_solar * Msun

    radiative_efficiency = cfg["eta"]

    number_radial_points = cfg["Nr"]

    number_frequency_points = cfg["Nnu_ss"]

    minimum_frequency = cfg["nu_min_ss"]
    maximum_frequency = cfg["nu_max_ss"]


    # ========================================================
    # 2. LUMINOSITY AND MASS ACCRETION RATE
    # ========================================================

    # Eddington luminosity [erg/s]
    eddington_luminosity = (
        1.3e38 * black_hole_mass_solar
    )

    # Disk luminosity [erg/s]
    disk_luminosity = (
        eddington_accretion_rate
        * eddington_luminosity
    )

    # Physical mass accretion rate [g/s]
    mass_accretion_rate = (
        disk_luminosity
        / (radiative_efficiency * c**2)
    )


    # ========================================================
    # 3. RADIAL GRID
    # ========================================================

    # Schwarzschild radius [cm]
    schwarzschild_radius = (
        2 * G * black_hole_mass / c**2
    )

    # Inner and outer disk radii [cm]
    inner_radius = 3 * schwarzschild_radius

    outer_radius = 3000 * schwarzschild_radius

    # Logarithmically spaced radial grid
    radius_grid = np.logspace(
        np.log10(inner_radius),
        np.log10(outer_radius),
        number_radial_points
    )


    # ========================================================
    # 4. DISK TEMPERATURE PROFILE
    # ========================================================

    # Inner-boundary correction factor
    boundary_factor = (
        1.0 - np.sqrt(inner_radius / radius_grid)
    )

    # Avoid negative values due to numerical errors
    boundary_factor = np.clip(
        boundary_factor,
        0.0,
        None
    )

    # Effective temperature profile [K]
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


    # ========================================================
    # 5. FREQUENCY GRID
    # ========================================================

    frequency_grid = np.logspace(
        np.log10(minimum_frequency),
        np.log10(maximum_frequency),
        number_frequency_points
    )


    # ========================================================
    # 6. BLACKBODY EMISSION
    # ========================================================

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
            (kB * temperature_profile[j])
        )

        # Prevent numerical overflow
        x = np.clip(x, 1e-12, 700.0)

        # Planck function
        planck_function[:, j] = (
            (2 * h * frequency_grid**3 / c**2)
            /
            np.expm1(x)
        )


    # ========================================================
    # 7. INTEGRATION OVER THE DISK
    # ========================================================

    integrand = (
        radius_grid[None, :]
        * planck_function
    )

    integrated_intensity = np.trapz(
        integrand,
        radius_grid,
        axis=1
    )

    # Monochromatic luminosity [erg/s/Hz]
    luminosity_spectrum = (
        4 * np.pi**2 * integrated_intensity
    )

    # Spectral energy distribution [erg/s]
    spectral_energy_distribution = (
        frequency_grid * luminosity_spectrum
    )


    # ========================================================
    # 8. MODEL INFORMATION
    # ========================================================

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


    # ========================================================
    # 9. OUTPUT
    # ========================================================

    return (
        frequency_grid,
        luminosity_spectrum,
        spectral_energy_distribution,
        model_info
    )
