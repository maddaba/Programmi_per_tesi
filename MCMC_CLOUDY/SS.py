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

    boundary_factor = np.clip(  #limita i valori a 0 per evitare radici negative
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


