from SS import build_ss_spectrum
from ADAF import build_adaf_spectrum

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
    if log_accretion_rate < cfg["logmdot_switch"]:   #se minore threshold scelgo ADAF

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

    else:  #se maggiore threshold scelgo SS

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
        luminosity_spectrum,   #L_nu
        spectral_energy_distribution,  #nu*L_nu
        model_info
    )


