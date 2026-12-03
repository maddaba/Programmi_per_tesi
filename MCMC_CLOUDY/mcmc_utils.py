import numpy as np
import matplotlib.pyplot as plt
import corner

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
    plt.show()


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

    plt.show()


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


