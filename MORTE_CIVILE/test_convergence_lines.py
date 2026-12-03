import re
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path
from config import LINES


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

FILE = (
    ROOT
    / "Grid"
    / "Cloudy_runs"
    / "ADAF_logM_8.000000_logmdot_-3.000000_attempt_3"
    / "model.out"
)

OUTPUT_DIR = FILE.parent / "Convergence_test"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# Diagnostic convergence tolerance [%]
TOLERANCE = 5.0

# Number of final iterations to analyze
N_LAST = 5

# Copy the emission lines from config.py
TEST_LINES = LINES.copy()

# Add Lyman alpha for diagnostic purposes
TEST_LINES["Lya"] = ("H", 1, 1215.67)


# ============================================================
# 2. READ THE CLOUDY OUTPUT
# ============================================================

text = FILE.read_text(errors="replace")


# ============================================================
# 3. IDENTIFY THE ITERATION BLOCKS
# ============================================================

iteration_pattern = re.compile(

    r"Emission Line Spectrum\.[^\n]*?"
    r"Iteration\s+(\d+)\s+of\s+(\d+)",

    re.IGNORECASE
)

matches = list(
    iteration_pattern.finditer(text)
)

if not matches:

    raise ValueError(
        "No iteration blocks found"
    )

print("Number of iterations found:", len(matches))


# ============================================================
# 4. EXTRACT EMISSION LINE LUMINOSITIES
# ============================================================

def extract_logL(block, specification):
    """
    Extract the logarithmic line luminosity.

    Input:
        - block: intrinsic or emergent emission spectrum
        - specification: element, ionization stage,
          wavelength in Angstrom

    Processing:
        - identify the ionic species or blend
        - match the printed wavelength
        - extract the logarithmic luminosity
        - check that the identification is unique

    Output:
        - log10 luminosity [erg/s]
        - NaN if the line cannot be identified uniquely
    """

    element, stage, wavelength = specification

    if element == "Blnd":

        label = r"Blnd"

    else:

        label = (
            re.escape(element)
            + r"\s+"
            + str(stage)
        )


    # The output contains three groups of columns.
    # Search for the requested line anywhere in each row.

    pattern = re.compile(

        r"(?<!\S)"
        + label
        + r"\s+"
        + r"(\d+(?:\.\d+)?)A"
        + r"\s+"
        + r"([+-]?\d+(?:\.\d+)?)"
        + r"\s+"
        + r"([+-]?\d+(?:\.\d+)?)"
        + r"(?=\s|$)"
    )

    candidates = []

    for match in pattern.finditer(block):

        printed_wavelength = float(
            match.group(1)
        )

        logL = float(
            match.group(2)
        )

        # Match the wavelength at the precision
        # printed in the CLOUDY output.

        wavelength_string = match.group(1)

        if "." in wavelength_string:

            decimals = len(
                wavelength_string.split(".")[1]
            )

        else:

            decimals = 0

        wavelength_tolerance = max(
            0.001,
            0.5 * 10**(-decimals) + 1e-8
        )

        if (
            abs(printed_wavelength - wavelength)
            <= wavelength_tolerance
        ):

            candidates.append(logL)


    # Do not silently select ambiguous matches
    if len(candidates) != 1:

        return np.nan

    return candidates[0]


# ============================================================
# 5. ANALYZE EACH ITERATION
# ============================================================

rows = []

section_pattern = re.compile(

    r"^\s*(Intrinsic|Emergent) line intensities\s*$",

    re.IGNORECASE | re.MULTILINE
)

for i, match in enumerate(matches):

    iteration = int(match.group(1))

    start = match.end()

    if i < len(matches) - 1:

        end = matches[i + 1].start()

    else:

        end = len(text)

    block = text[start:end]


    # Identify intrinsic and emergent sections separately
    sections = list(
        section_pattern.finditer(block)
    )

    for j, section in enumerate(sections):

        emission_type = section.group(1).lower()

        section_start = section.end()

        if j < len(sections) - 1:

            section_end = sections[j + 1].start()

        else:

            section_end = len(block)

        spectrum_block = block[
            section_start:section_end
        ]

        row = {

            "iteration": iteration,

            "type": emission_type
        }


        # Extract each requested emission line
        for name, specification in TEST_LINES.items():

            logL = extract_logL(

                spectrum_block,

                specification
            )

            row[name] = (
                10**logL
                if np.isfinite(logL)
                else np.nan
            )

        rows.append(row)


if not rows:

    raise ValueError(
        "No emission line sections found"
    )


# ============================================================
# 6. CREATE THE DATAFRAME
# ============================================================

df = pd.DataFrame(rows)

df = df.sort_values(
    ["type", "iteration"]
)

df.to_csv(

    OUTPUT_DIR / "luminosities_vs_iteration.csv",

    index=False
)

print()
print("Available emission types:")

print(df["type"].unique())

print()
print(df.to_string(index=False))


# ============================================================
# 7. STUDY LINE CONVERGENCE
# ============================================================

for emission_type in df["type"].unique():

    selected = df.loc[
        df["type"] == emission_type
    ].copy()

    selected = selected.sort_values(
        "iteration"
    )

    selected = selected.set_index(
        "iteration"
    )

    luminosities = selected[
        list(TEST_LINES)
    ]

    # Relative luminosity variation [%]
    # between consecutive iterations

    relative_variation = (

        100
        * luminosities.diff().abs()
        / luminosities.shift(1).abs()
    )

    relative_variation = relative_variation.replace(
        [np.inf, -np.inf],
        np.nan
    )

    relative_variation.to_csv(

        OUTPUT_DIR
        / f"relative_variation_{emission_type}.csv"
    )


    # --------------------------------------------------------
    # Analyze the last five iterations
    # --------------------------------------------------------

    last = luminosities.tail(N_LAST)

    # Four comparisons within the last five iterations
    last_variation = relative_variation.loc[
        last.index
    ].iloc[1:]

    summary_rows = []

    for name in TEST_LINES:

        values = last[name]

        variations = last_variation[name]

        valid = (

            len(values) == N_LAST

            and np.all(
                np.diff(values.index) == 1
            )

            and values.notna().all()

            and (values > 0).all()

            and variations.notna().all()
        )

        if valid:

            mean_L = values.mean()

            std_percent = (
                100 * values.std(ddof=0) / mean_L
            )

            max_variation = variations.max()

            spread_percent = (

                100
                * (values.max() - values.min())
                / mean_L
            )

            stable = (

                max_variation < TOLERANCE

                and spread_percent < TOLERANCE
            )

            status = (
                "STABLE" if stable else "UNSTABLE"
            )

        else:

            mean_L = np.nan

            std_percent = np.nan

            max_variation = np.nan

            spread_percent = np.nan

            status = "MISSING DATA"

        summary_rows.append({

            "Line": name,

            "Mean_L": mean_L,

            "Std_percent": std_percent,

            "Max_variation_percent": max_variation,

            "Spread_percent": spread_percent,

            "Status": status
        })


    summary = pd.DataFrame(
        summary_rows
    )

    summary.to_csv(

        OUTPUT_DIR
        / f"summary_{emission_type}.csv",

        index=False
    )

    print()
    print("=" * 70)
    print("CONVERGENCE TEST:", emission_type.upper())
    print("=" * 70)

    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.4e}"
        )
    )


    # ========================================================
    # 8. PLOT LUMINOSITIES VS ITERATION
    # ========================================================

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    for name in TEST_LINES:

        values = luminosities[name]

        valid_values = values.where(
            values > 0
        )

        ax.plot(

            luminosities.index,

            np.log10(valid_values),

            marker="o",

            markersize=4,

            label=name
        )

    ax.set_xlabel(
        "CLOUDY iteration"
    )

    ax.set_ylabel(
        r"$\log_{10} L_{\rm line}$ [erg/s]"
    )

    ax.set_title(
        f"ADAF - {emission_type.capitalize()} luminosities"
    )

    ax.set_xticks(
        luminosities.index
    )

    ax.grid(
        alpha=0.3
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(

        OUTPUT_DIR
        / f"luminosities_{emission_type}.png",

        dpi=200
    )


    # ========================================================
    # 9. PLOT THE RELATIVE VARIATIONS
    # ========================================================

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    for name in TEST_LINES:

        ax.plot(

            relative_variation.index,

            relative_variation[name],

            marker="o",

            markersize=4,

            label=name
        )

    ax.axhline(

        TOLERANCE,

        color="black",

        linestyle="--",

        label="5% tolerance"
    )

    ax.set_xlabel(
        "CLOUDY iteration"
    )

    ax.set_ylabel(
        "Relative luminosity variation [%]"
    )

    ax.set_title(
        f"ADAF - {emission_type.capitalize()} convergence"
    )

    ax.set_xticks(
        luminosities.index
    )

    ax.grid(
        alpha=0.3
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(

        OUTPUT_DIR
        / f"convergence_{emission_type}.png",

        dpi=200
    )

print()
print("Results saved in:")
print(OUTPUT_DIR)

plt.close("all")
