"""MAIN B - Observational emission-line luminosities.

Read Tab_completa_revisione.csv, select one blazar and prepare the
observed BLR line luminosities and uncertainties for the MCMC analysis.
All returned luminosities and uncertainties are in erg/s, assuming
that the catalogue normalization specified in config_B.py is correct.
This module does not read the theoretical grid or execute CLOUDY.
"""

import numpy as np
import pandas as pd

from config_B import (
    OBSERVATIONS_FILE, SOURCE_NAME, LINE_NAMES, EXCLUDED_LINES,
    LUMINOSITY_SCALE, RELATIVE_ERROR,
)


# ============================================================
# 1. CATALOGUE COLUMN NAMES
# ============================================================

SOURCE_COLUMN = "label"

# Map theoretical line names to the exact catalogue prefixes.
# HeII is absent from the catalogue; Hg is absent from Main A.
LINE_COLUMNS = {
    "Halpha": "Ha",
    "Hbeta": "Hb",
    "Hdelta": "Hd",
    "CIII": "CIII",
    "CIV": "CIV",
    "MgII": "MgII",
}

# Provisional quality selection: retain only flag = 0.
# Confirm the meaning of the flags with the catalogue documentation.
# Set to False to disable this filter, retaining positive measurements.
REQUIRE_ZERO_FLAG = True


# ============================================================
# 2. SELECT THE OBSERVED SOURCE
# ============================================================

def select_source(df, source_name):
    """Select one source using its exact catalogue label.

    Input:
        - df: observational catalogue (pandas DataFrame).
        - source_name: source identifier from config_B.py.
    Processing:
        - compare exact labels after removing surrounding whitespace;
        - require exactly one matching row.
    Output:
        - pandas Series containing the selected source.
    """
    if SOURCE_COLUMN not in df.columns:
        raise ValueError(f"Missing catalogue column: {SOURCE_COLUMN}")

    names = df[SOURCE_COLUMN].astype("string").str.strip()
    name = str(source_name).strip()
    if not name:
        raise ValueError("Empty source identifier")
    selected = df.loc[names.eq(name).fillna(False)]
    if len(selected) != 1:
        raise ValueError(
            f"Source {name}: {len(selected)} matching rows; expected one."
        )
    return selected.iloc[0]


def numeric_value(value):
    """Convert a catalogue entry into a number; invalid values become NaN."""
    return float(pd.to_numeric(value, errors="coerce"))


# ============================================================
# 3. EXTRACT OBSERVED LUMINOSITIES AND ERRORS
# ============================================================

def extract_observed_lines(df, row):
    """Extract usable observed line luminosities for one source.

    Input:
        - df: complete catalogue, used to validate column names.
        - row: selected source.
    Processing:
        - skip lines excluded in config_B.py or absent from the catalogue;
        - reject invalid, zero or negative luminosities;
        - optionally reject measurements with a non-zero quality flag;
        - multiply luminosities and measured absolute uncertainties by
          LUMINOSITY_SCALE to obtain erg/s;
        - use RELATIVE_ERROR only if a measured uncertainty is invalid.
    Output:
        - DataFrame with line, L_obs, sigma_obs, error_source,
          luminosity_column, error_column and flag.
    """
    if not np.isfinite(LUMINOSITY_SCALE) or LUMINOSITY_SCALE <= 0:
        raise ValueError("Invalid luminosity scale")
    if not np.isfinite(RELATIVE_ERROR) or RELATIVE_ERROR <= 0:
        raise ValueError("Invalid default relative error")

    records = []
    for line in LINE_NAMES:
        if line in EXCLUDED_LINES:
            print(f"{line}: excluded by configuration")
            continue
        if line not in LINE_COLUMNS:
            print(f"{line}: not available in the observational catalogue")
            continue

        prefix = LINE_COLUMNS[line]
        luminosity_column = f"{prefix}_norm"
        error_column = f"{prefix}_norm_unc"
        flag_column = f"{prefix}_flag"

        # Validate the known catalogue schema rather than guessing aliases.
        required = (luminosity_column, error_column, flag_column)
        missing = [column for column in required if column not in df.columns]
        if missing:
            raise ValueError(f"Missing catalogue columns: {missing}")

        value = numeric_value(row[luminosity_column])
        if not np.isfinite(value) or value <= 0:
            print(f"{line}: missing or non-positive detection")
            continue

        flag = numeric_value(row[flag_column])
        if REQUIRE_ZERO_FLAG and flag != 0:
            print(f"{line}: excluded by quality flag ({flag})")
            continue

        # Convert normalized luminosity into physical units [erg/s].
        luminosity = value * LUMINOSITY_SCALE

        # The catalogue uncertainty is absolute in the same units as norm.
        error = numeric_value(row[error_column])
        if np.isfinite(error) and error > 0:
            sigma = error * LUMINOSITY_SCALE
            error_source = "measured"
        else:
            sigma = RELATIVE_ERROR * luminosity
            error_source = "default_relative"

        if not np.isfinite(luminosity) or not np.isfinite(sigma) or sigma <= 0:
            raise ValueError(f"Invalid physical luminosity or error for {line}")

        records.append(dict(
            line=line, L_obs=luminosity, sigma_obs=sigma,
            error_source=error_source, luminosity_column=luminosity_column,
            error_column=error_column if error_source == "measured" else "",
            flag=flag,
        ))

    if not records:
        raise ValueError("No valid observed lines for the selected source")
    return pd.DataFrame(records)


# ============================================================
# 4. PUBLIC FUNCTION FOR MAIN B
# ============================================================

def load_observations(path=OBSERVATIONS_FILE, source_name=SOURCE_NAME):
    """Read the CSV and return observed luminosities for one source.

    Input:
        - path: catalogue path (default from config_B.py).
        - source_name: exact source label (default from config_B.py).
    Processing:
        - read the CSV, select the source and extract usable lines.
    Output:
        - DataFrame with observed luminosities and uncertainties [erg/s].
    """
    df = pd.read_csv(path)
    row = select_source(df, source_name)
    return extract_observed_lines(df, row)


# ============================================================
# 5. STANDALONE TEST
# ============================================================

if __name__ == "__main__":
    print(f"Catalogue: {OBSERVATIONS_FILE}")
    print(f"Source: {SOURCE_NAME}")
    observed = load_observations()
    print("\nObserved emission lines [erg/s]:")
    print(observed.to_string(index=False))
    print(f"\nNumber of usable lines: {len(observed)}")
