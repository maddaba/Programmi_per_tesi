import numpy as np
import pandas as pd
from config import LINES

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


def prepare_observations(cfg):
    """
    Prepare the observed emission line data for a specific blazar.
    """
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
    return obs.reset_index(drop=True)


