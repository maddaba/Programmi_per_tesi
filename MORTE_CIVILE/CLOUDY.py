"""
MAIN A - CLOUDY photoionization simulations

Prepare the incident continuum and the physical parameters of the BLR, execute CLOUDY and extract the predicted emission-line
intensities and luminosities.
"""



import numpy as np
import pandas as pd
import re
import subprocess

from pathlib import Path

from config import (
    h,
    RYD_ERG,
    CLOUDY_EXE,
    LOG_N_H,
    LOG_COLUMN,
    COVERING_FACTOR,
    APPLY_CF_TO_INTENSITY,
    LINES,
    TOLERANCE_A
)


# ============================================================
# 1. SAVE THE SED IN CLOUDY FORMAT
# ============================================================

def save_sed(nu, Lnu, path):
    """
    Save the input spectrum in CLOUDY format.

    Input:
        - nu: frequency array [Hz]
        - Lnu: monochromatic luminosity [erg/s/Hz]
        - path: output SED file

    Processing:
        - remove invalid numerical values
        - sort the spectrum by increasing frequency
        - integrate Lnu over frequency
        - convert frequencies into Rydberg energies
        - normalize the monochromatic luminosities
        - write the SED file

    Output:
        - integrated spectral luminosity [erg/s]
    """

    nu = np.asarray(nu, dtype=float)

    Lnu = np.asarray(Lnu, dtype=float)

    # Check that the arrays have compatible dimensions
    if nu.ndim != 1 or Lnu.ndim != 1 or nu.shape != Lnu.shape:
        raise ValueError("Invalid SED array dimensions")

    # Keep only finite and positive values
    valid = (
        np.isfinite(nu)
        & np.isfinite(Lnu)
        & (nu > 0)
        & (Lnu > 0)
    )

    nu = nu[valid]

    Lnu = Lnu[valid]

    # Sort by increasing frequency
    sorting_index = np.argsort(nu)

    nu = nu[sorting_index]

    Lnu = Lnu[sorting_index]

    if len(nu) < 3 or np.any(np.diff(nu) <= 0):
        raise ValueError("Invalid SED frequency grid")


    # --------------------------------------------------------
    # Integrated spectral luminosity
    # --------------------------------------------------------

    if hasattr(np, "trapezoid"):

        L_SED = np.trapezoid(Lnu, nu)

    else:

        L_SED = np.trapz(Lnu, nu)

    if not np.isfinite(L_SED) or L_SED <= 0:
        raise ValueError("Invalid integrated SED luminosity")


    # --------------------------------------------------------
    # Convert frequency into energy [Rydberg]
    # --------------------------------------------------------

    energy_ryd = h * nu / RYD_ERG


    # --------------------------------------------------------
    # Normalize the monochromatic luminosity
    # --------------------------------------------------------

    normalized_Lnu = Lnu / np.max(Lnu)


    # --------------------------------------------------------
    # Write the CLOUDY SED file
    # --------------------------------------------------------

    path = Path(path)

    with path.open("w") as file:

        file.write("# E(Ryd)  Lnu/max(Lnu)\n")

        for energy, luminosity in zip(
            energy_ryd,
            normalized_Lnu
        ):

            file.write(
                f"{energy:.12e} {luminosity:.12e}\n"
            )

        file.write("***\n")

    return float(L_SED)


# ============================================================
# 2. CREATE THE CLOUDY INPUT FILE
# ============================================================

def create_cloudy_input(
    L_SED,
    R_BLR,
    cfg,
    path
):
    """
    Create the CLOUDY input file.

    Input:
        - L_SED: integrated spectral luminosity [erg/s]
        - R_BLR: broad-line region radius [cm]
        - cfg: configuration dictionary
        - path: output CLOUDY input file

    Processing:
        - convert luminosity and radius into logarithmic units
        - retrieve gas parameters from config
        - construct the CLOUDY commands
        - write the input file

    Output:
        - CLOUDY input file (.in)
    """

    if not np.isfinite(L_SED) or L_SED <= 0:
        raise ValueError("Invalid SED luminosity")

    if not np.isfinite(R_BLR) or R_BLR <= 0:
        raise ValueError("Invalid BLR radius")


    # Convert physical quantities into logarithmic units
    logL_SED = np.log10(L_SED)

    logR_BLR = np.log10(R_BLR)


    # CLOUDY commands
    commands = [

        "title MORTE_CIVILE",

        'table SED "model.sed"',

        f"luminosity total {logL_SED:.9f}",

        f"radius {logR_BLR:.12f}",

        f"hden {LOG_N_H:.4f}",

        f"stop column density {LOG_COLUMN:.4f}",

        f"covering factor {COVERING_FACTOR:.6f}",

        cfg["iterate_command"],

        'save last lines intensity "model.int" emergent column all',

        'save last lines labels "model.labels"',

        "database print",

        "print citation"
    ]


    # Remove empty commands
    commands = [
        command
        for command in commands
        if command.strip()
    ]


    # Write the input file
    path = Path(path)

    path.write_text(
        "\n".join(commands) + "\n"
    )


# ============================================================
# 3. RUN CLOUDY
# ============================================================

def run_cloudy(directory, cfg):
    """
    Execute the CLOUDY simulation.

    Input:
        - directory: directory containing the input files
        - cfg: configuration dictionary

    Processing:
        - check that the CLOUDY executable exists
        - execute CLOUDY
        - verify successful execution
        - check simulation convergence

    Output:
        - converged: boolean indicating whether no known
          convergence warning was detected
    """

    directory = Path(directory).resolve()

    if not CLOUDY_EXE.is_file():

        raise FileNotFoundError(
            f"CLOUDY executable not found: {CLOUDY_EXE}"
        )


    # Execute CLOUDY
    try:

        run = subprocess.run(
            [str(CLOUDY_EXE), "-r", "model"],
            cwd=directory,
            capture_output=True,
            text=True,
            timeout=cfg["timeout_s"]
        )

    except subprocess.TimeoutExpired as error:

        raise RuntimeError(
            f"CLOUDY timeout in {directory}"
        ) from error


    # Read the CLOUDY output file
    output_path = directory / "model.out"

    if not output_path.is_file():

        raise RuntimeError(
            f"CLOUDY output file not found: {output_path}"
        )

    output_text = output_path.read_text(
        errors="replace"
    )


    # Check successful execution
    if (
        run.returncode != 0
        or "Cloudy exited OK" not in output_text
    ):

        raise RuntimeError(
            f"CLOUDY failed in {directory}\n"
            + run.stderr[-1000:]
            + "\n"
            + output_text[-2000:]
        )


    # --------------------------------------------------------
    # Check convergence warnings
    # --------------------------------------------------------

    text_lower = output_text.lower()

    converged = not (

        "another iteration is needed" in text_lower

        or

        "iterate to convergence did not converge"
        in text_lower
    )


    if not converged:

        print(
            f"WARNING: CLOUDY did not converge "
            f"in {directory}",
            flush=True
        )

        if cfg["require_convergence"]:

            raise RuntimeError(
                f"CLOUDY convergence failure in {directory}"
            )


    # Check that the intensity file exists
    if not (directory / "model.int").is_file():

        raise FileNotFoundError(
            f"Missing intensity file in {directory}"
        )

    return converged


# ============================================================
# 4. PARSE CLOUDY EMISSION LINE INTENSITIES
# ============================================================

def parse_intensita_cloudy(path):
    """
    Read the CLOUDY intensity file.

    Input:
        - path: CLOUDY intensity file (.int)

    Processing:
        - check the intensity units
        - identify the emission-line section
        - recognize standard ionic emission lines
        - recognize CIV and MgII blends
        - convert wavelengths into Angstrom

    Output:
        - pandas DataFrame containing emission line intensities
    """

    path = Path(path)

    text = path.read_text(
        errors="replace"
    )


    # --------------------------------------------------------
    # Check intensity units
    # --------------------------------------------------------

    if (
        not text
        or "per unit inner area"
        not in text.splitlines()[0].lower()
    ):

        raise ValueError(
            f"Intensity units not verified: {path}"
        )


    # --------------------------------------------------------
    # Identify the emission-line section
    # --------------------------------------------------------

    if "begin emission lines" not in text.lower():

        raise ValueError(
            "Missing emission-line section"
        )

    text = re.split(
        r"begin emission lines",
        text,
        flags=re.I
    )[-1]


    rows = []


    # --------------------------------------------------------
    # Regular expression for standard ionic lines
    # --------------------------------------------------------

    pattern = re.compile(

        r"^\s*([A-Za-z]{1,2})\s+(\d+)\s+"

        r"(?:(.*?)\s+)?"

        r"(\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?[Amun])\s+"

        r"([+-]?\d+(?:\.\d*)?(?:[Ee][+-]?\d+)?)\s*$"
    )


    # --------------------------------------------------------
    # Regular expression for CIV and MgII blends
    # --------------------------------------------------------

    pattern_blend = re.compile(

        r"^\s*Blnd\s+(1549\.00|2798\.00)A\s+"

        r"([+-]?\d+(?:\.\d*)?(?:[Ee][+-]?\d+)?)\s*$"
    )


    # --------------------------------------------------------
    # Read all emission lines
    # --------------------------------------------------------

    for raw in text.splitlines():


        # First search for the required blends

        match_blend = pattern_blend.match(raw)

        if match_blend:

            rows.append((

                "Blnd",

                0,

                float(match_blend.group(1)),

                float(match_blend.group(2)),

                "Blnd"
            ))

            continue


        # Search for standard ionic emission lines

        match = pattern.match(raw)

        if not match:
            continue

        (
            element,
            stage,
            descriptor,
            wave,
            intensity
        ) = match.groups()


        # Ignore lines with additional descriptors
        if descriptor and descriptor.strip():
            continue


        # ----------------------------------------------------
        # Convert wavelength into Angstrom
        # ----------------------------------------------------

        unit = wave[-1]

        wavelength = float(wave[:-1])

        # Retain the wavelength conventions of the old parser
        if unit in ("m", "u"):

            wavelength *= 1e4

        elif unit == "n":

            wavelength *= 10

        elif unit != "A":

            continue


        # Store the recognized emission line
        rows.append((

            element.capitalize(),

            int(stage),

            wavelength,

            float(intensity),

            ""
        ))


    if not rows:

        raise ValueError(
            f"No emission lines recognized in {path}"
        )


    # Create the output DataFrame
    return pd.DataFrame(

        rows,

        columns=[

            "element",

            "stage",

            "wavelength_A",

            "I_area",

            "descriptor"
        ]
    )


# ============================================================
# 5. EXTRACT A SPECIFIC EMISSION LINE
# ============================================================

def extract_line(df, name, specification):
    """
    Extract the intensity of a specific emission line.

    Input:
        - df: DataFrame containing CLOUDY emission lines
        - name: name of the requested emission line
        - specification:
          element, ionization stage and wavelength

    Processing:
        - select the element and ionization stage
        - compare wavelengths
        - apply the wavelength tolerance
        - verify that the identification is unique

    Output:
        - line intensity per unit inner area [erg/s/cm^2]
    """

    element, stage, wavelength = specification


    # Select element and ionization stage
    candidates = df[

        (df.element == element)

        &

        (df.stage == stage)

    ].copy()


    # Calculate wavelength differences
    candidates["delta_A"] = abs(

        candidates.wavelength_A - wavelength
    )


    # Apply wavelength tolerance
    candidates = candidates[

        candidates.delta_A <= TOLERANCE_A[name]
    ]


    # Require exactly one matching line
    if len(candidates) != 1:

        details = candidates[

            ["element", "wavelength_A", "I_area"]

        ].to_dict("records")

        raise ValueError(

            f"{name} {wavelength} A: "

            f"{len(candidates)} matches: {details}"
        )


    return float(
        candidates.iloc[0].I_area
    )


# ============================================================
# 6. MAIN CLOUDY FUNCTION
# ============================================================

def predict_lines_from_cloudy(
    nu,
    Lnu,
    R_BLR,
    cfg,
    directory
):
    """
    Predict emission line intensities and luminosities.

    Input:
        - nu: frequency array [Hz]
        - Lnu: monochromatic luminosity [erg/s/Hz]
        - R_BLR: broad-line region radius [cm]
        - cfg: configuration dictionary
        - directory: new directory for the CLOUDY simulation

    Processing:
        - create the simulation directory
        - save the input spectrum
        - create the CLOUDY input file
        - execute CLOUDY
        - read the emission-line intensities
        - convert intensities into line luminosities

    Output:
        - I_lines: dictionary of line intensities [erg/s/cm^2]
        - L_lines: dictionary of line luminosities [erg/s]
        - cloudy_info: dictionary of simulation information
    """


    # --------------------------------------------------------
    # Create the simulation directory
    # --------------------------------------------------------

    directory = Path(directory).resolve()

    directory.mkdir(
        parents=True,
        exist_ok=False
    )


    # --------------------------------------------------------
    # Save the SED
    # --------------------------------------------------------

    L_SED = save_sed(

        nu,

        Lnu,

        directory / "model.sed"
    )


    # --------------------------------------------------------
    # Create the CLOUDY input file
    # --------------------------------------------------------

    create_cloudy_input(

        L_SED,

        R_BLR,

        cfg,

        directory / "model.in"
    )


    # --------------------------------------------------------
    # Run CLOUDY
    # --------------------------------------------------------

    converged = run_cloudy(

        directory,

        cfg
    )


    # --------------------------------------------------------
    # Read the CLOUDY intensity file
    # --------------------------------------------------------

    df_lines = parse_intensita_cloudy(

        directory / "model.int"
    )


    # --------------------------------------------------------
    # Calculate the BLR spherical area
    # --------------------------------------------------------

    area = 4 * np.pi * R_BLR**2


    # Apply an additional covering factor only if requested
    if APPLY_CF_TO_INTENSITY:

        scale = COVERING_FACTOR

    else:

        scale = 1.0


    # --------------------------------------------------------
    # Extract intensities and calculate luminosities
    # --------------------------------------------------------

    I_lines = {}

    L_lines = {}


    for name, specification in LINES.items():


        # Extract CLOUDY intensity [erg/s/cm^2]

        intensity = extract_line(

            df_lines,

            name,

            specification
        )


        if not np.isfinite(intensity) or intensity < 0:

            raise ValueError(
                f"Invalid intensity for {name}"
            )


        # Convert intensity into luminosity [erg/s]

        luminosity = intensity * area * scale


        if not np.isfinite(luminosity) or luminosity < 0:

            raise ValueError(
                f"Invalid luminosity for {name}"
            )


        # Save results

        I_lines[name] = intensity

        L_lines[name] = luminosity


    # --------------------------------------------------------
    # Simulation information
    # --------------------------------------------------------

    cloudy_info = {

        "L_SED": L_SED,

        "R_BLR": R_BLR,

        "logR_BLR": np.log10(R_BLR),

        "area": area,

        "covering_factor": COVERING_FACTOR,

        "converged": converged,

        "directory": str(directory)
    }


    # --------------------------------------------------------
    # OUTPUT
    # --------------------------------------------------------

    return (

        I_lines,

        L_lines,

        cloudy_info
    )
