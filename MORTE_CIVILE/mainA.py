import numpy as np
import time
import hashlib

from pathlib import Path
from astropy.table import Table
from astropy import units as u

from config import (
    CFG,
    ROOT,
    GRID_DIR,
    GRID_FILE,
    LOGM_GRID,
    LOGMDOT_GRID,
    CLOUDY_EXE,
    LINES,
    c
)

from spectrum import build_unified_spectrum
from CLOUDY import predict_lines_from_cloudy


# ============================================================
# 1. COMPUTE THE LUMINOSITY AT 5100 ANGSTROM
# ============================================================

def compute_L5100(nu, Lnu, cfg):
    """
    Compute the monochromatic luminosity at 5100 Angstrom.

    Input:
        - nu: frequency array [Hz]
        - Lnu: monochromatic luminosity [erg/s/Hz]
        - cfg: configuration dictionary

    Processing:
        - convert wavelength from Angstrom to cm
        - compute the corresponding frequency
        - interpolate Lnu at 5100 Angstrom
        - compute nu * Lnu

    Output:
        - L5100: optical luminosity [erg/s]
    """

    # Convert wavelength from Angstrom to cm
    lambda_5100 = cfg["blr_lambda_A"] * 1e-8

    # Compute the corresponding frequency
    nu_5100 = c / lambda_5100

    # Check the frequency range
    if not nu.min() <= nu_5100 <= nu.max():

        raise ValueError(
            "5100 Angstrom is outside the SED frequency range"
        )

    # Interpolate Lnu at 5100 Angstrom
    Lnu_5100 = np.interp(
        nu_5100,
        nu,
        Lnu
    )

    # Compute optical luminosity
    L5100 = nu_5100 * Lnu_5100

    # Check physical validity
    if not np.isfinite(L5100) or L5100 <= 0:

        raise ValueError("Invalid L5100 luminosity")

    return L5100

# ============================================================
# 2. COMPUTE THE BLR RADIUS
# ============================================================

def compute_BLR_radius(L5100, cfg):
    """
    Compute the BLR radius using a fixed radius or the Bentz relation.

    Input:
        - L5100: continuum luminosity at 5100 A [erg/s]
        - cfg: configuration dictionary

    Processing:
        - select the radius prescription from config.py
        - compute the radius in centimeters and light-days
        - validate the resulting radius

    Output:
        - R_BLR [cm]
        - R_lightdays [light-days]
    """

    radius_mode = cfg["blr_radius_mode"]

    if radius_mode == "fixed":

        # Fixed radius is specified in centimeters, not logarithmic units.
        R_BLR = float(cfg["blr_fixed_radius"])
        R_lightdays = R_BLR / (c * 86400)

    elif radius_mode == "bentz":

        if not np.isfinite(L5100) or L5100 <= 0:
            raise ValueError("Invalid L5100 luminosity")

        K = cfg["blr_K"]
        alpha = cfg["blr_alpha"]

        logR_lightdays = K + alpha * np.log10(L5100)
        R_lightdays = 10**logR_lightdays
        R_BLR = R_lightdays * c * 86400

    else:

        raise ValueError(f"Unknown BLR radius mode: {radius_mode}")

    if not np.isfinite(R_BLR) or R_BLR <= 0:
        raise ValueError("Invalid BLR radius")

    return float(R_BLR), float(R_lightdays)


# ============================================================
# 3. GRID CONFIGURATION SIGNATURE
# ============================================================

def configuration_signature():
    """
    Identify the configuration used to construct the grid.

    Processing:
        - read configuration and physical model source files
        - compute a unique hash from their contents

    Output:
        - configuration signature

    This prevents results obtained using different model
    configurations from being mixed in the same grid.
    """

    files = [

        "config.py",

        "SS.py",

        "ADAF.py",

        "spectrum.py",

        "CLOUDY.py",

        "mainA.py"
    ]

    signature = hashlib.sha256()

    for filename in files:

        signature.update(
            filename.encode()
        )

        signature.update(
            (ROOT / filename).read_bytes()
        )

    return signature.hexdigest()


# ============================================================
# 4. CREATE THE ASTROPY TABLE
# ============================================================

def create_grid_table(signature):
    """
    Create an empty Astropy table.

    Processing:
        - define physical and diagnostic columns
        - add intensity and luminosity columns
        - assign physical units
        - store configuration information

    Output:
        - empty Astropy Table
    """

    column_names = [

        "M_BH",

        "mdot",

        "logM",

        "logmdot",

        "regime",

        "L_SED",

        "L5100",

        "R_BLR",

        "R_BLR_lightdays",

        "converged",

        "time_s"
    ]

    column_types = [

        "f8",

        "f8",

        "f8",

        "f8",

        "U4",

        "f8",

        "f8",

        "f8",

        "f8",

        "bool",

        "f8"
    ]


    # Add intensity columns
    for name in LINES:

        column_names.append(
            f"I_{name}"
        )

        column_types.append("f8")


    # Add theoretical luminosity columns
    for name in LINES:

        column_names.append(
            f"L_{name}"
        )

        column_types.append("f8")


    # Create the empty table
    table = Table(

        names=column_names,

        dtype=column_types
    )


    # --------------------------------------------------------
    # Assign physical units
    # --------------------------------------------------------

    table["M_BH"].unit = u.solMass

    table["mdot"].unit = u.dimensionless_unscaled

    table["L_SED"].unit = u.erg / u.s

    table["L5100"].unit = u.erg / u.s

    table["R_BLR"].unit = u.cm

    # Light-days are recorded explicitly in the column name and metadata.
    # Avoid a scaled length unit that may not be representable in FITS.
    table.meta["RLDUNIT"] = "light-day"

    table["time_s"].unit = u.s

    for name in LINES:

        table[f"I_{name}"].unit = (
            u.erg / (u.s * u.cm**2)
        )

        table[f"L_{name}"].unit = (
            u.erg / u.s
        )


    # --------------------------------------------------------
    # Store information in the FITS header
    # --------------------------------------------------------

    table.meta["CFGHASH"] = signature

    table.meta["COMPLETE"] = False

    table.meta["NMASS"] = len(LOGM_GRID)

    table.meta["NMDOT"] = len(LOGMDOT_GRID)

    table.meta["SWITCH"] = CFG["logmdot_switch"]

    table.meta["BLRK"] = CFG["blr_K"]

    table.meta["BLRALPHA"] = CFG["blr_alpha"]

    table.meta["BLRMODE"] = CFG["blr_radius_mode"]

    if CFG["blr_radius_mode"] == "fixed":
        table.meta["BLRFIX"] = float(CFG["blr_fixed_radius"])

    return table


# ============================================================
# 5. SAVE THE GRID
# ============================================================

def save_grid(table, path):
    """
    Save the Astropy table in FITS format.

    Processing:
        - write the table into a temporary FITS file
        - replace the previous file only after successful writing

    Output:
        - FITS file
    """

    path = Path(path)

    temporary_path = path.with_name(
        path.stem + "_tmp.fits"
    )

    table.write(

        temporary_path,

        format="fits",

        overwrite=True
    )

    temporary_path.replace(path)


# ============================================================
# 6. CREATE A UNIQUE CLOUDY DIRECTORY
# ============================================================

def get_cloudy_directory(logM, logmdot, regime):
    """
    Define a unique directory for a CLOUDY simulation.

    Input:
        - logM: logarithmic black-hole mass
        - logmdot: logarithmic accretion rate
        - regime: SS or ADAF

    Output:
        - path of a new simulation directory
    """

    runs_directory = GRID_DIR / "Cloudy_runs"

    runs_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    name = (
        f"{regime}_"
        f"logM_{logM:.6f}_"
        f"logmdot_{logmdot:.6f}"
    )

    directory = runs_directory / name

    # Avoid overwriting an earlier simulation
    attempt = 2

    while directory.exists():

        directory = runs_directory / (
            f"{name}_attempt_{attempt}"
        )

        attempt += 1

    return directory


# ============================================================
# 7. MAIN A
# ============================================================

def main():
    """
    Construct the theoretical grid of BLR emission lines.

    Input:
        - configuration parameters
        - black-hole mass grid
        - accretion rate grid

    Processing:
        - loop over all mass and accretion rate combinations
        - select the accretion regime
        - compute the continuum spectrum
        - compute L5100
        - compute the BLR radius
        - run CLOUDY
        - extract emission line intensities and luminosities
        - add the results to an Astropy table
        - progressively save the theoretical grid

    Output:
        - grid_cloudy.fits
        - CLOUDY simulation files
    """


    # --------------------------------------------------------
    # 7.1 INITIAL CONFIGURATION
    # --------------------------------------------------------

    GRID_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    signature = configuration_signature()

    partial_file = (
        GRID_DIR / "grid_cloudy_partial.fits"
    )

    total_models = (
        len(LOGM_GRID)
        * len(LOGMDOT_GRID)
    )

    expected_models = {

        (float(logM), float(logmdot))

        for logM in LOGM_GRID

        for logmdot in LOGMDOT_GRID
    }

    if len(expected_models) != total_models:

        raise ValueError("Duplicated grid coordinates")


    print("=" * 65)

    print("MAIN A - THEORETICAL CLOUDY GRID")

    print("=" * 65)

    print("Mass grid:", LOGM_GRID)

    print("Accretion rate grid:", LOGMDOT_GRID)

    print("Total models:", total_models)

    print("BLR radius mode:", CFG["blr_radius_mode"])

    if CFG["blr_radius_mode"] == "fixed":
        print(f"Fixed BLR radius: {CFG['blr_fixed_radius']:.6e} cm")

    print("Iteration command:", CFG["iterate_command"])

    print("Require convergence:", CFG["require_convergence"])

    print("CLOUDY timeout:", CFG["timeout_s"], "s")

    print("=" * 65, flush=True)


    # --------------------------------------------------------
    # 7.2 CHECK FOR AN EXISTING COMPLETE GRID
    # --------------------------------------------------------

    if GRID_FILE.exists():

        table = Table.read(GRID_FILE)

        if table.meta.get("CFGHASH") != signature:

            raise ValueError(
                "Existing FITS grid is incompatible "
                "with the current configuration"
            )

        saved_models = {

            (float(row["logM"]), float(row["logmdot"]))

            for row in table
        }

        if (
            not table.meta.get("COMPLETE", False)
            or len(table) != total_models
            or saved_models != expected_models
            or (
                CFG["require_convergence"]
                and not np.all(table["converged"])
            )
        ):

            raise ValueError("Existing FITS grid is incomplete or invalid")

        print("The theoretical grid already exists.")

        print("No new CLOUDY simulations are required.")

        print("Grid:", GRID_FILE)

        return table


    # Check the CLOUDY executable
    if not CLOUDY_EXE.is_file():

        raise FileNotFoundError(CLOUDY_EXE)


    # --------------------------------------------------------
    # 7.3 LOAD A PARTIAL GRID OR CREATE A NEW TABLE
    # --------------------------------------------------------

    if partial_file.exists():

        table = Table.read(partial_file)

        if table.meta.get("CFGHASH") != signature:

            raise ValueError(
                "Partial grid is incompatible "
                "with the current configuration"
            )

        print(
            f"Resuming grid: {len(table)} "
            f"models already completed",
            flush=True
        )

    else:

        table = create_grid_table(signature)

        print(
            "Creating a new theoretical grid",
            flush=True
        )


    # Identify already completed models
    completed_models = {

        (
            float(row["logM"]),
            float(row["logmdot"])
        )

        for row in table
    }

    if (
        len(completed_models) != len(table)
        or not completed_models.issubset(expected_models)
        or (
            CFG["require_convergence"]
            and not np.all(table["converged"])
        )
    ):

        raise ValueError("Invalid partial grid")


    # Start measuring the total execution time
    total_start_time = time.perf_counter()

    model_number = 0


    # --------------------------------------------------------
    # 7.4 LOOP OVER BLACK-HOLE MASS AND ACCRETION RATE
    # --------------------------------------------------------

    for logM in LOGM_GRID:

        for logmdot in LOGMDOT_GRID:

            model_number += 1

            logM = float(logM)

            logmdot = float(logmdot)

            model_key = (logM, logmdot)


            # Skip models already computed
            if model_key in completed_models:

                print(
                    f"[{model_number}/{total_models}] "
                    f"logM={logM:.4f}, "
                    f"logmdot={logmdot:.4f} "
                    f"-> already completed",
                    flush=True
                )

                continue


            # Start measuring the model execution time
            model_start_time = time.perf_counter()


            # Convert logarithmic parameters
            M_BH = 10**logM

            mdot = 10**logmdot


            print()

            print("-" * 65)

            print(
                f"MODEL {model_number}/{total_models}"
            )

            print(f"M_BH = {M_BH:.6e} Msun")

            print(f"mdot = {mdot:.6e}")

            print(f"logM = {logM:.4f}")

            print(f"logmdot = {logmdot:.4f}", flush=True)


            # ------------------------------------------------
            # 7.5 COMPUTE THE ACCRETION SPECTRUM
            # ------------------------------------------------

            nu, Lnu, SED, spectrum_info = (

                build_unified_spectrum(

                    logM,

                    logmdot,

                    CFG
                )
            )

            regime = spectrum_info["regime"]

            print(f"Regime = {regime}")


            # ------------------------------------------------
            # 7.6 COMPUTE L5100
            # ------------------------------------------------

            L5100 = compute_L5100(

                nu,

                Lnu,

                CFG
            )

            print(
                f"L5100 = {L5100:.6e} erg/s"
            )


            # ------------------------------------------------
            # 7.7 COMPUTE THE BLR RADIUS
            # ------------------------------------------------

            R_BLR, R_lightdays = compute_BLR_radius(

                L5100,

                CFG
            )

            print(
                f"R_BLR = {R_BLR:.6e} cm"
            )

            print(
                f"R_BLR = {R_lightdays:.6f} light-days"
            )

            print(
                f"logR_BLR = {np.log10(R_BLR):.6f}",
                flush=True
            )


            # ------------------------------------------------
            # 7.8 RUN CLOUDY
            # ------------------------------------------------

            directory = get_cloudy_directory(

                logM,

                logmdot,

                regime
            )

            print("Starting CLOUDY...", flush=True)

            I_lines, L_lines, cloudy_info = (

                predict_lines_from_cloudy(

                    nu,

                    Lnu,

                    R_BLR,

                    CFG,

                    directory
                )
            )

            if not cloudy_info["converged"]:

                if CFG["require_convergence"]:

                    raise RuntimeError(
                        f"Non-convergent model: {directory}"
                    )

                else:

                    print(
                        "WARNING: CLOUDY did not converge. "
                        "The line luminosities will be saved anyway.",
                        flush=True
                    )


            # ------------------------------------------------
            # 7.9 PRINT CLOUDY RESULTS
            # ------------------------------------------------

            L_SED = cloudy_info["L_SED"]

            print()

            print(
                f"L_SED = {L_SED:.6e} erg/s"
            )

            print(
                "CLOUDY converged:",
                cloudy_info["converged"]
            )

            print()

            print(
                f"{'Line':10s} "
                f"{'Intensity':>16s} "
                f"{'Luminosity':>16s}"
            )

            for name in LINES:

                print(

                    f"{name:10s} "

                    f"{I_lines[name]:16.6e} "

                    f"{L_lines[name]:16.6e}"
                )


            # ------------------------------------------------
            # 7.10 MEASURE EXECUTION TIME
            # ------------------------------------------------

            model_time = (

                time.perf_counter()

                - model_start_time
            )

            print()

            print(
                f"Model execution time: "
                f"{model_time:.2f} s"
            )

            print(
                f"Model execution time: "
                f"{model_time / 60:.2f} min"
            )


            # ------------------------------------------------
            # 7.11 CREATE A NEW TABLE ROW
            # ------------------------------------------------

            row = {

                "M_BH": M_BH,

                "mdot": mdot,

                "logM": logM,

                "logmdot": logmdot,

                "regime": regime,

                "L_SED": L_SED,

                "L5100": L5100,

                "R_BLR": R_BLR,

                "R_BLR_lightdays": R_lightdays,

                "converged": cloudy_info["converged"],

                "time_s": model_time
            }


            # Add the line intensities
            for name in LINES:

                row[f"I_{name}"] = I_lines[name]


            # Add the theoretical line luminosities
            for name in LINES:

                row[f"L_{name}"] = L_lines[name]


            # Add the row to the Astropy table
            table.add_row(row)


            # ------------------------------------------------
            # 7.12 SAVE THE PARTIAL GRID
            # --------------------------------------------------------

            save_grid(

                table,

                partial_file
            )

            completed_models.add(model_key)

            print()

            print(
                f"Partial grid saved: "
                f"{len(table)}/{total_models} models",
                flush=True
            )


    # --------------------------------------------------------
    # 7.13 SAVE THE FINAL GRID
    # --------------------------------------------------------

    if (
        len(table) != total_models
        or completed_models != expected_models
    ):

        raise RuntimeError("The theoretical grid is incomplete")


    # Sort the grid by mass and accretion rate
    table.sort(
        ["logM", "logmdot"]
    )

    # Mark the grid as complete
    table.meta["COMPLETE"] = True

    # Save the final FITS file
    save_grid(

        table,

        GRID_FILE
    )


    # Remove the partial file only after the final file exists
    if partial_file.exists():

        partial_file.unlink()


    # --------------------------------------------------------
    # 7.14 PRINT THE FINAL RESULTS
    # --------------------------------------------------------

    total_time = (

        time.perf_counter()

        - total_start_time
    )

    print()

    print("=" * 65)

    print("THEORETICAL GRID COMPLETED")

    print("=" * 65)

    print("Number of models:", len(table))

    print(
        f"Execution time of this run: "
        f"{total_time / 60:.2f} min"
    )

    print(
        f"Total model calculation time: "
        f"{np.sum(table['time_s']) / 3600:.2f} h"
    )

    print("Final FITS file:")

    print(GRID_FILE)

    print()


    # Print the main theoretical quantities
    columns_to_print = [

        "M_BH",

        "mdot",

        "regime",

        "L5100",

        "R_BLR"
    ]

    columns_to_print += [

        f"L_{name}"

        for name in LINES
    ]

    final_table = table[columns_to_print]

    # Scientific notation for numerical columns
    for name in columns_to_print:

        if name != "regime":

            final_table[name].format = ".4e"

    final_table.pprint(
        max_lines=-1,
        max_width=-1
    )

    return table


# ============================================================
# 8. EXECUTE MAIN A
# ============================================================

if __name__ == "__main__":

    theoretical_grid = main()
