"""
MAIN A - Theoretical grid of BLR emission-line luminosities

This module orchestrates the calculation of a two-dimensional grid in
log10(M_BH / M_sun) and log10(mdot), where mdot is dimensionless.
For each grid point, it obtains the accretion spectrum, estimates the
BLR radius and calls CLOUDY to calculate emission-line luminosities.

Dependencies:
    config.py   : physical parameters, grid coordinates and file paths.
    spectrum.py : selects the SS or ADAF regime and builds the spectrum.
    CLOUDY.py   : prepares and runs CLOUDY and extracts emission lines.

Output:
    Grid/grid_cloudy.fits         : final theoretical grid for Main B.
    Grid/grid_cloudy_partial.fits : checkpoint during calculation.
    Grid/Cloudy_runs/             : individual CLOUDY simulation files.

Main A can extend a verified previous grid without repeating saved models.
Main A does not read observational data or perform MCMC inference.
A complete grid contains all requested parameter combinations; it is
not necessarily fully converged if require_convergence is False.
"""

# Numerical operations, elapsed-time measurements and source-file hashing.
import numpy as np
import time
import hashlib
import ast
import shutil
import subprocess
import types
import config as current_config

# File-system paths, FITS-compatible tables and physical units.
from pathlib import Path
from astropy.table import Table
from astropy import units as u

# Import the shared configuration without duplicating physical parameters.
from config import (
    CFG,
    ROOT,
    GRID_DIR,
    GRID_FILE,
    PREVIOUS_GRID_FILE,
    LOGM_GRID,
    LOGMDOT_GRID,
    CLOUDY_EXE,
    LINES,
    c
)

# Delegate spectrum generation and photoionization to dedicated modules.
from spectrum import build_unified_spectrum
from CLOUDY import predict_lines_from_cloudy


# ============================================================
# 1. COMPUTE THE LUMINOSITY AT 5100 ANGSTROM
# ============================================================

def compute_L5100(nu, Lnu, cfg):
    """
    Compute the optical continuum quantity lambda*L_lambda at 5100 A.

    The equivalent quantity nu*L_nu is used in the Bentz relation.
    The frequency grid must be sorted in increasing order.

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
    # 1 Angstrom = 1e-8 cm; the default reference wavelength is 5100 A.
    lambda_5100 = cfg["blr_lambda_A"] * 1e-8

    # Compute the corresponding frequency
    # Use nu = c / lambda, with c in cm/s and wavelength in cm.
    nu_5100 = c / lambda_5100

    # Check the frequency range
    # Prevent np.interp from silently returning an endpoint outside the grid.
    if not nu.min() <= nu_5100 <= nu.max():

        raise ValueError(
            "5100 Angstrom is outside the SED frequency range"
        )

    # Interpolate Lnu at 5100 Angstrom
    # Linear interpolation in frequency and L_nu (not logarithmic values).
    # The input frequency array is assumed to be strictly increasing.
    Lnu_5100 = np.interp(
        nu_5100,
        nu,
        Lnu
    )

    # Compute optical luminosity
    # lambda L_lambda = nu L_nu; this quantity has units of erg/s.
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

    # Select the radius prescription independently of the accretion regime.
    radius_mode = cfg["blr_radius_mode"]

    if radius_mode == "fixed":

        # Fixed radius is specified in centimeters, not logarithmic units.
        R_BLR = float(cfg["blr_fixed_radius"])
        # One light-day is the distance traveled by light in 86400 seconds.
        R_lightdays = R_BLR / (c * 86400)

    elif radius_mode == "bentz":

        if not np.isfinite(L5100) or L5100 <= 0:
            raise ValueError("Invalid L5100 luminosity")

        # Coefficients of the empirical Hbeta radius-luminosity relation.
        K = cfg["blr_K"]
        alpha = cfg["blr_alpha"]

        # Bentz et al. (2006), ApJ 644, 133, Eq. (1) and Table 5.
        # R is in light-days and L5100 in erg/s in this calibration.
        # Applying this relation to faint ADAF spectra is an extrapolation
        # that requires physical validation; the code does not test its validity.
        logR_lightdays = K + alpha * np.log10(L5100)
        R_lightdays = 10**logR_lightdays
        # Convert the characteristic reverberation radius to cm for CLOUDY.
        # Using this radius as the illuminated inner boundary is a model assumption.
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
    Identify the source-code version used to construct the grid.

    Input:
        - ROOT: directory containing the six source files.

    Processing:
        - read configuration and physical model source files
        - compute a unique hash from their contents

    Output:
        - configuration signature

    This prevents results obtained using different model
    configurations from being mixed in the same grid.
    """

    # Explicit list: only these six source files contribute to the hash.
    # Main B files and generated simulation outputs are not included.
    files = [

        "config.py",

        "SS.py",

        "ADAF.py",

        "spectrum.py",

        "CLOUDY.py",

        "mainA.py"
    ]

    # SHA-256 fingerprints the exact bytes, including comments and whitespace.
    # It does not fingerprint the CLOUDY executable or its atomic database.
    signature = hashlib.sha256()

    for filename in files:

        # Feed the next component into the same cumulative digest.
        signature.update(
            filename.encode()
        )

        # Feed the next component into the same cumulative digest.
        signature.update(
            (ROOT / filename).read_bytes()
        )

    # Return the hexadecimal representation used in the FITS metadata.
    return signature.hexdigest()


# ============================================================
# 4. CREATE THE ASTROPY TABLE
# ============================================================

def create_grid_table(signature):
    """
    Create an empty Astropy table with one row per future model.

    Input:
        - signature: SHA-256 digest of the Main A source files.

    Processing:
        - define physical and diagnostic columns
        - add intensity and luminosity columns
        - assign physical units
        - store configuration information

    Output:
        - empty Astropy Table
    """

    # Each row represents one (logM, logmdot) combination.
    # Store both physical parameters and diagnostic quantities.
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

    # f8 = 64-bit float; U4 = four-character Unicode string; bool = flag.
    # The order must match column_names exactly.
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


    # Intensities are returned by CLOUDY.py per unit inner area [erg/s/cm^2].
    # Add intensity columns
    for name in LINES:

        column_names.append(
            f"I_{name}"
        )

        column_types.append("f8")


    # Luminosities are returned by CLOUDY.py in erg/s; no extra scaling here.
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

    # COMPLETE tracks grid coverage, not global CLOUDY convergence.
    table.meta["COMPLETE"] = False

    table.meta["NMASS"] = len(LOGM_GRID)

    table.meta["NMDOT"] = len(LOGMDOT_GRID)

    # Record the logarithmic regime transition for downstream interpolation.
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

    Input:
        - table: Astropy Table containing computed models.
        - path: destination FITS file.

    Processing:
        - write the table into a temporary FITS file
        - replace the previous file only after successful writing

    Output:
        - FITS file
    """

    # Accept either a Path object or a path-like string.
    path = Path(path)

    # Write beside the target so a failed write does not replace the checkpoint.
    temporary_path = path.with_name(
        path.stem + "_tmp.fits"
    )

    table.write(

        temporary_path,

        format="fits",

        overwrite=True
    )

    # Replace the target only after Astropy has successfully written the file.
    temporary_path.replace(path)


# ============================================================
# 6. CREATE A UNIQUE CLOUDY DIRECTORY
# ============================================================

def get_cloudy_directory(logM, logmdot, regime):
    """
    Define an unused directory path for a CLOUDY simulation.

    Processing:
        - create the parent directory if necessary
        - append a numerical suffix if a run already exists
        - return the path; CLOUDY.py creates the individual run directory

    Input:
        - logM: logarithmic black-hole mass
        - logmdot: logarithmic accretion rate
        - regime: SS or ADAF

    Output:
        - path of a new simulation directory
    """

    # Keep the raw input/output files separate from the summary FITS grid.
    runs_directory = GRID_DIR / "Cloudy_runs"

    runs_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    # Encode regime and logarithmic parameters in a human-readable directory name.
    name = (
        f"{regime}_"
        f"logM_{logM:.6f}_"
        f"logmdot_{logmdot:.6f}"
    )

    directory = runs_directory / name

    # Avoid overwriting an earlier simulation
    # Preserve previous attempts by appending an incrementing suffix.
    attempt = 2

    while directory.exists():

        directory = runs_directory / (
            f"{name}_attempt_{attempt}"
        )

        attempt += 1

    return directory


# ============================================================
# 6.1 VERIFY AND REUSE AN EXISTING GRID
# ============================================================

SOURCE_FILES = ("config.py", "SS.py", "ADAF.py", "spectrum.py",
                "CLOUDY.py", "mainA.py")


class RemoveDocstrings(ast.NodeTransformer):
    """Ignore documentation changes when comparing executable Python code."""

    def generic_visit(self, node):
        super().generic_visit(node)
        if isinstance(node, (ast.Module, ast.FunctionDef,
                             ast.AsyncFunctionDef, ast.ClassDef)):
            if (node.body and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)):
                node.body.pop(0)
        return node


def executable_tree(source):
    return RemoveDocstrings().visit(ast.parse(source))


def git_output(*args):
    """Read historical source files from the local Git repository."""
    return subprocess.check_output(
        ["git", "-C", str(ROOT), *args], stderr=subprocess.DEVNULL
    )


def find_original_sources(grid_hash):
    """Find a Git revision whose six source files reproduce the FITS hash.

    Never accept a different hash merely because the grid coordinates match.
    The old version must have been committed to Git before it was edited.
    """
    try:
        prefix = git_output("rev-parse", "--show-prefix").decode().strip()
        commits = git_output("log", "--all", "--format=%H", "--",
                             *SOURCE_FILES).decode().splitlines()
        for commit in commits:
            digest = hashlib.sha256()
            sources = {}
            for name in SOURCE_FILES:
                try:
                    content = git_output("show", f"{commit}:{prefix}{name}")
                except subprocess.CalledProcessError:
                    break
                sources[name] = content
                digest.update(name.encode())
                digest.update(content)
            if len(sources) == len(SOURCE_FILES) and digest.hexdigest() == grid_hash:
                return commit, sources
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError("Cannot verify the original grid using Git") from error
    raise RuntimeError(
        "No Git revision reproduces the old FITS CFGHASH. "
        "Restore the original six source files or recover their Git revision "
        "before reusing the grid. No simulations have been started."
    )


def config_values(namespace):
    """Extract settings, excluding only grid coordinates and the backup path."""
    excluded = {
        "LOGM_MIN", "LOGM_MAX", "N_MASS", "LOGM_GRID", "MASS_GRID",
        "LOGMDOT_MIN", "LOGMDOT_MAX", "N_MDOT", "LOGMDOT_GRID", "MDOT_GRID",
        "N_MDOT_ORIGINAL", "LOGMDOT_GRID_ORIGINAL", "LOGMDOT_GRID_NEW",
        "PREVIOUS_GRID_FILE",
    }
    return {key: value for key, value in namespace.items()
            if not key.startswith("_") and key not in excluded
            and not isinstance(value, types.ModuleType) and not callable(value)}


def same_value(a, b):
    """Compare scalar, array, sequence and dictionary settings."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_value(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same_value(x, y) for x, y in zip(a, b))
    return bool(np.array_equal(a, b))


def verify_old_physics(old_table):
    """Verify historical source provenance and unchanged physical settings.

    The historical config is trusted local code from the matching Git revision.
    Compare the actual settings, not formatting or comments.
    """
    old_hash = old_table.meta.get("CFGHASH")
    if not isinstance(old_hash, str) or len(old_hash) != 64:
        raise ValueError("Missing or invalid original CFGHASH")
    commit, sources = find_original_sources(old_hash)
    for name in ("SS.py", "ADAF.py", "spectrum.py", "CLOUDY.py"):
        if ast.dump(executable_tree(sources[name])) != ast.dump(
                executable_tree((ROOT / name).read_bytes())):
            raise ValueError(f"Executable code changed in {name}; cannot reuse grid")

    old_config = {"__file__": str(ROOT / "config.py"), "__name__": "old_config"}
    exec(compile(sources["config.py"], str(ROOT / "config.py"), "exec"), old_config)
    before = config_values(old_config)
    after = config_values(vars(current_config))
    changed = sorted(k for k in before.keys() | after.keys()
                     if k not in before or k not in after
                     or not same_value(before[k], after[k]))
    if changed:
        raise ValueError("Configuration changed beyond the grid: " + ", ".join(changed))

    # Compare the physical calculations in Main A, including the per-model loop.
    def physical_sections(source):
        tree = executable_tree(source)
        functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        loop = next(n for n in functions["main"].body
                    if isinstance(n, ast.For) and isinstance(n.target, ast.Name)
                    and n.target.id == "logM")
        return [ast.dump(functions[k]) for k in
                ("compute_L5100", "compute_BLR_radius", "get_cloudy_directory")]+[ast.dump(loop)]

    if physical_sections(sources["mainA.py"]) != physical_sections(Path(__file__).read_bytes()):
        raise ValueError("Physical calculations in mainA.py changed; cannot reuse grid")

    old_coordinates = {(float(m), float(d)) for m in old_config["LOGM_GRID"]
                       for d in old_config["LOGMDOT_GRID"]}
    if old_coordinates != grid_coordinates(old_table):
        raise ValueError("Old FITS coordinates do not match its historical configuration")
    print("Original grid verified against Git commit:", commit, flush=True)
    return commit


def grid_coordinates(table):
    return {(float(row["logM"]), float(row["logmdot"])) for row in table}


def check_grid_rows(table, expected_models, complete=False):
    """Validate coordinate coverage, schema and basic physical output."""
    template = create_grid_table("")
    if table.colnames != template.colnames:
        raise ValueError("Unexpected FITS table schema")
    coords = grid_coordinates(table)
    if (len(coords) != len(table) or not coords.issubset(expected_models)
            or (complete and (coords != expected_models or not table.meta.get("COMPLETE", False)))):
        raise ValueError("Invalid grid coordinates or completeness flag")
    for key in ("SWITCH", "BLRK", "BLRALPHA", "BLRMODE", "BLRFIX", "RLDUNIT"):
        if table.meta.get(key) != template.meta.get(key):
            raise ValueError(f"Incompatible FITS metadata: {key}")
    if CFG["require_convergence"] and not np.all(table["converged"]):
        raise ValueError("Grid contains non-converged models")
    expected_regime = np.where(np.asarray(table["logmdot"]) < CFG["logmdot_switch"], "ADAF", "SS")
    if not np.array_equal(np.char.strip(np.asarray(table["regime"], dtype=str)), expected_regime):
        raise ValueError("Inconsistent accretion regimes")
    for name in LINES:
        for prefix in ("I_", "L_"):
            col = np.ma.asarray(table[prefix + name], dtype=float).filled(np.nan)
            if not np.all(np.isfinite(col) & (col >= 0)):
                raise ValueError(f"Invalid saved values in {prefix + name}")
    return coords


def seed_extended_grid(old_table, signature, expected_models):
    """Preserve old rows and update metadata for the larger target grid."""
    coords = grid_coordinates(old_table)
    if (not old_table.meta.get("COMPLETE", False) or not coords < expected_models
            or len(coords) != len(old_table)):
        raise ValueError("Old grid must be complete and a strict subset of the new grid")
    nm, nd = (len(np.unique(old_table[key])) for key in ("logM", "logmdot"))
    if (nm * nd != len(old_table) or nm != old_table.meta.get("NMASS")
            or nd != old_table.meta.get("NMDOT")):
        raise ValueError("Original grid is not a complete rectangular grid")
    check_grid_rows(old_table, expected_models)
    commit = verify_old_physics(old_table)
    table = old_table.copy()
    table.meta.update(create_grid_table(signature).meta)
    # Record the provenance of the reused rows separately from the new signature.
    table.meta["PARENTH"] = old_table.meta["CFGHASH"]
    table.meta["PARENTN"] = len(old_table)
    table.meta["PARENTG"] = commit
    return table


def preserve_original_grid():
    """Keep the old final FITS intact until the expanded grid is completed."""
    if GRID_FILE.resolve() == PREVIOUS_GRID_FILE.resolve():
        raise ValueError("Backup and final grid paths must be different")
    if PREVIOUS_GRID_FILE.exists():
        if GRID_FILE.read_bytes() != PREVIOUS_GRID_FILE.read_bytes():
            raise ValueError("Existing backup differs from the original grid; refusing overwrite")
    else:
        # Exclusive creation prevents accidentally replacing a previous backup.
        with GRID_FILE.open("rb") as source, PREVIOUS_GRID_FILE.open("xb") as target:
            shutil.copyfileobj(source, target)


# ============================================================
# 7. MAIN A
# ============================================================

def main():
    """
    Construct the theoretical grid of BLR emission lines.

    Existing compatible checkpoints allow interrupted runs to resume.
    A failed simulation raises an exception; previously saved rows remain
    available for a later restart with the same source-file signature.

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

    # Create the output directory if needed; preserve existing contents.
    GRID_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Compute the signature once for this execution before reading checkpoints.
    signature = configuration_signature()

    # A checkpoint contains all successfully saved models so far.
    partial_file = (
        GRID_DIR / "grid_cloudy_partial.fits"
    )

    total_models = (
        len(LOGM_GRID)
        * len(LOGMDOT_GRID)
    )

    # The Cartesian product defines all requested coordinate pairs.
    # A set enables exact membership and duplicate checks.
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
    # 7.2 CHECK FOR AN EXISTING GRID AND PREPARE EXTENSION
    # --------------------------------------------------------

    old_table = None
    if GRID_FILE.exists():
        existing = Table.read(GRID_FILE)
        if existing.meta.get("CFGHASH") == signature:
            check_grid_rows(existing, expected_models, complete=True)
            print("The theoretical grid already exists. No new simulations required.")
            return existing

        # A different signature is allowed only for a verified grid extension.
        old_table = existing
    elif PREVIOUS_GRID_FILE.exists():
        old_table = Table.read(PREVIOUS_GRID_FILE)

    # --------------------------------------------------------
    # 7.3 LOAD A CHECKPOINT, EXTEND A GRID OR START A NEW GRID
    # --------------------------------------------------------

    if partial_file.exists():
        table = Table.read(partial_file)
        if table.meta.get("CFGHASH") != signature:
            raise ValueError("Partial grid is incompatible with the current configuration")
        completed_models = check_grid_rows(table, expected_models)
        if old_table is not None:
            # Recheck provenance before resuming the extension.
            seed = seed_extended_grid(old_table, signature, expected_models)
            if (table.meta.get("PARENTH") != seed.meta["PARENTH"]
                    or table.meta.get("PARENTN") != len(seed)
                    or not grid_coordinates(seed).issubset(completed_models)):
                raise ValueError("Checkpoint is incompatible with the original grid")
            lookup = {(float(r["logM"]), float(r["logmdot"])): r for r in table}
            for row in seed:
                other = lookup[(float(row["logM"]), float(row["logmdot"]))]
                if any(not same_value(row[name], other[name]) for name in seed.colnames):
                    raise ValueError("Checkpoint changed a reused model")
            if GRID_FILE.exists():
                preserve_original_grid()
        elif "PARENTH" in table.meta:
            raise ValueError("Original grid missing; cannot verify extension checkpoint")
        print(f"Resuming grid: {len(table)} models already completed", flush=True)
    elif old_table is not None:
        table = seed_extended_grid(old_table, signature, expected_models)
        if GRID_FILE.exists():
            preserve_original_grid()
        save_grid(table, partial_file)
        completed_models = grid_coordinates(table)
        print(f"Reusing {len(table)} models from the original grid", flush=True)
    else:
        table = create_grid_table(signature)
        completed_models = set()
        print("Creating a new theoretical grid", flush=True)

    if not CLOUDY_EXE.is_file():
        raise FileNotFoundError(CLOUDY_EXE)

    print(f"Models already available: {len(completed_models)}")
    print(f"New CLOUDY simulations required: {total_models - len(completed_models)}", flush=True)

    # Start measuring the total execution time
    total_start_time = time.perf_counter()

    model_number = 0


    # --------------------------------------------------------
    # 7.4 LOOP OVER BLACK-HOLE MASS AND ACCRETION RATE
    # --------------------------------------------------------

    # Evaluate the Cartesian product; mass is the outer loop.
    for logM in LOGM_GRID:

        for logmdot in LOGMDOT_GRID:

            model_number += 1

            logM = float(logM)

            logmdot = float(logmdot)

            # Use the same coordinate representation as the checkpoint keys.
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

                # Advance to the next grid point without executing CLOUDY again.
                continue


            # Start measuring the model execution time
            model_start_time = time.perf_counter()


            # Convert logarithmic parameters
            # Recover mass in solar masses from log10(M_BH / M_sun).
            M_BH = 10**logM

            # Recover the dimensionless accretion rate from log10(mdot).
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

            # spectrum.py selects ADAF below the threshold and SS otherwise.
            # It returns nu [Hz], L_nu [erg/s/Hz], nu*L_nu [erg/s] and diagnostics.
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

            # Derive the optical continuum luminosity from this model spectrum.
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

            # Evaluate the configured BLR radius prescription for this grid point.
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

            # Assign a fresh directory to preserve previous CLOUDY runs.
            directory = get_cloudy_directory(

                logM,

                logmdot,

                regime
            )

            print("Starting CLOUDY...", flush=True)

            # CLOUDY.py handles SED normalization, input commands, execution,
            # line extraction and intensity-to-luminosity conversion.
            # Main A only receives and stores the returned quantities.
            I_lines, L_lines, cloudy_info = (

                predict_lines_from_cloudy(

                    nu,

                    Lnu,

                    R_BLR,

                    CFG,

                    directory
                )
            )

            # Numerical convergence and successful program termination are distinct.
            # If permitted, retain non-converged luminosities with their explicit flag.
            # This does not establish that the luminosities are physically reliable.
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

            # Integrated continuum luminosity supplied by the CLOUDY interface [erg/s].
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

            # Elapsed wall-clock time includes spectrum generation and CLOUDY processing.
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

            # Collect physical inputs, calculated quantities and diagnostics for one model.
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
            # Append one model only after the required results have been returned.
            table.add_row(row)


            # ------------------------------------------------
            # 7.12 SAVE THE PARTIAL GRID
            # --------------------------------------------------------

            save_grid(

                table,

                partial_file
            )

            # Mark a model as saved only after the checkpoint write succeeds.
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
    # Sort coordinates to make downstream grid construction reproducible.
    table.sort(
        ["logM", "logmdot"]
    )

    # Mark the grid as complete
    # All requested coordinates are present; convergence remains a per-row flag.
    table.meta["COMPLETE"] = True

    # Save the final FITS file
    save_grid(

        table,

        GRID_FILE
    )


    # Remove the partial file only after the final file exists
    # Resume an interrupted calculation rather than rerunning saved models.
    if partial_file.exists():

        # The complete FITS now replaces the role of the checkpoint.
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

    # Display a subset of columns; the full FITS retains all diagnostics.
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

# Run the grid calculation only when this file is executed directly.
if __name__ == "__main__":

    theoretical_grid = main()
