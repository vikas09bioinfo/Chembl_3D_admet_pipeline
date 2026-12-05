#!/usr/bin/env python3
"""
STEP 2 of 3 - From ChEMBL activity table to clean, unique, 3D-ready ligands
===========================================================================

WHAT THIS SCRIPT DOES (in plain words)
--------------------------------------
A ChEMBL download is a list of *experiments* (activity records). The same
molecule can appear many times, some rows have no structure, and some
structures are salts or odd fragments. Before we can use the molecules for
docking or other computer work we need to clean them up. This script:

  1. Reads the activity CSV and counts how many UNIQUE molecules there are.
  2. (Optional) Asks the ChEMBL web service for structures that are missing.
  3. Cleans each structure (removes salts, neutralises charges) and removes
     duplicates, so one real molecule = one row.
  4. (Optional) Keeps only "drug-like" molecules (Lipinski-style limits).
  5. Writes 2D structures and energy-minimised 3D structures as SDF files.

It uses all CPU cores in parallel because 3D generation for ~100,000 molecules
is slow on a single core. The 3D step can be re-run safely: batches that are
already finished are skipped.

WHAT YOU NEED
-------------
  * Python 3.9+ with: rdkit, pandas  (requests is optional, for step 2)
    Easiest install:  conda install -c conda-forge rdkit pandas requests
  * The CSV made by script 1 (1_download_chembl_activities.py).

HOW TO RUN (example)
--------------------
  python 2_generate_3d_ligands.py \
      --input  data/CHEMBL360_activities.csv \
      --outdir results \
      --sep ";" \
      --filter-druglike

  Quick test on a small file:  add  --batch-size 50

OUTPUT FILES (all written inside --outdir)
------------------------------------------
  00_audit_summary.json            counts + which columns were used
  02_unique_molecules_all.csv      one row per ChEMBL ID + activity summary
  03_missing_smiles.csv            IDs without a structure (only if any)
  04_api_lookup_results.csv        log of the ChEMBL lookup (only if it ran)
  05_standardised_unique.csv       cleaned, de-duplicated molecules + properties
  05_rejected.csv                  molecules removed during cleaning (with reason)
  05_duplicates_merged.csv         IDs merged because the structure is identical
  06_druglike_molecules.csv        only with --filter-druglike
  07_molecules_2D.sdf              2D structures
  08_3D_batches/ligands_3d_NNN.sdf 3D structures, minimised (+ one .json each)
  08_3d_failures.csv               molecules where 3D generation failed
  08_3d_batch_summary.csv          per-batch counts
  run_config.json                  the settings + software versions of this run

Note: the file numbers go 00, 02, 03... (there is no 01) - that is intentional,
the numbers just show the order of the stages.
"""

# This line lets us write modern type hints (like "int | None") even on older Python.
from __future__ import annotations

# ---- Standard library (comes with Python, nothing to install) ----------------
import argparse                 # reads options typed on the command line (--input ...)
import json                     # writes small summary files in JSON format
import logging                  # prints progress messages with time stamps
import multiprocessing as mp    # runs work on many CPU cores at the same time
import os                       # asks the computer how many CPU cores it has
import sys                      # lets us stop the program with an error message
import time                     # time stamps and pauses
from pathlib import Path        # handles file/folder paths on any operating system

# ---- Third-party libraries (need to be installed) ----------------------------
import pandas as pd             # tables ("DataFrames"), like Excel inside Python

# RDKit is the chemistry toolkit. It reads SMILES, cleans molecules,
# calculates properties and builds 3D coordinates.
# We wrap the import in try/except so a missing install gives a clear message.
try:
    from rdkit import Chem, RDLogger
    from rdkit import __version__ as RDKIT_VERSION
    from rdkit.Chem import AllChem, Crippen, Descriptors, inchi, rdDepictor, rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
except ImportError:
    sys.exit("ERROR: RDKit not found. Activate the correct conda environment.")

# "log" is our progress printer; log.info("text") prints a time-stamped line.
log = logging.getLogger("pipeline")

# ------------------------------------------------------------------------------
# Column names the script will look for in your CSV.
# ChEMBL exports are not always named the same, so we try several spellings.
# ------------------------------------------------------------------------------
ID_CANDIDATES = [
    "molecule_chembl_id", "chembl_id", "molecule_id",
    "molecule chembl id", "chembl molecule id",
]
SMILES_CANDIDATES = [
    "canonical_smiles", "smiles", "canonical smiles",
    "standard_smiles", "molecule_smiles",
]
PCHEMBL_CANDIDATES = ["pchembl_value"]   # pChEMBL = -log10(potency); higher = more potent


# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================
def norm_col(s: str) -> str:
    """Make a column name easy to compare: lower case, symbols -> underscore.
    Example: 'Molecule ChEMBL ID' -> 'molecule_chembl_id'."""
    return "".join(c if c.isalnum() else "_" for c in str(s).strip().lower()).strip("_")


def find_col(columns, candidates, explicit=None):
    """Find which column in the CSV matches one of the candidate names.
    Order: (1) the column the user typed explicitly, (2) an exact match after
    tidying the names, (3) a partial match. Returns None if nothing matches."""
    if explicit:
        if explicit not in columns:
            raise ValueError(f"Column '{explicit}' not found. Available: {list(columns)}")
        return explicit
    norm_map = {norm_col(c): c for c in columns}      # tidy name -> real name
    for cand in candidates:                           # exact matches first
        key = norm_col(cand)
        if key in norm_map:
            return norm_map[key]
    for c in columns:                                 # then partial matches
        if any(norm_col(x) in norm_col(c) for x in candidates):
            return c
    return None


def detect_n_jobs(requested: int) -> int:
    """Decide how many CPU cores (worker processes) to use.
    Priority: the number typed by the user (--n-jobs) -> all cores of this
    computer. Tip: on a laptop use e.g. --n-jobs 4 to keep it responsive."""
    if requested and requested > 0:
        return requested
    try:
        return len(os.sched_getaffinity(0))           # cores this process may use (Linux)
    except AttributeError:                            # macOS / Windows
        return os.cpu_count() or 1


def sd_record(mol, props: dict) -> str:
    """Turn one molecule into the text of one SDF record.
    SDF = a text file format for molecules. We build the text as a string so a
    worker process can send it back to the main process, which writes the file."""
    block = Chem.MolToMolBlock(mol)                   # atoms, bonds, coordinates
    extra = "".join(f">  <{k}>\n{v}\n\n" for k, v in props.items())  # extra labels
    return block + extra + "$$$$\n"                   # "$$$$" ends one record


# ==============================================================================
# WORKER FUNCTIONS - these run on many CPU cores at once (in a "process pool")
# ==============================================================================
# Each worker process keeps its own copy of these settings. They are filled in
# once per worker by _init_worker() below.
_LFC = None            # picks the largest fragment (drops salts / counter-ions)
_UNCHARGER = None      # neutralises charges where possible
_MIN_HEAVY = 5         # minimum number of non-hydrogen atoms
_SEED = 42             # random seed so 3D results are reproducible
_FF_ITERS = 2000       # max steps of energy minimisation


def _init_worker(min_heavy: int, seed: int, ff_iters: int) -> None:
    """Runs once when each worker process starts: sets up its tools."""
    global _LFC, _UNCHARGER, _MIN_HEAVY, _SEED, _FF_ITERS
    RDLogger.DisableLog("rdApp.*")        # silence RDKit warnings (there would be thousands)
    _LFC = rdMolStandardize.LargestFragmentChooser()
    _UNCHARGER = rdMolStandardize.Uncharger()
    _MIN_HEAVY, _SEED, _FF_ITERS = min_heavy, seed, ff_iters


def _standardise_one(task):
    """Clean ONE molecule and calculate basic properties.
    Input : (chembl_id, smiles).
    Output: a dictionary. If something is wrong, 'reason' says why the molecule
    was rejected; if all is fine, 'reason' is empty and the properties are filled."""
    mid, smi = task
    out = {"molecule_chembl_id": mid, "reason": ""}
    try:
        mol = Chem.MolFromSmiles(smi)     # read the SMILES text into a molecule object
        if mol is None:                   # RDKit could not understand the SMILES
            out["reason"] = "invalid_smiles"
            return out
        mol = rdMolStandardize.Cleanup(mol)   # fix common drawing issues (e.g. nitro groups)
        mol = _LFC.choose(mol)                # keep the biggest piece (removes salts like HCl)
        mol = _UNCHARGER.uncharge(mol)        # neutralise (e.g. carboxylate -> acid)

        heavy = mol.GetNumHeavyAtoms()        # atoms other than hydrogen
        if heavy < _MIN_HEAVY:                # too small to be a useful ligand
            out["reason"] = f"fewer_than_{_MIN_HEAVY}_heavy_atoms"
            return out
        if not any(a.GetAtomicNum() == 6 for a in mol.GetAtoms()):   # 6 = carbon
            out["reason"] = "no_carbon"       # not an organic molecule
            return out

        # InChIKey = a short fingerprint of the structure. Identical molecules
        # always give the same key, so we use it to find duplicates.
        key = inchi.MolToInchiKey(mol)
        if not key:
            out["reason"] = "inchikey_failed"
            return out

        # Basic properties (also used later by the drug-like filter)
        out.update({
            "canonical_smiles": Chem.MolToSmiles(mol),             # standard SMILES
            "inchikey": key,
            "heavy_atoms": heavy,
            "mol_wt": round(Descriptors.MolWt(mol), 3),            # molecular weight
            "logp": round(Crippen.MolLogP(mol), 3),                # fat/water preference
            "hbd": rdMolDescriptors.CalcNumHBD(mol),               # H-bond donors
            "hba": rdMolDescriptors.CalcNumHBA(mol),               # H-bond acceptors
            "tpsa": round(rdMolDescriptors.CalcTPSA(mol), 2),      # polar surface area
            "rot_bonds": rdMolDescriptors.CalcNumRotatableBonds(mol),  # flexibility
        })
    except Exception as exc:  # noqa: BLE001
        # One bad molecule must not crash a run of 100,000 - record the error instead.
        out["reason"] = f"error:{type(exc).__name__}"
    return out


def _depict_2d_one(task):
    """Make the 2D drawing coordinates for ONE molecule.
    Returns (id, sdf_text_or_None, reason_if_failed)."""
    mid, smi = task
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return mid, None, "invalid_smiles"
        mol.SetProp("_Name", mid)                 # the molecule's title line in the SDF
        rdDepictor.Compute2DCoords(mol)           # flat (x, y) layout for drawing
        return mid, sd_record(mol, {"CHEMBL_ID": mid, "SMILES": smi}), ""
    except Exception as exc:  # noqa: BLE001
        return mid, None, f"error:{type(exc).__name__}"


def _embed_3d_one(task):
    """Build ONE 3D structure and relax it with a force field.
    Steps: add hydrogens -> generate 3D coordinates (ETKDG) -> minimise energy.
    Returns (id, sdf_text_or_None, reason_if_failed)."""
    mid, smi = task
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return mid, None, "invalid_smiles"
        mol = Chem.AddHs(mol)             # 3D needs explicit hydrogens

        # ETKDGv3 = RDKit's method for generating realistic 3D shapes.
        params = AllChem.ETKDGv3()
        params.randomSeed = _SEED         # same seed -> same result every run
        params.maxIterations = 200
        status = AllChem.EmbedMolecule(mol, params)   # 0 means success
        if status != 0:
            # second try with random starting coordinates (helps for difficult rings)
            params.useRandomCoords = True
            status = AllChem.EmbedMolecule(mol, params)
        if status != 0:
            return mid, None, "embed_failed"

        # Energy minimisation removes strained bond lengths/angles.
        # Result codes: 0 = converged, 1 = not converged yet, -1 = setup failed.
        # MMFF94 is preferred; UFF is the backup for unusual atoms.
        if AllChem.MMFFHasAllMoleculeParams(mol):
            res = AllChem.MMFFOptimizeMolecule(mol, maxIters=_FF_ITERS)
            ff = "MMFF94"
        elif AllChem.UFFHasAllMoleculeParams(mol):
            res = AllChem.UFFOptimizeMolecule(mol, maxIters=_FF_ITERS)
            ff = "UFF"
        else:
            return mid, None, "no_force_field_params"
        if res == -1:
            return mid, None, "ff_setup_failed"

        mol.SetProp("_Name", mid)
        # Extra labels stored inside the SDF so you can see how each 3D structure was made.
        props = {
            "CHEMBL_ID": mid,
            "SMILES": smi,
            "FORCE_FIELD": ff,
            "FF_CONVERGED": "yes" if res == 0 else "no",
        }
        return mid, sd_record(mol, props), ""
    except Exception as exc:  # noqa: BLE001
        return mid, None, f"error:{type(exc).__name__}"


# ==============================================================================
# STAGE 1: AUDIT - count unique molecules and summarise their activity
# ==============================================================================
def stage_audit(df, idc, smic, pcol, outdir: Path):
    """idc / smic / pcol are the names of the ID, SMILES and pChEMBL columns."""
    log.info("STAGE 1: audit and unique molecule extraction")

    # Keep only the 3 columns we need ({...} removes duplicates; "if c" drops None).
    df = df[[c for c in {idc, smic, pcol} if c]].copy()
    df[idc] = df[idc].str.strip()                 # remove accidental spaces
    df[smic] = df[smic].str.strip()
    n_records = len(df)                           # total activity rows (before any filtering)
    df = df[df[idc] != ""]                        # drop rows with no ChEMBL ID

    # Activity summary per molecule. A molecule may have many rows (different
    # assays), so we summarise them: how many, and median/max pChEMBL.
    p = pd.to_numeric(df[pcol], errors="coerce") if pcol else pd.Series(float("nan"), index=df.index)
    summary = (
        pd.DataFrame({"molecule_chembl_id": df[idc], "p": p})
        .groupby("molecule_chembl_id", sort=False)["p"]
        .agg(n_activity_records="size", n_pchembl="count", pchembl_median="median", pchembl_max="max")
        .reset_index()
    )
    if not pcol:
        summary = summary[["molecule_chembl_id", "n_activity_records"]]

    # For each molecule take the first row that has a non-empty SMILES.
    best = (
        df.loc[df[smic] != "", [idc, smic]]
        .drop_duplicates(idc)
        .rename(columns={idc: "molecule_chembl_id", smic: "input_smiles"})
    )
    # One row per unique ChEMBL ID, then attach its SMILES and activity summary.
    ids = df[[idc]].drop_duplicates().rename(columns={idc: "molecule_chembl_id"})
    unique = ids.merge(best, on="molecule_chembl_id", how="left").merge(
        summary, on="molecule_chembl_id", how="left"
    )
    unique["input_smiles"] = unique["input_smiles"].fillna("")   # molecules with no SMILES -> ""

    missing = unique[unique["input_smiles"] == ""]
    unique.to_csv(outdir / "02_unique_molecules_all.csv", index=False)
    if len(missing):
        missing[["molecule_chembl_id"]].to_csv(outdir / "03_missing_smiles.csv", index=False)

    # Save the headline numbers so the run is documented.
    audit = {
        "total_activity_records": n_records,
        "unique_molecule_ids": int(len(unique)),
        "unique_ids_with_smiles": int(len(unique) - len(missing)),
        "unique_ids_missing_smiles": int(len(missing)),
        "id_column_used": idc,
        "smiles_column_used": smic,
        "pchembl_column_used": pcol,
    }
    (outdir / "00_audit_summary.json").write_text(json.dumps(audit, indent=2))
    log.info("  %s", json.dumps(audit))
    return unique


# ==============================================================================
# STAGE 2: RECOVER MISSING STRUCTURES from the ChEMBL web service
# ==============================================================================
def stage_api_retrieve(ids, outdir: Path, batch=50, sleep=0.3):
    """Ask ChEMBL for the SMILES of molecules that had none in the CSV.
    IMPORTANT: this needs internet. If you are offline the lookup fails with a
    ConnectionError and the molecules without a structure are simply left out
    (see 04_api_lookup_results.csv); use --no-api to skip this stage."""
    log.info("STAGE 2: recovering %d missing SMILES from the ChEMBL API", len(ids))
    try:
        import requests
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry
    except ImportError:
        log.warning("  'requests' not installed - skipping API recovery")
        return {}

    # A "session" re-uses the connection; "Retry" automatically tries again
    # (with growing waits) if the server is busy or briefly unavailable.
    session = requests.Session()
    retry = Retry(total=5, backoff_factor=1.5, status_forcelist=[429, 500, 502, 503, 504])
    session.mount("https://", HTTPAdapter(max_retries=retry))
    url = "https://www.ebi.ac.uk/chembl/api/data/molecule.json"

    rows = []
    for i in range(0, len(ids), batch):               # ask for 50 molecules per request
        chunk = ids[i:i + batch]
        got, err = {}, ""
        try:
            r = session.get(url, params={"molecule_chembl_id__in": ",".join(chunk), "limit": batch}, timeout=60)
            r.raise_for_status()                      # raise an error for bad HTTP codes
            for m in r.json().get("molecules", []):
                smi = (m.get("molecule_structures") or {}).get("canonical_smiles") or ""
                got[m["molecule_chembl_id"]] = smi
        except Exception as exc:  # noqa: BLE001
            err = f"error:{type(exc).__name__}"       # remember why it failed
        # Record the outcome for every ID in this chunk (found / no structure / failed).
        for cid in chunk:
            smi = got.get(cid, "")
            status = "found" if smi else ("no_structure" if cid in got else (err or "not_returned"))
            rows.append({"molecule_chembl_id": cid, "retrieved_smiles": smi, "status": status})
        log.info("  API progress: %d/%d", min(i + batch, len(ids)), len(ids))
        time.sleep(sleep)                             # small pause: be polite to the server

    api_df = pd.DataFrame(rows)
    api_df.to_csv(outdir / "04_api_lookup_results.csv", index=False)   # full log of the lookup
    found = api_df[api_df["retrieved_smiles"] != ""]
    log.info("  recovered %d / %d structures", len(found), len(ids))
    return dict(zip(found["molecule_chembl_id"], found["retrieved_smiles"]))   # {id: smiles}


# ==============================================================================
# STAGE 3: STANDARDISE + REMOVE DUPLICATES (by InChIKey)
# ==============================================================================
def stage_standardise(pool, unique, outdir: Path, force: bool):
    """Clean every molecule in parallel, then keep one row per real structure."""
    out_csv = outdir / "05_standardised_unique.csv"
    # Resume feature: if this stage was already done, just load the saved result.
    if out_csv.exists() and not force:
        log.info("STAGE 3: reusing existing %s (use --force to redo)", out_csv.name)
        return pd.read_csv(out_csv, dtype={"molecule_chembl_id": str, "canonical_smiles": str, "inchikey": str})

    log.info("STAGE 3: standardise (cleanup, largest fragment, neutralise) + de-duplicate")
    todo = unique[unique["input_smiles"] != ""]       # only molecules that have a structure
    tasks = list(zip(todo["molecule_chembl_id"], todo["input_smiles"]))

    # pool.imap sends the tasks to all CPU cores and yields results as they finish.
    results = []
    for i, res in enumerate(pool.imap(_standardise_one, tasks, chunksize=200), 1):
        results.append(res)
        if i % 20000 == 0:
            log.info("  standardised %d/%d", i, len(tasks))
    res_df = pd.DataFrame(results)

    # Save the rejected molecules together with the reason, so nothing disappears silently.
    rejected = res_df[res_df["reason"] != ""][["molecule_chembl_id", "reason"]]
    rejected.to_csv(outdir / "05_rejected.csv", index=False)
    ok = res_df[res_df["reason"] == ""].drop(columns="reason")
    ok = ok.astype({"heavy_atoms": int, "hbd": int, "hba": int, "rot_bonds": int})

    # Attach the activity summary, then find molecules with the same InChIKey.
    merged = unique.drop(columns="input_smiles").merge(ok, on="molecule_chembl_id", how="inner")
    dup_mask = merged.duplicated("inchikey", keep="first")    # True = a repeat of an earlier row
    first_id = merged.loc[~dup_mask].set_index("inchikey")["molecule_chembl_id"]
    dups = merged.loc[dup_mask, ["molecule_chembl_id", "inchikey"]].copy()
    dups["duplicate_of"] = dups["inchikey"].map(first_id)     # which ID we kept instead
    dups.to_csv(outdir / "05_duplicates_merged.csv", index=False)

    final = merged.loc[~dup_mask].reset_index(drop=True)      # keep first of each structure
    lead = ["molecule_chembl_id", "canonical_smiles", "inchikey"]
    final = final[lead + [c for c in final.columns if c not in lead]]   # put key columns first
    final.to_csv(out_csv, index=False)

    log.info("  input %d | rejected %d | identical-structure duplicates merged %d | kept %d",
             len(tasks), len(rejected), len(dups), len(final))
    return final


# ==============================================================================
# STAGE 4 (optional): DRUG-LIKE FILTER
# ==============================================================================
def stage_druglike(df, outdir: Path, mw_max, logp_max):
    """Keep molecules inside Lipinski-style limits. Only runs with --filter-druglike.
    NOTE: this also removes natural products / macrocycles that may be real actives."""
    log.info("STAGE 4: drug-like filter (MW<=%s, logP<=%s, HBD<=5, HBA<=10)", mw_max, logp_max)
    keep = (df["mol_wt"] <= mw_max) & (df["logp"] <= logp_max) & (df["hbd"] <= 5) & (df["hba"] <= 10)
    out = df[keep].reset_index(drop=True)
    out.to_csv(outdir / "06_druglike_molecules.csv", index=False)
    log.info("  kept %d / %d", len(out), len(df))
    return out


# ==============================================================================
# STAGE 5: 2D SDF
# ==============================================================================
def stage_2d(pool, df, outdir: Path):
    """Write all 2D structures into one SDF file (useful for viewing/drawing)."""
    log.info("STAGE 5: 2D SDF (%d molecules)", len(df))
    tasks = list(zip(df["molecule_chembl_id"], df["canonical_smiles"]))
    fails, n = [], 0
    with open(outdir / "07_molecules_2D.sdf", "w") as fh:
        for mid, rec, reason in pool.imap(_depict_2d_one, tasks, chunksize=200):
            if rec is None:
                fails.append({"molecule_chembl_id": mid, "reason": reason})
            else:
                fh.write(rec)
                n += 1
    pd.DataFrame(fails, columns=["molecule_chembl_id", "reason"]).to_csv(outdir / "07_2d_failures.csv", index=False)
    log.info("  wrote %d, failed %d", n, len(fails))


# ==============================================================================
# STAGE 6: 3D SDF in batches (parallel + resumable) - the slowest step
# ==============================================================================
def stage_3d(pool, df, outdir: Path, batch_size: int, n_jobs: int, force: bool):
    """Generate 3D structures in batches of `batch_size` molecules per SDF file.
    Batches keep each file small and let us resume after a time-out: if the job
    is killed, re-run the same command and finished batches are skipped."""
    log.info("STAGE 6: minimised 3D SDF (%d molecules, batch size %d)", len(df), batch_size)
    sdf_dir = outdir / "08_3D_batches"
    sdf_dir.mkdir(parents=True, exist_ok=True)       # create the folder if needed

    tasks = list(zip(df["molecule_chembl_id"], df["canonical_smiles"]))
    n_batches = (len(tasks) + batch_size - 1) // batch_size      # round up
    chunksize = max(1, min(50, batch_size // (n_jobs * 4)))      # work handed to a core at once
    t0 = time.time()
    done_now = 0

    for b in range(n_batches):
        sdf_file = sdf_dir / f"ligands_3d_{b + 1:03d}.sdf"       # e.g. ligands_3d_001.sdf
        meta_file = sdf_dir / f"ligands_3d_{b + 1:03d}.json"     # counts + failures of this batch
        # Both files exist only if the batch finished completely -> skip it.
        if sdf_file.exists() and meta_file.exists() and not force:
            log.info("  batch %d/%d already done - skipping", b + 1, n_batches)
            continue

        batch = tasks[b * batch_size:(b + 1) * batch_size]
        # Write to a temporary file first, rename at the end. That way a killed
        # job never leaves a half-written file that looks finished.
        tmp = sdf_file.with_suffix(".sdf.tmp")
        fails, written = [], 0
        with open(tmp, "w") as fh:
            for mid, rec, reason in pool.imap(_embed_3d_one, batch, chunksize=chunksize):
                if rec is None:
                    fails.append({"molecule_chembl_id": mid, "reason": reason})
                else:
                    fh.write(rec)
                    written += 1
        tmp.rename(sdf_file)
        meta_file.write_text(json.dumps(
            {"batch": b + 1, "input": len(batch), "written": written, "failures": fails}))

        # Progress report with a rough estimate of the time left.
        done_now += len(batch)
        rate = done_now / (time.time() - t0)
        remaining = (len(tasks) - (b + 1) * batch_size) / rate if rate else 0
        log.info("  batch %d/%d: wrote %d/%d | %.1f mol/s | ~%.0f min left",
                 b + 1, n_batches, written, len(batch), rate, max(remaining, 0) / 60)

    # Combine the per-batch .json files (includes batches finished in earlier runs).
    summary, fails = [], []
    for meta_file in sorted(sdf_dir.glob("ligands_3d_*.json")):
        m = json.loads(meta_file.read_text())
        summary.append({"batch": m["batch"], "input": m["input"], "written": m["written"],
                        "failed": len(m["failures"]), "file": meta_file.with_suffix(".sdf").name})
        fails.extend(m["failures"])
    pd.DataFrame(summary).to_csv(outdir / "08_3d_batch_summary.csv", index=False)
    pd.DataFrame(fails, columns=["molecule_chembl_id", "reason"]).to_csv(outdir / "08_3d_failures.csv", index=False)
    log.info("  total written %d, failed %d", sum(s["written"] for s in summary), len(fails))


# ==============================================================================
# COMMAND-LINE OPTIONS
# ==============================================================================
def parse_args():
    """Define the options you can type after the script name (see --help)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="ChEMBL activity export (CSV/TSV)")
    ap.add_argument("--outdir", required=True, help="folder for all results (created if missing)")
    ap.add_argument("--sep", default=";", help="column separator of the input file (default ';')")
    ap.add_argument("--id-col", default=None, help="name of the ID column (auto-detected if omitted)")
    ap.add_argument("--smiles-col", default=None, help="name of the SMILES column (auto-detected if omitted)")
    ap.add_argument("--n-jobs", type=int, default=0, help="worker processes (0 = use all CPU cores)")
    ap.add_argument("--no-api", action="store_true", help="skip ChEMBL API recovery of missing SMILES")
    ap.add_argument("--filter-druglike", action="store_true",
                    help="restrict 2D/3D generation to drug-like molecules (full table is still saved in 05_)")
    ap.add_argument("--mw-max", type=float, default=550, help="max molecular weight for --filter-druglike")
    ap.add_argument("--logp-max", type=float, default=5.5, help="max LogP for --filter-druglike")
    ap.add_argument("--min-heavy-atoms", type=int, default=5, help="reject molecules smaller than this")
    ap.add_argument("--batch-size", type=int, default=5000, help="molecules per 3D SDF file")
    ap.add_argument("--seed", type=int, default=42, help="random seed for reproducible 3D coordinates")
    ap.add_argument("--ff-iters", type=int, default=2000, help="max force-field minimisation steps")
    ap.add_argument("--skip-2d", action="store_true", help="do not write the 2D SDF")
    ap.add_argument("--skip-3d", action="store_true", help="do not write the 3D SDFs")
    ap.add_argument("--force", action="store_true", help="ignore existing results and recompute")
    return ap.parse_args()


# ==============================================================================
# MAIN PROGRAM - runs the stages in order
# ==============================================================================
def main():
    args = parse_args()
    # Print progress lines like "21:59:56  Reading ..." to the screen / log file.
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    n_jobs = detect_n_jobs(args.n_jobs)
    t_start = time.time()

    # Save the exact settings and software versions - helps others reproduce the run.
    (outdir / "run_config.json").write_text(json.dumps(
        {**vars(args), "n_jobs_used": n_jobs, "rdkit": RDKIT_VERSION, "python": sys.version.split()[0]}, indent=2))
    log.info("Using %d worker processes | RDKit %s", n_jobs, RDKIT_VERSION)

    # Read the CSV. Everything is read as text (dtype=str) so IDs are never changed.
    # keep_default_na=False is IMPORTANT: it keeps empty cells as "" instead of
    # turning them into NaN, which would later become the text "nan" and hide
    # molecules that really have no SMILES.
    log.info("Reading %s", args.input)
    df = pd.read_csv(args.input, sep=args.sep, dtype=str, keep_default_na=False, low_memory=False)
    df.columns = [c.strip().lstrip("\ufeff") for c in df.columns]    # remove spaces / hidden BOM character

    # Work out which columns hold the molecule ID, the SMILES and the pChEMBL value.
    idc = find_col(df.columns, ID_CANDIDATES, args.id_col)
    smic = find_col(df.columns, SMILES_CANDIDATES, args.smiles_col)
    pcol = find_col(df.columns, PCHEMBL_CANDIDATES)
    if not idc:
        sys.exit("ERROR: cannot find the molecule ID column (use --id-col)")
    if not smic:
        log.warning("No SMILES column detected - all structures must come from the API")
        df["_empty"] = ""
        smic = "_empty"
    log.info("ID column: %s | SMILES column: %s | pChEMBL column: %s", idc, smic, pcol)

    # ---- Stage 1: unique molecules ----
    unique = stage_audit(df, idc, smic, pcol, outdir)
    del df                                           # free memory; the big table is no longer needed

    # ---- Stage 2: fetch missing structures (only if there are any) ----
    missing_ids = unique.loc[unique["input_smiles"] == "", "molecule_chembl_id"].tolist()
    if missing_ids and not args.no_api:
        recovered = stage_api_retrieve(missing_ids, outdir)
        # Fill the gaps: keep the CSV's SMILES if present, else use the downloaded one.
        unique["input_smiles"] = unique.apply(
            lambda r: r["input_smiles"] or recovered.get(r["molecule_chembl_id"], ""), axis=1)
    elif missing_ids:
        log.info("%d molecules have no SMILES and --no-api was set", len(missing_ids))
    else:
        log.info("STAGE 2: no missing SMILES - API recovery not needed")

    # ---- Stages 3-6 share ONE pool of worker processes (one per CPU core) ----
    with mp.Pool(n_jobs, initializer=_init_worker,
                 initargs=(args.min_heavy_atoms, args.seed, args.ff_iters)) as pool:
        std = stage_standardise(pool, unique, outdir, args.force)
        # If the drug-like filter is on, 2D/3D are made only for the filtered molecules.
        work = stage_druglike(std, outdir, args.mw_max, args.logp_max) if args.filter_druglike else std

        if not args.skip_2d:
            stage_2d(pool, work, outdir)
        if not args.skip_3d:
            stage_3d(pool, work, outdir, args.batch_size, n_jobs, args.force)

    log.info("PIPELINE COMPLETED in %.1f min. Results: %s", (time.time() - t_start) / 60, outdir.resolve())


# This block makes main() run only when the file is executed directly
# (not when it is imported from another script).
if __name__ == "__main__":
    main()

