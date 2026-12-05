#!/usr/bin/env python3
"""
STEP 1 of 3 - Download bioactivity data for one ChEMBL target
=============================================================

WHAT THIS SCRIPT DOES (in plain words)
--------------------------------------
ChEMBL is a public database of molecules and their measured biological
activity (for example, how strongly a compound inhibits a protein).
This script connects to the ChEMBL web service (its "REST API"), asks for ALL
activity records of one target protein (example: CHEMBL360), and saves them
in one CSV table. The table is the input for Step 2.

Why a script instead of clicking "download" on the website?
Anyone can repeat the exact same download with one command, and the script
also records the ChEMBL release version and the date (important in science,
because ChEMBL is updated regularly and numbers can change between releases).

WHAT YOU NEED
-------------
  * Python 3.9+ and the 'requests' package:   pip install requests
  * An internet connection (the data is fetched live from ChEMBL).

HOW TO RUN (example)
--------------------
  python 1_download_chembl_activities.py --target CHEMBL360 --outdir data

  Quick test (only 500 records):
  python 1_download_chembl_activities.py --target CHEMBL360 --outdir data --max-records 500

  Only one kind of measurement (e.g. MIC):
  python 1_download_chembl_activities.py --target CHEMBL360 --outdir data --standard-type MIC

OUTPUT FILES (in --outdir)
--------------------------
  <TARGET>_activities.csv       one row per activity record, ';'-separated
  <TARGET>_download_info.json   target, ChEMBL release, download date, number of records
                                (copy these into your README so others can reproduce)

The column names (Molecule ChEMBL ID, Smiles, pChEMBL Value, ...) match the
ChEMBL website export, so Step 2 finds them automatically.

DATA LICENCE
------------
ChEMBL data is licensed CC BY-SA 3.0. If you share results, credit ChEMBL and
state the release version.

NOTE ABOUT RECORD COUNTS
------------------------
A fresh download can contain slightly different numbers than a file you
downloaded earlier by hand (different ChEMBL release or filters). Always
report the numbers from the run you actually used.
"""
# Allows modern type hints (like "int | None") on older Python versions.
from __future__ import annotations

# ---- Standard library (comes with Python) ------------------------------------
import argparse                          # read options typed on the command line
import csv                               # write the CSV file
import json                              # write the small info file
import sys                               # stop with an error message / read command-line words
import time                              # short pauses between requests
from datetime import datetime, timezone  # date and time of the download
from pathlib import Path                 # file and folder paths

# ---- Third-party library ------------------------------------------------------
# 'requests' is the standard Python tool for talking to web services.
# If it is not installed we stop with a clear instruction.
try:
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
except ImportError:
    sys.exit("ERROR: 'requests' is required (pip install requests).")

# ---- Web addresses of the ChEMBL service -------------------------------------
BASE = "https://www.ebi.ac.uk"
API = f"{BASE}/chembl/api/data"

# ------------------------------------------------------------------------------
# Which information to keep. Left side = name used by the ChEMBL API,
# right side = column name in our CSV (same as the ChEMBL website export).
# The ORDER here is the column order in the CSV file.
# ------------------------------------------------------------------------------
COLUMNS = {
    "molecule_chembl_id": "Molecule ChEMBL ID",     # unique ID of the molecule
    "canonical_smiles": "Smiles",                    # molecule structure as text
    "pchembl_value": "pChEMBL Value",                # -log10(potency); higher = stronger
    "standard_type": "Standard Type",                # kind of measurement: IC50, MIC, Ki ...
    "standard_relation": "Standard Relation",        # =, <, > (exact value or a limit)
    "standard_value": "Standard Value",              # the measured number
    "standard_units": "Standard Units",              # nM, uM, ...
    "activity_comment": "Activity Comment",
    "assay_chembl_id": "Assay ChEMBL ID",            # which experiment
    "assay_type": "Assay Type",
    "target_chembl_id": "Target ChEMBL ID",          # which protein/organism was tested
    "target_pref_name": "Target Name",
    "document_chembl_id": "Document ChEMBL ID",      # which paper/source
    "data_validity_comment": "Data Validity Comment",
    "potential_duplicate": "Potential Duplicate",
    "activity_id": "Activity ID",
}


def make_session() -> requests.Session:
    """Create a web 'session' that retries automatically.
    If the server is busy or briefly unreachable, it waits and tries again
    (up to 6 times, waiting longer each time) instead of crashing."""
    s = requests.Session()
    retry = Retry(total=6, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504])
    s.mount("https://", HTTPAdapter(max_retries=retry))
    # Tell the server we want the answer in JSON format.
    # (A dictionary needs curly brackets { } - the original had them missing,
    #  which caused a SyntaxError.)
    s.headers.update({"Accept": "application/json"})
    return s


def chembl_release(session) -> str:
    """Ask ChEMBL which database version it is serving (e.g. 'ChEMBL_36').
    If that fails we return 'unknown' - the download can still continue."""
    try:
        r = session.get(f"{API}/status.json", timeout=60)
        r.raise_for_status()                              # error if the server said 'failed'
        return str(r.json().get("chembl_db_version", "unknown"))
    except Exception:  # noqa: BLE001
        return "unknown"


def fetch_all(session, params: dict, page_size: int, sleep: float, writer, max_records: int | None):
    """Download every activity record page by page and write it to the CSV.

    ChEMBL returns results in pages (default 1000 per request). Each answer
    contains a 'next' link to the following page; we keep following it until
    there is none left. Returns the number of rows written."""
    url = f"{API}/activity.json"
    query = {**params, "limit": page_size, "offset": 0}   # first page: start at record 0
    n = 0                                                 # rows written so far
    total = None                                          # total rows ChEMBL says exist
    while url:
        r = session.get(url, params=query, timeout=120)
        r.raise_for_status()
        data = r.json()
        meta = data.get("page_meta", {})                  # info about paging and totals
        if total is None:                                 # print the total only once
            total = meta.get("total_count")
            print(f"  ChEMBL reports {total} matching activity records", flush=True)
        for act in data.get("activities", []):
            # Write one CSV row; a missing value (None) becomes an empty cell.
            writer.writerow([("" if act.get(k) is None else act.get(k)) for k in COLUMNS])
            n += 1
            if max_records and n >= max_records:          # used for quick tests
                return n
        print(f"  downloaded {n}/{total}", flush=True)
        nxt = meta.get("next")                            # link to the next page (or None)
        url = f"{BASE}{nxt}" if nxt else None
        query = None   # the 'next' link already contains all parameters, so send none extra
        time.sleep(sleep)                                 # short pause: be polite to the server
    return n


def main():
    # ---- Define the options you can type after the script name ----
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True, help="ChEMBL target ID, e.g. CHEMBL360")
    ap.add_argument("--outdir", default="data", help="folder for the output files (default: data)")
    ap.add_argument("--standard-type", default=None,
                    help="optional filter, e.g. IC50, MIC, Ki (default: all activity types)")
    ap.add_argument("--page-size", type=int, default=1000, help="records per request (default 1000)")
    ap.add_argument("--sleep", type=float, default=0.3, help="pause between pages (be polite to the API)")
    ap.add_argument("--max-records", type=int, default=None, help="stop early (for quick tests)")

    # Convenience for Jupyter / Google Colab: notebooks add their own hidden
    # command-line words, which would confuse argparse. If we detect a notebook,
    # we use fixed example settings instead. On a normal terminal this block is
    # skipped. Change the target / folder below if you run it in a notebook.
    if any("ipykernel" in arg or "colab" in arg for arg in sys.argv):
        args = ap.parse_args(["--target", "CHEMBL360", "--outdir", "data"])
    else:
        args = ap.parse_args()

    # ---- Prepare the output folder and file names ----
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)               # create the folder if it does not exist
    csv_path = out / f"{args.target}_activities.csv"
    info_path = out / f"{args.target}_download_info.json"

    # ---- Build the question we ask ChEMBL ----
    params = {"target_chembl_id": args.target}
    if args.standard_type:
        params["standard_type"] = args.standard_type

    session = make_session()
    release = chembl_release(session)
    print(f"Target {args.target} | ChEMBL release {release}", flush=True)

    # ---- Download and write the CSV ----
    # We first write to a temporary file (.tmp) and rename it at the end, so an
    # interrupted download never leaves a half-finished file that looks complete.
    tmp = csv_path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, delimiter=";", quoting=csv.QUOTE_MINIMAL)   # ';' separator
        writer.writerow(list(COLUMNS.values()))          # header row
        try:
            n = fetch_all(session, params, args.page_size, args.sleep, writer, args.max_records)
        except requests.RequestException as exc:
            sys.exit(f"ERROR: download failed ({type(exc).__name__}: {exc}). "
                     "Check your internet connection and retry.")
    tmp.rename(csv_path)

    # ---- Save a small record of what was downloaded (for reproducibility) ----
    info = {
        "target_chembl_id": args.target,
        "chembl_release": release,
        "download_date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "filters": {k: v for k, v in params.items() if k != "target_chembl_id"},
        "n_activity_records": n,
        "csv": csv_path.name,
        "separator": ";",
        "licence": "ChEMBL data: CC BY-SA 3.0 (https://www.ebi.ac.uk/chembl/)",
    }
    info_path.write_text(json.dumps(info, indent=2))
    print(f"Done: {n} records -> {csv_path}\nMetadata -> {info_path}")


# Run main() only when this file is executed directly.
if __name__ == "__main__":
    main()
