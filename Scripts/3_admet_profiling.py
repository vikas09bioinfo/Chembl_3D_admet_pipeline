#!/usr/bin/env python3
"""
ADMET / drug-likeness profiling of the unique 3D molecules produced by the
ChEMBL pipeline (script 2).

Reads  : <outdir>/08_3D_batches/ligands_3d_*.sdf   (the molecules actually in 3D)
         <outdir>/05_standardised_unique.csv       (activity summary per molecule)
Writes : <outdir>/09_admet/
           09_admet_results.csv       one row per 3D molecule: properties + filters + activity
           09_admet_errors.csv        molecules that failed
           09_admet_summary.json      headline numbers for your README / LinkedIn post
           09_filter_compliance.csv   pass rates per filter
           09_descriptive_stats.csv
           plots/*.png

Run:
  python 3_admet_profiling.py  --outdir  <outdir>   (add --n-jobs N to override; auto-detects PBS NCPUS / CPU affinity otherwise)

Credits
  Property/filter/plot design adapted from the MIT-licensed project
  https://github.com/vikas09bioinfo/ADMET_Prediction_Pipeline (Vikas Yadav).
  Models: Lipinski 2001; Veber 2002; Egan 2000; Ghose 1999; Delaney ESOL 2004;
          Clark 1999 (logBB); PAINS (Baell & Holloway 2010) and Brenk (2008)
          via RDKit FilterCatalog.
"""
from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless (HPC)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors
    from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
except ImportError:
    sys.exit("ERROR: RDKit not found. Activate the correct conda environment.")

log = logging.getLogger("admet")

# Structural alerts (SMARTS). Names are literal: they describe what the pattern matches.
TOXICOPHORES = {
    "Nitro_group":      "[N+](=O)[O-]",
    "Aldehyde":         "[CX3H1](=O)[#6]",
    "Michael_acceptor": "[CX3]=[CX3][CX3]=O",
    "Epoxide":          "[OX2r3]1[#6r3][#6r3]1",
    "Quinone":          "O=C1C=CC(=O)C=C1",
    "Aryl_halide":      "c[F,Cl,Br,I]",
    "Acyl_halide":      "[CX3](=[OX1])[F,Cl,Br,I]",
    "Isocyanate":       "[NX2]=[CX2]=[OX1]",
}

_PATTERNS = {}
_PAINS = None
_BRENK = None


def _init_worker():
    global _PATTERNS, _PAINS, _BRENK
    RDLogger.DisableLog("rdApp.*")
    _PATTERNS = {k: Chem.MolFromSmarts(v) for k, v in TOXICOPHORES.items()}
    p = FilterCatalogParams()
    p.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS)
    _PAINS = FilterCatalog(p)
    b = FilterCatalogParams()
    b.AddCatalog(FilterCatalogParams.FilterCatalogs.BRENK)
    _BRENK = FilterCatalog(b)


# ----------------------------------------------------------------------
def compute_admet(task):
    """task = (chembl_id, smiles). Returns a dict (with 'Error' on failure)."""
    cid, smi = task
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return {"molecule_chembl_id": cid, "Error": "invalid_smiles"}

        mw = Descriptors.MolWt(mol)
        logp = Crippen.MolLogP(mol)
        mr = Crippen.MolMR(mol)
        tpsa = rdMolDescriptors.CalcTPSA(mol)
        hbd = rdMolDescriptors.CalcNumHBD(mol)
        hba = rdMolDescriptors.CalcNumHBA(mol)
        rotb = rdMolDescriptors.CalcNumRotatableBonds(mol)
        arom_rings = rdMolDescriptors.CalcNumAromaticRings(mol)
        aliph_rings = rdMolDescriptors.CalcNumAliphaticRings(mol)
        heavy = mol.GetNumHeavyAtoms()
        arom_atoms = sum(a.GetIsAromatic() for a in mol.GetAtoms())

        # Drug-likeness filters
        lip_viol = int(mw > 500) + int(logp > 5) + int(hbd > 5) + int(hba > 10)
        lipinski = lip_viol <= 1                      # Lipinski 2001 (one violation allowed)
        veber = tpsa <= 140 and rotb <= 10            # Veber 2002
        egan = tpsa <= 131.6 and -1.0 <= logp <= 5.88  # Egan 2000
        ghose = (160 <= mw <= 480 and -0.4 <= logp <= 5.6
                 and 40 <= mr <= 130 and 20 <= heavy <= 70)  # Ghose 1999

        # Delaney ESOL (2004): logS = 0.16 - 0.63 cLogP - 0.0062 MW + 0.066 RB - 0.74 AP
        # RB = rotatable bonds, AP = aromatic proportion (aromatic atoms / heavy atoms)
        ap = arom_atoms / heavy if heavy else 0.0
        logs = 0.16 - 0.63 * logp - 0.0062 * mw + 0.066 * rotb - 0.74 * ap
        if logs < -8:
            sol = "Extremely Low"
        elif logs < -6:
            sol = "Very Low"
        elif logs < -4:
            sol = "Low"
        elif logs < -2:
            sol = "Moderate"
        else:
            sol = "Soluble"

        # Clark (1999) logBB = -0.0148*TPSA + 0.152*cLogP + 0.139  (rough estimate)
        logbb = -0.0148 * tpsa + 0.152 * logp + 0.139
        bbb = "High" if logbb >= 0.3 else ("Medium" if logbb > -1.0 else "Low")

        # Simple passive-absorption heuristic (not a trained model)
        if tpsa > 140 or logp < -2 or logp > 7:
            absorption = "Very Poor"
        elif tpsa <= 60 and logp <= 5:
            absorption = "Good"
        elif tpsa <= 90 and logp <= 5:
            absorption = "Moderate"
        else:
            absorption = "Poor"

        alerts = {k: mol.HasSubstructMatch(p) for k, p in _PATTERNS.items()}
        n_alerts = sum(alerts.values())
        pains = [e.GetDescription() for e in _PAINS.GetMatches(mol)]
        brenk = [e.GetDescription() for e in _BRENK.GetMatches(mol)]

        return {
            "molecule_chembl_id": cid,
            "Molecular_Weight": round(mw, 3), "LogP": round(logp, 3), "TPSA": round(tpsa, 2),
            "HBD": hbd, "HBA": hba, "Rotatable_Bonds": rotb,
            "Aromatic_Rings": arom_rings, "Aliphatic_Rings": aliph_rings,
            "Heavy_Atoms": heavy, "Fraction_CSP3": round(rdMolDescriptors.CalcFractionCSP3(mol), 4),
            "Molar_Refractivity": round(mr, 3),
            "Lipinski_Violations": lip_viol, "Lipinski_Pass": lipinski,
            "Veber_Pass": veber, "Egan_Pass": egan, "Ghose_Pass": ghose,
            "LogS_ESOL": round(logs, 3), "Solubility_Class": sol,
            "Absorption": absorption,
            "LogBB_Clark": round(logbb, 3), "BBB_Penetration": bbb,
            "Toxicophore_Alerts": n_alerts, "Any_Toxicophore": n_alerts > 0,
            "PAINS_Flag": bool(pains), "PAINS_Match": ";".join(pains),
            "Brenk_Flag": bool(brenk), "Brenk_Match": ";".join(brenk),
            **{f"Alert_{k}": v for k, v in alerts.items()},
            "Error": "",
        }
    except Exception as exc:  # noqa: BLE001
        return {"molecule_chembl_id": cid, "Error": f"error:{type(exc).__name__}"}


# ----------------------------------------------------------------------
def detect_n_jobs(requested: int) -> int:
    if requested and requested > 0:
        return requested
    for var in ("NCPUS", "PBS_NCPUS"):
        v = os.environ.get(var, "")
        if v.isdigit() and int(v) > 0:
            return int(v)
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def  read_3d_molecules(sdf_dir: Path):
    """Return [(chembl_id, smiles)] for every molecule written to the 3D SDF batches."""
    files = sorted(sdf_dir.glob("ligands_3d_*.sdf"))
    if not files:
        sys.exit(f"ERROR: no ligands_3d_*.sdf files in {sdf_dir}")
    tasks, seen = [], set()
    for f in files:
        sup = Chem.SDMolSupplier(str(f), removeHs=True)
        for mol in sup:
            if mol is None or not mol.HasProp("CHEMBL_ID"):
                continue
            cid = mol.GetProp("CHEMBL_ID")
            if cid in seen:
                continue
            seen.add(cid)
            # pipeline stores the standardised SMILES; fall back to the 3D mol itself
            smi = mol.GetProp("SMILES") if mol.HasProp("SMILES") else Chem.MolToSmiles(mol)
            tasks.append((cid, smi))
        log.info("  read %s (running total %d)", f.name, len(tasks))
    return tasks


# ----------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------
def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    log.info("  saved %s", path.name)


def make_plots(df: pd.DataFrame, pdir: Path, max_scatter=8000, seed=42):
    pdir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="husl")
    n = len(df)
    sc = df.sample(min(n, max_scatter), random_state=seed)  # readable scatter plots

    # 1 Lipinski
    fig, ax = plt.subplots(2, 2, figsize=(14, 11))
    ax[0, 0].hist(df["Molecular_Weight"].clip(upper=1000), bins=50, color="#4C72B0")
    ax[0, 0].axvline(500, color="crimson", ls="--", label="500 Da"); ax[0, 0].legend()
    ax[0, 0].set(xlabel="Molecular weight (Da, clipped at 1000)", ylabel="Molecules", title="Molecular weight")
    ax[0, 1].hist(df["LogP"].clip(-5, 10), bins=50, color="#55A868")
    ax[0, 1].axvline(5, color="crimson", ls="--", label="LogP 5"); ax[0, 1].legend()
    ax[0, 1].set(xlabel="Crippen LogP (clipped)", ylabel="Molecules", title="Lipophilicity")
    h = ax[1, 0].scatter(sc["HBD"], sc["HBA"], c=sc["Molecular_Weight"].clip(upper=800),
                         cmap="plasma", s=12, alpha=0.5)
    ax[1, 0].axhline(10, color="crimson", ls="--"); ax[1, 0].axvline(5, color="darkorange", ls="--")
    ax[1, 0].set(xlabel="HBD", ylabel="HBA", title=f"HBD vs HBA (random {len(sc):,})")
    plt.colorbar(h, ax=ax[1, 0], label="MW")
    v = {"MW > 500": (df["Molecular_Weight"] > 500).sum(), "LogP > 5": (df["LogP"] > 5).sum(),
         "HBD > 5": (df["HBD"] > 5).sum(), "HBA > 10": (df["HBA"] > 10).sum()}
    bars = ax[1, 1].bar(v.keys(), v.values(), color=["#C44E52", "#E87D4C", "#8FA9D4", "#DD8452"])
    for b, c in zip(bars, v.values()):
        ax[1, 1].text(b.get_x() + b.get_width() / 2, b.get_height(), f"{int(c):,}", ha="center", va="bottom")
    ax[1, 1].set(ylabel="Molecules", title="Lipinski violations per criterion")
    fig.suptitle("Lipinski's Rule of Five", fontsize=15, fontweight="bold")
    _save(fig, pdir / "1_lipinski.png")

    # 2 chemical space
    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    h1 = ax[0].scatter(sc["LogP"], sc["Molecular_Weight"], c=sc["TPSA"].clip(upper=200), cmap="plasma", s=12, alpha=0.5)
    ax[0].axhline(500, color="crimson", ls="--"); ax[0].axvline(5, color="darkorange", ls="--")
    ax[0].set(xlabel="LogP", ylabel="MW (Da)", title="Ro5 space (colour = TPSA)")
    plt.colorbar(h1, ax=ax[0], label="TPSA")
    h2 = ax[1].scatter(sc["LogP"], sc["TPSA"], c=sc["Molecular_Weight"].clip(upper=800), cmap="viridis", s=12, alpha=0.5)
    ax[1].axhline(131.6, color="darkorange", ls="--", label="Egan 131.6")
    ax[1].axhline(140, color="crimson", ls=":", label="Veber 140"); ax[1].legend()
    ax[1].set(xlabel="LogP", ylabel="TPSA", title="Permeability space (colour = MW)")
    plt.colorbar(h2, ax=ax[1], label="MW")
    fig.suptitle("Chemical space", fontsize=14, fontweight="bold")
    _save(fig, pdir / "2_chemical_space.png")

    # 3 drug-likeness
    names = {"Lipinski": "Lipinski_Pass", "Veber": "Veber_Pass", "Egan": "Egan_Pass", "Ghose": "Ghose_Pass"}
    passes = [int(df[c].sum()) for c in names.values()]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 6))
    a1.bar(names.keys(), passes, color="#55A868", label="Pass")
    a1.bar(names.keys(), [n - p for p in passes], bottom=passes, color="#C44E52", label="Fail")
    for i, p in enumerate(passes):
        a1.text(i, p / 2, f"{100 * p / n:.0f}%", ha="center", color="white", fontweight="bold")
    a1.legend(); a1.set(ylabel="Molecules", title="Pass / fail per filter")
    lp = passes[0]
    a2.pie([lp, n - lp], labels=[f"Pass ({lp:,})", f"Fail ({n - lp:,})"], colors=["#55A868", "#C44E52"],
           autopct="%1.1f%%", startangle=90)
    a2.set_title("Lipinski compliance")
    fig.suptitle("Drug-likeness filters", fontsize=14, fontweight="bold")
    _save(fig, pdir / "3_drug_likeness.png")

    # 4 solubility + BBB
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 6))
    so = ["Soluble", "Moderate", "Low", "Very Low", "Extremely Low"]
    c = df["Solubility_Class"].value_counts().reindex(so, fill_value=0)
    a1.bar(c.index, c.values, color=["#2d7d46", "#55A868", "#E8A838", "#DD6B20", "#C44E52"])
    a1.set(title="Aqueous solubility (Delaney ESOL)", ylabel="Molecules"); a1.tick_params(axis="x", rotation=20)
    for b in a1.patches:
        a1.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{int(b.get_height()):,}", ha="center", va="bottom")
    bo = ["High", "Medium", "Low"]
    c = df["BBB_Penetration"].value_counts().reindex(bo, fill_value=0)
    a2.bar(c.index, c.values, color=["#4C72B0", "#729ECE", "#A8C8E8"])
    a2.set(title="BBB penetration (Clark logBB estimate)", ylabel="Molecules")
    for b in a2.patches:
        a2.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{int(b.get_height()):,}", ha="center", va="bottom")
    _save(fig, pdir / "4_solubility_bbb.png")

    # 5 alerts
    cols = [x for x in df.columns if x.startswith("Alert_")]
    cnt = {x[6:].replace("_", " "): int(df[x].sum()) for x in cols}
    cnt["PAINS (RDKit catalog)"] = int(df["PAINS_Flag"].sum())
    cnt["Brenk (RDKit catalog)"] = int(df["Brenk_Flag"].sum())
    cnt = dict(sorted(cnt.items(), key=lambda kv: kv[1], reverse=True))
    fig, ax = plt.subplots(figsize=(9, max(4, len(cnt) * 0.55)))
    bars = ax.barh(list(cnt), list(cnt.values()), color="#C44E52", alpha=0.85)
    for b, val in zip(bars, cnt.values()):
        ax.text(b.get_width(), b.get_y() + b.get_height() / 2, f" {val:,}", va="center")
    ax.invert_yaxis(); ax.set(xlabel="Molecules with alert", title="Structural alert frequency")
    _save(fig, pdir / "5_structural_alerts.png")

    # 6 correlation
    num = ["Molecular_Weight", "LogP", "TPSA", "HBD", "HBA", "Rotatable_Bonds",
           "Aromatic_Rings", "Fraction_CSP3", "LogS_ESOL", "LogBB_Clark"]
    corr = df[num].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, mask=np.triu(np.ones_like(corr, dtype=bool)), annot=True, fmt=".2f",
                cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax)
    ax.set_title("Descriptor correlation matrix", fontweight="bold")
    _save(fig, pdir / "6_correlation.png")

    # 7 potency vs properties (only molecules that have a measured pChEMBL)
    if "pchembl_median" in df.columns and df["pchembl_median"].notna().sum() > 20:
        p = df.dropna(subset=["pchembl_median"])
        fig, ax = plt.subplots(1, 2, figsize=(13, 5))
        ax[0].scatter(p["LogP"], p["pchembl_median"], s=14, alpha=0.5)
        ax[0].set(xlabel="LogP", ylabel="median pChEMBL", title=f"Potency vs LogP (n={len(p):,})")
        ax[1].scatter(p["Molecular_Weight"], p["pchembl_median"], s=14, alpha=0.5, color="#55A868")
        ax[1].set(xlabel="MW", ylabel="median pChEMBL", title="Potency vs MW")
        _save(fig, pdir / "7_potency_vs_properties.png")


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", required=True, help="results folder of the ChEMBL pipeline (contains 08_3D_batches)")
    ap.add_argument("--n-jobs", type=int, default=0)
    ap.add_argument("--skip-plots", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    out = Path(args.outdir)
    adir = out / "09_admet"
    adir.mkdir(parents=True, exist_ok=True)
    n_jobs = detect_n_jobs(args.n_jobs)
    t0 = time.time()

    log.info("Reading 3D SDF batches")
    tasks = read_3d_molecules(out)
 
    log.info("%d unique 3D molecules found | using %d workers", len(tasks), n_jobs)

    with mp.Pool(n_jobs, initializer=_init_worker) as pool:
        rows = pool.map(compute_admet, tasks, chunksize=200)
    res = pd.DataFrame(rows)
    errs = res[res["Error"] != ""][["molecule_chembl_id", "Error"]]
    errs.to_csv(adir / "09_admet_errors.csv", index=False)
    ok = res[res["Error"] == ""].drop(columns="Error").reset_index(drop=True)

    # attach SMILES, InChIKey and activity summary from the pipeline table
    std_csv = out / "05_standardised_unique.csv"
    if std_csv.exists():
        std = pd.read_csv(std_csv)
        ok = std.drop(columns=[c for c in std.columns if c in ok.columns and c != "molecule_chembl_id"]) \
                .merge(ok, on="molecule_chembl_id", how="inner")
    ok.to_csv(adir / "09_admet_results.csv", index=False)
    log.info("ADMET computed for %d molecules (%d errors)", len(ok), len(errs))

    # summaries
    flags = ["Lipinski_Pass", "Veber_Pass", "Egan_Pass", "Ghose_Pass", "Any_Toxicophore", "PAINS_Flag", "Brenk_Flag"]
    comp = pd.DataFrame({"filter": flags, "n_true": [int(ok[f].sum()) for f in flags]})
    comp["percent"] = (100 * comp["n_true"] / len(ok)).round(1)
    comp.to_csv(adir / "09_filter_compliance.csv", index=False)
    num = ["Molecular_Weight", "LogP", "TPSA", "HBD", "HBA", "Rotatable_Bonds", "Aromatic_Rings",
           "LogS_ESOL", "LogBB_Clark"]
    ok[num].describe().round(2).T.to_csv(adir / "09_descriptive_stats.csv")
    summary = {
        "molecules_profiled": int(len(ok)), "errors": int(len(errs)),
        "filter_pass_or_flag_percent": dict(zip(comp["filter"], comp["percent"])),
        "all_four_druglike_filters_pass": int(ok[["Lipinski_Pass", "Veber_Pass", "Egan_Pass", "Ghose_Pass"]].all(axis=1).sum()),
        "clean_no_pains_no_toxicophore": int((~ok["PAINS_Flag"] & ~ok["Any_Toxicophore"]).sum()),
        "runtime_min": round((time.time() - t0) / 60, 1),
    }
    (adir / "09_admet_summary.json").write_text(json.dumps(summary, indent=2))
    log.info(json.dumps(summary))

    if not args.skip_plots:
        log.info("Generating plots")
        make_plots(ok, adir / "plots")
    log.info("DONE in %.1f min -> %s", (time.time() - t0) / 60, adir.resolve())


if __name__ == "__main__":
    main()
