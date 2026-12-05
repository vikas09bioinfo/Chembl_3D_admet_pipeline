# ChEMBL → 3D Ligands → ADMET Pipeline

A reproducible, three-step Python pipeline that turns the bioactivity data of a ChEMBL target into **clean, unique, energy-minimised 3D ligands** and a **rule-based ADMET / drug-likeness profile**. It runs on a normal computer with Python installed and was tested on ~100,000 molecules.

> **Self-learning project.** I built this to learn cheminformatics and scalable Python workflows. The ADMET part evolved from my earlier small-scale repository, [ADMET_Prediction_Pipeline](https://github.com/vikas09bioinfo/ADMET_Prediction_Pipeline), which I scaled up and connected to a full ChEMBL → 3D workflow.

## Pipeline overview

```
 ChEMBL REST API
       │
       ▼
 [1] 1_download_chembl_activities.py   →  data/<TARGET>_activities.csv
       │
       ▼
 [2] 2_generate_3d_ligands.py          →  unique, standardised molecules
       │                                   (optional drug-like filter)
       │                                →  2D SDF + minimised 3D SDF batches
       ▼
 [3] 3_admet_profiling.py              →  ADMET table, summary JSON, 7 plots
```

| Step | Script | What it does |
|---|---|---|
| 1 | `scripts/1_download_chembl_activities.py` | Downloads all activity records of one ChEMBL target through the REST API and saves the ChEMBL release + date for reproducibility. |
| 2 | `scripts/2_generate_3d_ligands.py` | Finds unique molecules, standardises them (largest fragment, neutralise), removes duplicates by InChIKey, optionally applies a drug-like filter, writes 2D and minimised 3D SDF files in parallel and resumable batches. |
| 3 | `scripts/3_admet_profiling.py` | Calculates properties, Lipinski/Veber/Egan/Ghose rules, ESOL solubility, logBB estimate, structural alerts (custom SMARTS, PAINS, Brenk) and makes plots. |

## Installation

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>

conda env create -f environment.yml
conda activate chembl_env
```

Requires Python 3.10, RDKit, pandas, numpy, matplotlib, seaborn and requests (all in `environment.yml`).

## Quick test (1 minute, no download needed)

A tiny example input is included:

```bash
python scripts/2_generate_3d_ligands.py \
    --input examples/sample_input.csv --outdir test_results \
    --sep ";" --no-api --n-jobs 2

python scripts/3_admet_profiling.py --outdir test_results --n-jobs 2
```

## Full run

```bash
# 1. Download activity data (needs internet)
python scripts/1_download_chembl_activities.py --target CHEMBL360 --outdir data

# 2. Clean molecules and generate 2D/3D SDF files
python scripts/2_generate_3d_ligands.py \
    --input data/CHEMBL360_activities.csv \
    --outdir results --sep ";" --filter-druglike

# 3. ADMET profiling (use the SAME --outdir as step 2)
python scripts/3_admet_profiling.py --outdir results
```

Useful options: `--max-records 500` (step 1, quick test), `--standard-type MIC` (step 1, one assay type), `--batch-size`, `--n-jobs`, `--no-api`, `--force` (step 2), `--skip-plots` (step 3). Run any script with `--help` for the full list.

### Speed and resuming

By default the scripts use **all CPU cores**. On a laptop use `--n-jobs 4` (or similar) to keep the computer responsive. Step 2 is **resumable**: if it is interrupted, run the same command again and finished 3D batches are skipped. The full ~96,000-molecule 3D step takes a while on a laptop; test with `examples/sample_input.csv` or a small `--max-records` download first.

## Output files

Step 2 writes into `--outdir`:

| File | Content |
|---|---|
| `00_audit_summary.json` | record / molecule counts, columns used |
| `02_unique_molecules_all.csv` | one row per ChEMBL ID + activity summary |
| `03_missing_smiles.csv` | IDs without a structure |
| `05_standardised_unique.csv` | cleaned, de-duplicated molecules + properties |
| `05_rejected.csv`, `05_duplicates_merged.csv` | what was removed and why |
| `06_druglike_molecules.csv` | with `--filter-druglike` |
| `07_molecules_2D.sdf` | 2D structures |
| `08_3D_batches/ligands_3d_NNN.sdf` | minimised 3D structures |
| `08_3d_failures.csv` | molecules where 3D generation failed |
| `run_config.json` | settings + software versions |

Step 3 writes into `<outdir>/09_admet/`: `09_admet_results.csv`, `09_admet_summary.json`, `09_filter_compliance.csv`, `09_descriptive_stats.csv` and `plots/*.png`.

## Example results (one real run)

These numbers come from my run on a **manually downloaded ChEMBL activity export** (target `CHEMBL360`). A fresh API download may give slightly different numbers because of the ChEMBL release and filters; step 1 records both in `*_download_info.json`.

| Stage | Molecules |
|---|---|
| Activity records | 209,493 |
| Unique ChEMBL IDs | 106,171 |
| With a SMILES in the CSV | 105,734 (437 without) |
| After standardisation and de-duplication (6 rejected, 68 duplicates) | 105,660 |
| After drug-like filter (MW ≤ 550, LogP ≤ 5.5, HBD ≤ 5, HBA ≤ 10) | 96,612 |
| 3D structures written (53 failed) | **96,559** |

ADMET profile of the 96,559 molecules (calculation time 0.8 min on 24 CPU cores):

| Filter | Result |
|---|---|
| Lipinski / Veber / Egan pass | 99.7% / 98.6% / 98.4% |
| Ghose pass | 83.7% |
| Pass all four drug-likeness filters | 79,730 |
| Flagged by structural alerts (custom) / PAINS / Brenk | 29.3% / 3.8% / 21.1% |
| No PAINS and no structural alert | 66,509 |

Example summary files are in [`examples/`](examples/). Plots are in [`docs/plots/`](docs/plots/).

<!-- After you copy the PNGs into docs/plots/, uncomment these lines:
![Lipinski](docs/plots/1_lipinski.png)
![Chemical space](docs/plots/2_chemical_space.png)
![Drug-likeness](docs/plots/3_drug_likeness.png)
-->

## Limitations (please read before using the results)

- **Few molecules have measured potency.** Only about 1% of the molecules (1,203) have a pChEMBL value, so most are screening hits without a confirmed potency. "Included in ChEMBL" does not mean "potent". Filter on `pchembl_median` / `pchembl_max` in `05_standardised_unique.csv` if you need confirmed actives.
- **The high Lipinski pass rate is expected.** The drug-like filter in step 2 had already selected for these properties. It also removes some natural products and macrocycles.
- **ADMET values are rule-based estimates**, not trained machine-learning models and not experimental data (Lipinski, Veber, Egan, Ghose rules; Delaney ESOL; Clark logBB; PAINS/Brenk catalogs). Use them for filtering and exploration only.
- **`Any_Toxicophore` is conservative.** The `Aryl_halide` pattern matches any aromatic halogen, which many drugs contain.
- **437 molecules had no structure** in the CSV and the ChEMBL lookup that could have recovered them did not connect in my run, so they are not in the results. Some ChEMBL entries genuinely have no structure. Run step 2 without `--no-api` on an internet-connected computer to attempt recovery.
- **Stereochemistry is not enumerated.** If the input SMILES do not define a stereocentre, an arbitrary configuration is used in 3D.
- **3D structures are single force-field-minimised conformers** (MMFF94, or UFF as fallback), not a conformer ensemble. The SDF property `FF_CONVERGED` shows whether the minimisation converged.

## Data availability

Large files are **not** stored in this repository. The activity table is regenerated by step 1, and all other files by steps 2 and 3.

- ChEMBL release used: `Chembl_37`
- Download date: `<fill in>`
- *(Optional)* Generated 3D SDF files: `<Zenodo DOI, if you upload them>`

## Citation and licences

- Code: MIT licence (see `LICENSE`).
- Data: ChEMBL is licensed [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Please cite ChEMBL (Zdrazil et al., *Nucleic Acids Research*, 2024) and state the release version.
- Chemistry toolkit: [RDKit](https://www.rdkit.org).
- Methods: Lipinski 2001; Veber 2002; Egan 2000; Ghose 1999; Delaney 2004 (ESOL); Clark 1999 (logBB); Baell & Holloway 2010 (PAINS); Brenk et al. 2008.

## Author

**<Your Name>** · [LinkedIn](<your-linkedin-url>) · [GitHub](https://github.com/<your-username>)
