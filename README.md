# DLC Assignment 1 — CIC-IDS2017: leakage-free split, baselines and a residual MLP

## Files
| Path | What it is |
|---|---|
| `assignment1.ipynb` | Main deliverable: executed notebook with all outputs (Parts A–D) |
| `assignment1.py` | Same code as a plain script (percent-cell format); the notebook is generated from it |
| `make_notebook.py` | Converts `assignment1.py` into `assignment1.ipynb` |
| `outputs/results.json` | Every number quoted in the report |
| `outputs/figures/` | All figures (200 dpi) |
| `outputs/feature_decisions.csv` | Dropped / retained decision for every column |
| `outputs/leakage_audit.csv` | Per-feature separability and burst-dependence scores |
| `report/report.pdf` | Assignment report (A4) |
| `report/slides.pptx`, `report/slides.pdf` | Defence presentation (15 slides on the course template, built by `report/build_pptx.py`) |

## Dataset
CIC-IDS2017 `GeneratedLabelledFlows.zip` (official CSVs with Flow ID, IPs, ports, Timestamp),
284 MB zipped, 8 daily CSV files, 3,119,345 lines including 288,602 empty padding rows.
Source: Canadian Institute for Cybersecurity, UNB (https://www.unb.ca/cic/datasets/ids-2017.html).
The UNB download page requires a registration form, so the zip was taken from the public
mirror https://huggingface.co/datasets/bencorn/CICIDS2017 (`csvs/GeneratedLabelledFlows.zip`).
Unzip it so that the CSVs are in `data/raw/TrafficLabelling /` (the folder name in the zip ends with a space).

## Reproduce
```
pip install torch scikit-learn pandas numpy matplotlib seaborn nbformat nbclient ipykernel
python make_notebook.py
python -m jupyter execute assignment1.ipynb      # or run assignment1.py directly
python report/build_report.py                    # report.pdf (HTML printed to PDF with Microsoft Edge)
python report/build_pptx.py                      # slides.pptx from report/assets/template.pptx
```
`FAST=1 python assignment1.py` runs a 5% debug sample in a few minutes (not used for reported numbers).
Full run: about 1–1.5 h on an AMD Ryzen 7 5800H (16 threads, 32 GB RAM), CPU-only PyTorch.
