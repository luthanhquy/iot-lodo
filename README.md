# When the Attack Share Changes

Code and per-run results for the paper

> Tran Nguyen Tieu Phung, Tran Nguyen Thuy Linh, Lu Thanh Quy.
> *When the Attack Share Changes: Label-Free Normalization, Feature Gating and Explanation Stability in Leave-One-Network-Out IoT Intrusion Detection.* Submitted to TAIMMA 2027.

Leave-one-network-out evaluation on the four NetFlow v2 datasets (UNSW-NB15, ToN-IoT, BoT-IoT, CSE-CIC-IDS2018) with controlled attack shares, label-free per-network normalizations (`dn_all`, `dn_robust`, `dn_benign`), AdaBN, a gated residual MLP, SHAP stability and feature-removal tests.

## Setup
```bash
conda env create -f environment.yml       # creates env "taimma_p4"
conda activate taimma_p4
```
Data: download NF-UNSW-NB15-v2, NF-ToN-IoT-v2, NF-BoT-IoT-v2 and NF-CSE-CIC-IDS2018-v2 from
https://staff.itee.uq.edu.au/marius/NIDS_datasets/ and extract the CSV files to `DATA_ROOT/netflow_v2/`.

## Reproduce
```bash
bash run_all.sh /path/to/DATA_ROOT        # data preparation + all experiments, about 1.3 h on one RTX 3080
python paired_ci.py                       # Table 6: paired bootstrap intervals
```
Outputs: `results/runs.jsonl` (every run), `results/tables.md`, `results/summary.json`, `results/stability.json`,
`results/features.json` (feature list) and `results/data_stats.json` (flows per dataset and attack family after sampling).
The sampled data (`cache/*.parquet`) are not redistributed; `prepare_data.py` recreates them from the public CSV files.

| Script | Purpose |
|---|---|
| `prepare_data.py` | load, clean and sample NetFlow v2 (cap per attack family, sampling seeds) |
| `models.py` | XGBoost, random forest, MLP, gated residual MLP, AdaBN |
| `lodo.py` | in-domain, LODO, attack-share, gate-strength, feature-removal and stability experiments |
| `make_tables.py`, `paired_ci.py` | paper tables and tests |

## License
MIT for the code. The datasets keep their own licenses.
