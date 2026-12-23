# Datasets

The datasets belong to their authors, so they are linked here instead of being copied.
Download them and place the files at exactly these paths:

| Dataset | Source | Files the code reads |
|---|---|---|
| Lumos5G v1.0 (ACM IMC 2020, CC BY 4.0) | https://lumos5g.umn.edu | `data/Lumos5G-v1.0/Lumos5G-v1.0.csv` |
| SIGCOMM'22 artifact | https://github.com/SIGCOMM22-5GMobility/artifact | `data/artifact-master/data/figure12-scg_mod_bwd_impact/BNL-WLOOP-IPERF.csv`<br>`data/artifact-master/data/figure8-ho_prep_duration/HO-Duration_Combined.csv` |
| Irish 5G production dataset (ACM MMSys 2020) | https://github.com/uccmisl/5Gdataset | `data/5G-production-dataset/Download/Driving/*.csv` (16 files)<br>`data/5G-production-dataset/Download/Static/*.csv` (5 files) |

Then run `python 00_check_setup.py` from the repository root to confirm everything is in place.
`python show_results.py` works without any dataset.
