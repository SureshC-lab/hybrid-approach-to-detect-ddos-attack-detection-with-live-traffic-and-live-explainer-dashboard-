# Hybrid DDoS Detection (CNN + RF / XGBoost) — End‑to‑End

> Production‑style repository generated from your working project: training, evaluation, Mininet + POX data generation, live inference, SHAP explainers, and Dash SOC dashboards.

## Highlights
- **Three model tracks**: Baseline CNN, Hybrid CNN→RandomForest, Hybrid CNN→XGBoost.
- **Live pipeline**: Mininet fat‑tree + POX controller → `live_traffic.csv` → model inference → `predictions.csv` → SHAP at tail → real‑time Dash SOC.
- **Reproducible**: requirements, runbooks, and folderized scripts identical to your originals.
- **Large artifacts** stored externally — add your Drive/Cloud links below.

## Repo layout
```
hybrid-ddos-detection/
├─ README.md
├─ LICENSE
├─ requirements.txt
├─ .gitignore
├─ docs/
│  └─ RUNBOOK.md
├─ mininet/
│  └─ fat_tree_topology.py
├─ pox_controller/
│  ├─ my_ddos_controller_rf.py
│  ├─ xgb_my_ddos_controller.py
│  └─ *_notes.txt
├─ live_inference/
│  ├─ rf_live_inference_cnn_rf.py
│  ├─ xgb_live_inference_cnn_xgb.py
│  └─ cnn_for_mininet_inference.py
├─ shap/
│  ├─ rf_shap_worker.py
│  └─ xgb_shap_worker.py
├─ replay/
│  ├─ rf_replay_pred.py
│  └─ xgb_replay_pred.py
├─ dashboards/
│  ├─ rf_live_soc_dashboard.py
│  └─ xgb_live_soc_dashboard.py
├─ models/
│  ├─ baseline_cnn/
│  │  ├─ best_low_overfit_cnn_model.(keras|h5)
│  │  ├─ very_final_evaluate_testing_strong_regularized_cnn.py
│  │  ├─ mininet_cnn_training_log.csv
│  │  └─ full_epoch_log_low_overfit.csv
│  ├─ hybrid_cnn_rf/
│  │  ├─ very_final_strict_overfitting_controlled_Hybrid_CNN_RF_model.py
│  │  ├─ very_final_updated_hybrid_CNN_RF_model.pkl
│  │  └─ per_class_accuracy_test.csv
│  └─ hybrid_cnn_xgb/
│     ├─ final_hybrid_cnn_xgb_model.(json|pkl)
│     ├─ final_hybrid_CNN_XGBoost_model.py
│     ├─ final_hybrid_CNN_XGBoost_test_validate.py
│     ├─ new_updated_final_hybrid_cnn_xgboost.py
│     └─ roc_auc_precision.py
├─ traffic_logs/
│  ├─ rf_logs/.gitkeep
│  └─ xgb_logs/.gitkeep
└─ artifacts/  # plots, screenshots, dashboards
```

> **Note**: large CSV/Parquet artifacts are intentionally ignored by `.gitignore`. Add cloud links below and keep binaries out of Git history (see docs on large files and Git LFS).

### Add your data links here
- RF pipeline logs (live & predictions): **PLACE LINK** (e.g., Google Drive or S3)
- XGB pipeline logs (live & predictions): **PLACE LINK**
- SHAP parquet tails: **PLACE LINK**
- Trained models (optionally publish via GitHub Releases): **PLACE LINK**

## Environment
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Quickstart (live SOC)
See full step‑by‑step in `docs/RUNBOOK.md`. TL;DR for RF track:

1) **POX controller** (new terminal, inside pox src):
```bash
./pox.py openflow.discovery openflow.spanning_tree ext.my_ddos_controller_rf
```

2) **Mininet fat‑tree**:
```bash
sudo mn --custom mininet/fat_tree_topology.py \
  --topo mytopo --controller=remote,ip=127.0.0.1,port=6633 --link tc
# (optional) iperf generators: h1 iperf -s &; h2 iperf -c h1 -t 30 &; etc.
```

3) **Model live inference** (RF track):
```bash
python live_inference/rf_live_inference_cnn_rf.py
```

4) **SHAP tail worker**:
```bash
python shap/rf_shap_worker.py
```

5) **Dash SOC**:
```bash
python dashboards/rf_live_soc_dashboard.py
# open http://127.0.0.1:8050
```

Use analogous `xgb_*.py` for the XGBoost track.

## Training & evaluation
- **Baseline CNN** under `models/baseline_cnn`: training logs, best model, confusion matrix.
- **Hybrid CNN→RF** and **CNN→XGB**: feature extraction from penultimate CNN layer, classical model fitting, and evaluation scripts. See plots under `artifacts/`.

## Notes
- The development Dash server shows a warning; for production, run behind a WSGI server.
- Keep **>100MB** data out of the repo (use Git LFS or an external store).

---

**Credits & License**: Permission Required License (see `LICENSE`). **Name**`Suresh Chaudhary`.
**Contact**: cchaudhary.sc@gmail.com