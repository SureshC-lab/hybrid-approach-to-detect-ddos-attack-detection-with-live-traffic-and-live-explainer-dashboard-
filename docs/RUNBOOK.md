# Runbook

This document collects working commands from your sessions (RF and XGB tracks).

## RF track
### POX
```bash
./pox.py openflow.discovery openflow.spanning_tree ext.my_ddos_controller_rf
```
### Mininet
```bash
sudo mn --custom mininet/fat_tree_topology.py --topo mytopo --controller=remote,ip=127.0.0.1,port=6633 --link tc
mininet> pingall
# iperf examples
mininet> h1 iperf -s &
mininet> h2 iperf -c h1 -t 30 &
mininet> h3 iperf -c h1 -u -b 5M -t 30 &
mininet> h4 iperf -c h1 -u -b 200M -t 30 &
```
### Live inference & SHAP
```bash
python live_inference/rf_live_inference_cnn_rf.py --mode once --window 200000
python shap/rf_shap_worker.py --mode once --window 8000
```
### Dashboard
```bash
python dashboards/rf_live_soc_dashboard.py --src ~/traffic_logs/rf_logs/predictions.csv --shap ~/traffic_logs/rf_logs/shap_recent.parquet --tail 5000 --refresh_ms 1500 --threshold 0.5
```

## XGB track
```bash
python live_inference/xgb_live_inference_cnn_xgb.py --mode live --alpha 0.5 --xgb models/hybrid_cnn_xgb/final_hybrid_cnn_xgb_model.json
python shap/xgb_shap_worker.py --mode live --window 10000 --src ~/traffic_logs/xgb_logs/predictions.csv --out ~/traffic_logs/xgb_logs/shap_recent.parquet
python dashboards/xgb_live_soc_dashboard.py --src ~/traffic_logs/xgb_logs/predictions.csv --shap ~/traffic_logs/xgb_logs/shap_recent.parquet --tail 5000 --refresh_ms 1500 --threshold 0.5
```

## Baseline CNN evaluation
```bash
python models/baseline_cnn/very_final_evaluate_testing_strong_regularized_cnn.py
```

## Replay utilities
```bash
python replay/rf_replay_pred.py --src ~/traffic_logs/rf_logs/predictions_src.csv --dest ~/traffic_logs/rf_logs/predictions.csv --rows_per_sec 20000 --truncate_dest --loop
python replay/xgb_replay_pred.py --src ~/traffic_logs/xgb_logs/predictions_src.csv --dest ~/traffic_logs/xgb_logs/predictions.csv --rows_per_sec 20000 --truncate_dest --loop
```
