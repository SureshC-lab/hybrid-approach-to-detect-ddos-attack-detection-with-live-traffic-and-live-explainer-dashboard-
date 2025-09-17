#!/usr/bin/env python3
# Replay a static predictions_src.csv into predictions.csv at a target rate

import os, time, argparse, pandas as pd

LOG_DIR  = "/home/suresh/traffic_logs"
XGB_DIR  = os.path.join(LOG_DIR, "xgb_logs")
os.makedirs(XGB_DIR, exist_ok=True)

SRC  = os.path.join(XGB_DIR, "predictions_src.csv")
DEST = os.path.join(XGB_DIR, "predictions.csv")

def replay(src, dest, rows_per_sec=10000, truncate_dest=False, loop=False):
    if truncate_dest or not os.path.exists(dest):
        pd.DataFrame(columns=pd.read_csv(src, nrows=1).columns).to_csv(dest, index=False)

    while True:
        df = pd.read_csv(src, chunksize=rows_per_sec)
        wrote_any = False
        for chunk in df:
            chunk.to_csv(dest, mode="a", header=False, index=False)
            wrote_any = True
            time.sleep(1.0)
        if not wrote_any:
            time.sleep(1.0)
        if not loop:
            break

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src",  default=SRC)
    ap.add_argument("--dest", default=DEST)
    ap.add_argument("--rows_per_sec", type=int, default=10000)
    ap.add_argument("--truncate_dest", action="store_true")
    ap.add_argument("--loop", action="store_true")
    args = ap.parse_args()
    replay(args.src, args.dest, args.rows_per_sec, args.truncate_dest, args.loop)