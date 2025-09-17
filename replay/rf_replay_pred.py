#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, time, csv, argparse

LOG_DIR = "/home/suresh/traffic_logs"
RF_DIR  = os.path.join(LOG_DIR, "rf_logs")
SRC     = os.path.join(RF_DIR, "predictions_src.csv")
DEST    = os.path.join(RF_DIR, "predictions.csv")

def replay(rows_per_sec: int, loop: bool, truncate: bool):
    if not os.path.exists(SRC):
        raise FileNotFoundError(f"Missing source: {SRC}")

    # Read header once
    with open(SRC, "r", newline="") as fsrc:
        rdr = csv.reader(fsrc)
        header = next(rdr)

    while True:
        with open(SRC, "r", newline="") as fsrc, open(DEST, "w" if truncate else "a", newline="") as fdst:
            rdr = csv.reader(fsrc)
            src_header = next(rdr)
            # fresh header if truncating or empty dest
            if truncate or os.path.getsize(DEST) == 0:
                csv.writer(fdst).writerow(src_header)

            batch, written = [], 0
            for row in rdr:
                batch.append(row)
                if len(batch) >= rows_per_sec:
                    csv.writer(fdst).writerows(batch)
                    fdst.flush()
                    written += len(batch)
                    print(f"[replay] wrote {written} rows (sleep 1s)")
                    batch.clear()
                    time.sleep(1)

            if batch:
                csv.writer(fdst).writerows(batch)
                fdst.flush()
                written += len(batch)
                print(f"[replay] wrote {written} rows (end of file)")

        if not loop:
            break
        truncate = True  # next loop: start fresh

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows_per_sec", type=int, default=10000)
    ap.add_argument("--loop", action="store_true", default=True)
    ap.add_argument("--truncate", action="store_true", default=True)
    args = ap.parse_args()
    replay(args.rows_per_sec, args.loop, args.truncate)