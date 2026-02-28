from __future__ import annotations
import argparse, time
from pathlib import Path
import pandas as pd

from .utils import load_config, save_json, now_ts
from .db import DbConfig, make_engine, fetch_candles
from .analysis import add_features, resample_timeframe, correlation_table, lag_correlation, rolling_correlations

def parse_args():
    ap = argparse.ArgumentParser(description="Continuous ETHUSD candles analyzer (PostgreSQL)")
    ap.add_argument("--config", required=True, help="Path to config.yaml")
    return ap.parse_args()

def write_all(tf: str, df_feat: pd.DataFrame, out_dir: Path, horizons, lag_range: int, roll_windows):
    summary = {
        "timeframe": tf,
        "rows": int(len(df_feat)),
        "start": df_feat["market_time"].min(),
        "end": df_feat["market_time"].max(),
        "latest_close": float(df_feat["close"].iloc[-1]),
        "latest_score": float(df_feat["score"].iloc[-1]),
        "buyers_plus_sellers_mean_abs_diff": float((df_feat["buyers_pct"] + df_feat["sellers_pct"] - 100.0).abs().mean()),
    }
    save_json(out_dir / f"summary_{tf}.json", summary)

    corr = correlation_table(df_feat, horizons=horizons)
    corr.to_csv(out_dir / f"corr_{tf}.csv", index=False)

    lag = lag_correlation(df_feat, horizon=1, feature="score", lag_range=lag_range)
    lag.to_csv(out_dir / f"lagcorr_{tf}.csv", index=False)

    roll = rolling_correlations(df_feat, horizon=1, feature="score", windows=roll_windows)
    roll.to_csv(out_dir / f"rollingcorr_{tf}.csv", index=False)

    print(f"[saved] {tf}: summary/corr/lagcorr/rollingcorr")

def run_analysis_snapshot(df_1m: pd.DataFrame, out_dir: Path, z_window: int, horizons, lag_range: int, roll_windows, resamples):
    df1 = df_1m[["market_time","close","vol","buyers_pct","sellers_pct"]].copy()
    df1_feat = add_features(df1, z_window=z_window).dropna(subset=["fwd_ret_1"])
    write_all("1m", df1_feat, out_dir, horizons, lag_range, roll_windows)

    for rule in resamples:
        dfr = resample_timeframe(df1, rule)
        dfr_feat = add_features(dfr, z_window=z_window).dropna(subset=["fwd_ret_1"])
        tf_label = rule.replace("min", "m")
        write_all(tf_label, dfr_feat, out_dir, horizons, lag_range, roll_windows)

def main():
    args = parse_args()
    cfg = load_config(args.config)

    db_cfg = DbConfig(
        host=cfg.db.get("host","localhost"),
        port=int(cfg.db.get("port",5432)),
        database=cfg.db.get("database",""),
        username=cfg.db.get("username",""),
        password=str(cfg.db.get("password","")),
    )
    engine = make_engine(db_cfg)

    table = cfg.table
    cols = cfg.columns
    epic_value = cfg.filters.get("epic","ETHUSD")

    poll_seconds = int(cfg.stream.get("poll_seconds", 10))
    history_hours = int(cfg.stream.get("history_hours", 24))
    max_bars = int(cfg.stream.get("max_bars", 20000))
    save_every = int(cfg.stream.get("save_every_seconds", 60))

    z_window = int(cfg.analysis.get("z_window", 50))
    roll_windows = list(cfg.analysis.get("rolling_corr_windows", [20, 50]))
    lag_range = int(cfg.analysis.get("lag_range", 12))
    horizons = list(cfg.analysis.get("forward_horizons", [1, 2]))
    resamples = list(cfg.analysis.get("resample_timeframes", ["5min", "15min"]))

    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    start_ts = pd.Timestamp.now("UTC") - pd.Timedelta(hours=history_hours)
    df = fetch_candles(engine, table, cols, epic_value=epic_value, start_ts=start_ts)

    if df.empty:
        print("No rows found on startup. Check table/columns/epic filter.")
    else:
        print(f"Startup loaded rows: {len(df)}  range: {df.market_time.min()} -> {df.market_time.max()}")

    last_save = now_ts()

    try:
        while True:
            last_time = df.market_time.max() if not df.empty else None
            new_df = fetch_candles(engine, table, cols, epic_value=epic_value, start_ts=start_ts, last_only_newer_than=last_time) if last_time is not None else df

            if not new_df.empty and (last_time is None or len(new_df) > 0):
                if last_time is not None:
                    df = pd.concat([df, new_df], ignore_index=True)
                df = df.drop_duplicates(subset=["market_time"], keep="last").sort_values("market_time").reset_index(drop=True)
                if len(df) > max_bars:
                    df = df.iloc[-max_bars:].reset_index(drop=True)
                if last_time is not None and len(new_df)>0:
                    print(f"+{len(new_df)} new rows | total={len(df)} | last={df.market_time.max()}")

            tnow = now_ts()
            if (tnow - last_save) >= save_every and not df.empty:
                last_save = tnow
                run_analysis_snapshot(df, out_dir, z_window, horizons, lag_range, roll_windows, resamples)

            time.sleep(poll_seconds)
    except KeyboardInterrupt:
        print("\nStopped by user (Ctrl+C).")

if __name__ == "__main__":
    main()
