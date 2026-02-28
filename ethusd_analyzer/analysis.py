from __future__ import annotations
from typing import List
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

def rolling_z(series: pd.Series, window: int) -> pd.Series:
    mu = series.rolling(window, min_periods=window).mean()
    sd = series.rolling(window, min_periods=window).std(ddof=0)
    z = (series - mu) / sd
    z = z.replace([np.inf, -np.inf], np.nan)
    return z.where(sd > 0).fillna(0.0)

def add_features(df: pd.DataFrame, z_window: int) -> pd.DataFrame:
    out = df.copy()
    out["imbalance"] = out["buyers_pct"] - out["sellers_pct"]
    out["imb_change"] = out["imbalance"].diff()
    out["log_ret"] = np.log(out["close"]).diff()

    vol_log = np.log(out["vol"].replace(0, np.nan)).ffill()
    out["vol_z"] = rolling_z(vol_log, z_window)
    out["imb_change_z"] = rolling_z(out["imb_change"].fillna(0.0), z_window)

    out["interaction"] = out["imb_change_z"] * out["vol_z"]
    out["score"] = out["imb_change_z"] + 0.5 * out["interaction"]

    out["fwd_ret_1"] = out["log_ret"].shift(-1)
    out["fwd_ret_2"] = out["log_ret"].shift(-2)
    return out

def resample_timeframe(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    g = df.set_index("market_time")
    out = pd.DataFrame({
        "close": g["close"].resample(rule).last(),
        "vol": g["vol"].resample(rule).sum(),
        "buyers_pct": g["buyers_pct"].resample(rule).mean(),
        "sellers_pct": g["sellers_pct"].resample(rule).mean(),
    }).dropna().reset_index()
    return out

def correlation_table(df_feat: pd.DataFrame, horizons: List[int]) -> pd.DataFrame:
    feats = ["imbalance","imb_change","imb_change_z","vol_z","interaction","score"]
    rows = []
    for h in horizons:
        y = df_feat[f"fwd_ret_{h}"]
        for f in feats:
            x = df_feat[f]
            m = x.notna() & y.notna()
            n = int(m.sum())
            if n < 20:
                rows.append({"horizon":h,"feature":f,"n":n,"pearson_r":np.nan,"pearson_p":np.nan,"spearman_r":np.nan,"spearman_p":np.nan})
                continue
            pr, pp = pearsonr(x[m].values, y[m].values)
            sr, sp = spearmanr(x[m].values, y[m].values)
            rows.append({"horizon":h,"feature":f,"n":n,"pearson_r":float(pr),"pearson_p":float(pp),"spearman_r":float(sr),"spearman_p":float(sp)})
    return pd.DataFrame(rows)

def lag_correlation(df_feat: pd.DataFrame, horizon: int, feature: str, lag_range: int) -> pd.DataFrame:
    y = df_feat[f"fwd_ret_{horizon}"]
    rows = []
    for lag in range(-lag_range, lag_range+1):
        x = df_feat[feature].shift(lag)
        m = x.notna() & y.notna()
        n = int(m.sum())
        if n < 20:
            rows.append({"lag":lag,"n":n,"pearson_r":np.nan,"pearson_p":np.nan})
            continue
        pr, pp = pearsonr(x[m].values, y[m].values)
        rows.append({"lag":lag,"n":n,"pearson_r":float(pr),"pearson_p":float(pp)})
    return pd.DataFrame(rows)

def rolling_correlations(df_feat: pd.DataFrame, horizon: int, feature: str, windows: List[int]) -> pd.DataFrame:
    y = df_feat[f"fwd_ret_{horizon}"]
    out = pd.DataFrame({"market_time": df_feat["market_time"]})
    for w in windows:
        out[f"rollcorr_{feature}_h{horizon}_w{w}"] = df_feat[feature].rolling(w).corr(y)
    return out
