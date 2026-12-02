import math
import os
import time
import warnings
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal, stats
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import acf, adfuller, kpss
warnings.filterwarnings("ignore")

SEED = 42
PERIOD = 7
FRACS = (0.5, 1.0, 1.5, 2.0)
H_CV, CV_START, CV_STEP = 28, 90, 7
H_ROLL, ROLL_STEP = 28, 14
WD = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
COL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]

PATH = "Data_Set_7.xlsx"
OUT_PATH = "outputs"


def main():
    os.makedirs(OUT_PATH, exist_ok=True)
    long_df = load(PATH)
    y = build_series(long_df)
    N = len(y)
    T0 = N // 3
    print(f"Series: {y.index[0].date()} .. {y.index[-1].date()}, {N} days; observation (training) interval = {T0} days "
          f"(up to {y.index[T0 - 1].date()}); test = {N - T0} days")
        
    props = training_properties(y, T0)
    print("\n=== 1. Properties of the training sample ===")
    for k, v in props["info"].items():
        print(f"  {k:<34} {v:.4g}" if isinstance(v, (float, np.floating)) else f"  {k:<34} {v}")
    plot_properties(y, T0, props, OUT_PATH)


    train = y.iloc[:T0]
    print("\n=== 2. Parameter optimization (rolling-origin CV on the training part, h<=%d) ===" % H_CV)
    P, TAB, RES = {}, {}, {}
    grids = GRIDS
    for name, (fn, grid) in grids.items():
        t = time.time()
        P[name], TAB[name], RES[name] = tune(fn, grid, train)
        print(f"  {name:<6} optimum {P[name]}  (CV MAE {TAB[name].CV_MAE.min():.0f}; worst {TAB[name].CV_MAE.max():.0f}; {time.time() - t:.0f} s)")
    aic_rows = []
    t = time.time()
    P["SARIMA"] = sarima_search(train, aic_rows)[:2]
    print(f"  SARIMA order {P['SARIMA'][0]}, seasonal part {P['SARIMA'][1]} (AIC selection within d, then CV; {time.time() - t:.0f} s)")
    TAB["SARIMA_AIC"] = aic_rows[0]


    models_all = make_models(P)
    plot_optimization(TAB, P, y, T0, OUT_PATH)
    for k, v in TAB.items():
        v.to_csv(os.path.join(OUT_PATH, f"l5_tuning_{k}.csv"), index=False)


    print("\n=== 3. Extrapolation: training on %d days, forecast over %s of the interval (%s days) ===" %
          (T0, "/".join(str(f) for f in FRACS), "/".join(str(int(round(f * T0))) for f in FRACS)))
    train, fut = y.iloc[:T0], y.iloc[T0:]
    scale, tmean = mase_scale(train), train.mean()
    preds, pis = {}, {}
    models = {k: v for k, v in models_all.items() if "(auto)" not in k or k == "SARIMA-auto"}
    for name, fn in models.items():
        preds[name] = fn(train, fut.index)
        R, D = RES.get(name.split("(")[0], (None, None)) if "(opt)" in name else (None, None)
        if R is None and name != "SARIMA-auto":
            R, D = cv_resid(fn, train)
        if name == "SARIMA-auto":
            _, lo, hi, _ = sarima_fc(train, fut.index, *P["SARIMA"], pi=True)
            pis[name] = (lo, hi)
        else:
            q = pi_quant(R, D)
            pk = fut.index.dayofweek
            pis[name] = (clip0(preds[name] + q[pk, 0]), preds[name] + q[pk, 1])
    rows = []
    for name in models:
        for f in FRACS:
            n = int(round(f * T0))
            n = min(n, len(fut))
            d = metrics(fut.to_numpy()[:n], preds[name][:n], scale, tmean, fut.index[:n], pis[name][0][:n], pis[name][1][:n])
            rows.append({"model": name, "group": GROUP[name], "fraction": f, "days": n, **d})
    long_df = pd.DataFrame(rows)
    piv = long_df.pivot(index="model", columns="fraction", values="MASE").reindex(list(models))
    print("MASE (<1 better than seasonal naive on training data) by horizon:")
    print(piv.round(2).to_string())
    print("\n80% interval coverage (nominal 0.80):")
    print(long_df.pivot(index="model", columns="fraction", values="80% coverage").reindex(list(models)).round(2).to_string())
    print("\nWAPE of weekly sums:")
    print(long_df.pivot(index="model", columns="fraction", values="weekly WAPE").reindex(list(models)).round(2).to_string())
  
    plot_long(y, T0, preds, pis, OUT_PATH)
    plot_metrics(long_df, OUT_PATH)
    long_df.to_csv(os.path.join(OUT_PATH, "l5_long_metrics.csv"), index=False)
    pd.DataFrame({"date": y.index[T0:], "факт": y.iloc[T0:].values, **{k: v for k, v in preds.items()}}).to_csv(
        os.path.join(OUT_PATH, "l5_long_forecasts.csv"), index=False)


    print("\n=== 4. Rolling-origin evaluation on the test part (h<=%d, step %d days) ===" % (H_ROLL, ROLL_STEP))
    origins = list(range(T0, len(y) - H_ROLL + 1, ROLL_STEP))
    print(f"  origins: {len(origins)}")
    models = models_all
    PR, T, tm = {}, np.array([y.iloc[o:o + H_ROLL].to_numpy() for o in origins]), {}
    for name, fn in models.items():
        t = time.time()
        PR[name] = np.array([fn(y.iloc[:o], y.index[o:o + H_ROLL]) for o in origins])
        tm[name] = (time.time() - t) / len(origins)
    rows, per_origin = [], {}
    for name in models:
        E = PR[name] - T
        per_origin[name] = np.nanmean(np.abs(E), 1)
        m = ~np.isnan(T)
        agg = np.nansum(np.where(m, E, 0), 1)
        rows.append({"model": name, "group": GROUP[name], "MAE": np.nanmean(np.abs(E)),
                     "RMSE": math.sqrt(np.nanmean(E ** 2)), "WAPE": np.nansum(np.abs(E)) / np.nansum(T),
                     "MASE": np.nanmean(np.abs(E)) / scale, "bias %": 100 * np.nansum(E) / np.nansum(T),
                     "WAPE 28d-sum": np.abs(agg).sum() / np.nansum(T),
                     "R2 vs mean": 1 - np.nansum(E ** 2) / np.nansum((T - tmean) ** 2),
                     "MAE h1-7": np.nanmean(np.abs(E[:, :7])), "MAE h15-28": np.nanmean(np.abs(E[:, 14:])),
                     "time per 1 forecast, s": tm[name]})
    roll_df = pd.DataFrame(rows).sort_values("MASE")
    print(roll_df.round(3).to_string(index=False))

    roll_df.to_csv(os.path.join(OUT_PATH, "l5_rolling_metrics.csv"), index=False)


    rng = np.random.default_rng(SEED)
    print("\n=== 5. Effectiveness of optimization: optimized vs default parameters (rolling-origin, paired test) ===")
    rows = []
    for fam in ("MA", "SMA", "SES", "HW", "GBR", "RF"):
        a, b = f"{fam}(opt)", f"{fam}(def)"
        r = paired(per_origin[a], per_origin[b], rng)
        m2 = long_df[long_df.fraction == 2.0].set_index("model").MASE
        rows.append({"algorithm": fam, **r, "MASE long x2: def": m2[b], "MASE long x2: opt": m2[a]})
    for fam in ("MA", "SMA", "SES"):
        a, b = f"{fam}(auto)", f"{fam}(def)"
        rows.append({"algorithm": f"{fam} (refit at each origin)", **paired(per_origin[a], per_origin[b], rng),
                     "MASE long x2: def": np.nan, "MASE long x2: opt": np.nan})
    ef = pd.DataFrame(rows)
    print(ef.round(3).to_string(index=False))
    print("\n=== 6. Rolling-window methods vs statistical learning (paired test; + = first is better) ===")
    cmp = []
    pairs = [("SMA(auto)", "GBR(opt)"), ("SMA(opt)", "GBR(opt)"), ("SMA(opt)", "RF(opt)"), ("HW(opt)", "GBR(opt)"), ("HW(opt)", "RF(opt)"),
             ("SARIMA-auto", "GBR(opt)"), ("SARIMA-auto", "SMA(opt)"), ("SMA(opt)", "WDmean"), ("HW(opt)", "SNaive"),
             ("RF(opt)", "SNaive"), ("SMA(opt)", "Ridge(opt)")]
    for a, b in pairs:
        cmp.append({"A": a, "B": b, **paired(per_origin[a], per_origin[b], rng)})
    cm = pd.DataFrame(cmp)
    print(cm.round(3).to_string(index=False))
    ef.to_csv(os.path.join(OUT_PATH, "l5_efficacy_opt_vs_default.csv"), index=False)
    cm.to_csv(os.path.join(OUT_PATH, "l5_comparison_window_vs_learning.csv"), index=False)
    plot_rolling(roll_df, PR, T, ef, OUT_PATH)


    _, _, _, r = sarima_fc(train, train.index[:1], *P["SARIMA"], pi=True)
    resid = np.asarray(r.resid)[train.notna().to_numpy()]
    k = sum(P["SARIMA"][0][::2]) + sum(P["SARIMA"][1][::2])
    lb = acorr_ljungbox(resid, lags=[14, 28], model_df=min(k, 12))
    print(f"\nSARIMA diagnostics {P['SARIMA'][0]}x{P['SARIMA'][1]}_7: Ljung-Box p(14)={lb.lb_pvalue.iloc[0]:.3f}, p(28)={lb.lb_pvalue.iloc[1]:.3f}")

    N = len(y)
    mase = long_df.pivot(index="model", columns="fraction", values="MASE").mean(1)
    mase = mase[[m for m in mase.index if m not in ("Mean", "SNaive", "WDmean") and "(def)" not in m]]
    best = mase.idxmin()
    print(f"\n=== 7. Extrapolation beyond the data (full sample {N} days) with model '{best}' (best mean MASE among optimized models) ===")
    fut_idx = pd.date_range(y.index[-1] + pd.Timedelta(days=1), periods=int(round(2 * N)), freq="D")
    res = {}
    for nm in {best, "WDmean", "SMA(opt)"}:
        res[nm] = models[nm](y, fut_idx)
    rows = []
    for f in FRACS:
        n = int(round(f * N))
        rows.append({"fraction": f, "days": n, "end": fut_idx[n - 1].date(), "avg. daily revenue": res[best][:n].mean(),
                     "sum over period": res[best][:n].sum()})
    tb = pd.DataFrame(rows)
    print(tb.round({"avg. daily revenue": 0, "sum over period": 0}).to_string(index=False))
    pd.DataFrame({"date": fut_idx, **res}).to_csv(os.path.join(OUT_PATH, "l5_final_extrapolation.csv"), index=False)
    plot_final(y, fut_idx, res, OUT_PATH)


# data

def load(path):
    df = pd.read_excel(path, sheet_name="qrySales")
    df["OrderDate"] = pd.to_datetime(df["OrderDate"])
    return df


def build_series(df):
    days = pd.date_range(df.OrderDate.min(), df.OrderDate.max(), freq="D")
    rev = df.groupby("OrderDate").Revenue.sum().reindex(days).fillna(0.0)
    active = rev > 0
    share = active.groupby(days.to_period("M")).mean()
    q1, q3 = share.quantile([.25, .75])
    dead = share[share < q1 - 1.5 * (q3 - q1)].index
    live = ~pd.Series(days.to_period("M")).isin(dead).to_numpy()
    dom = active[live].groupby(days[live].day).mean()
    bad_dom = list(dom[dom == 0].index)
    missing = (~active.to_numpy()) & ((~live) | np.isin(days.day, bad_dom))
    print(f"Dead months: {[str(m) for m in dead]}; empty days of month: {bad_dom}")
    return rev.where(~missing)


def gapfill(y):
    return y.interpolate(method="time", limit_direction="both")


# algorithms

def clip0(a):
    return np.maximum(np.asarray(a, float), 0.0)


def f_mean(y, idx):
    return np.full(len(idx), y.dropna().mean())


def f_ma(y, idx, w=7):
    return np.full(len(idx), y.dropna().to_numpy()[-w:].mean())


def f_sma(y, idx, K=4):
    yo = y.dropna()
    prof = {k: (s.iloc[-K:] if K else s).mean() for k, s in yo.groupby(yo.index.dayofweek)}
    return pd.Series(idx.dayofweek).map(prof).fillna(yo.mean()).to_numpy()


def f_ses(y, idx, alpha=0.3):
    yo = y.dropna()
    prof = yo.groupby(yo.index.dayofweek).mean()
    prof = prof - prof.mean()
    d = (yo - prof.reindex(yo.index.dayofweek).to_numpy()).to_numpy()
    lvl = d[:7].mean()
    for x in d:
        lvl = alpha * x + (1 - alpha) * lvl
    return clip0(lvl + prof.reindex(idx.dayofweek).fillna(0).to_numpy())


def f_hw(y, idx, trend="damped", tuned=True):
    yf = gapfill(y).to_numpy()
    m = ExponentialSmoothing(yf, trend=None if trend == "none" else "add", damped_trend=(trend == "damped"),
                             seasonal="add", seasonal_periods=PERIOD,
                             initialization_method="estimated" if tuned else "heuristic")
    if tuned:
        r = m.fit()
    else:
        kw = dict(smoothing_level=.2, smoothing_seasonal=.1, optimized=False)
        if trend != "none":
            kw.update(smoothing_trend=.1, damping_trend=.98)
        r = m.fit(**kw)
    return clip0(r.forecast(len(idx)))


def sarima_fc(y, idx, order=(1, 0, 1), sorder=(1, 0, 0), pi=False):
    m = SARIMAX(y.to_numpy(float), order=order, seasonal_order=(sorder[0], 0, sorder[1], PERIOD),
                trend="c" if order[1] == 0 else "n", enforce_stationarity=False, enforce_invertibility=False)
    r = m.fit(disp=False, maxiter=60)
    fc = r.get_forecast(len(idx))
    mean = clip0(fc.predicted_mean)
    if pi:
        ci = np.asarray(fc.conf_int(alpha=0.2))
        return mean, clip0(ci[:, 0]), ci[:, 1], r
    return mean


def f_sarima(y, idx, order=(1, 0, 1), sorder=(1, 0, 0)):
    try:
        return sarima_fc(y, idx, order, sorder)
    except Exception:
        return f_sma(y, idx, None)

# 

def cal_X(idx, t0, dom=False):
    dow = idx.dayofweek.to_numpy()
    cols = [np.eye(7)[dow], ((idx - t0).days.to_numpy() / 365.0)[:, None]]
    if dom:
        cols.append(idx.day.to_numpy()[:, None] / 31.0)
    return np.hstack(cols)


def f_ridge(y, idx, alpha=1.0):
    yo = y.dropna()
    m = Ridge(alpha=alpha).fit(cal_X(yo.index, y.index[0]), yo.to_numpy())
    return clip0(m.predict(cal_X(idx, y.index[0])))


def f_gbr(y, idx, n=100, depth=3, leaf=1, lr=0.1):
    yo = y.dropna()
    m = GradientBoostingRegressor(n_estimators=n, max_depth=depth, min_samples_leaf=leaf, learning_rate=lr,
                                  subsample=0.8, random_state=SEED)
    m.fit(cal_X(yo.index, y.index[0], True), yo.to_numpy())
    return clip0(m.predict(cal_X(idx, y.index[0], True)))


LAGS = (1, 2, 3, 7, 14)


def lag_feats(buf, dow):
    return [buf[-l] for l in LAGS] + [float(np.mean(buf[-7:])), float(np.mean(buf[-28:])), dow]


def f_rf(y, idx, leaf=1, depth=None):
    yf = gapfill(y).to_numpy()
    obs = y.notna().to_numpy()
    dows = y.index.dayofweek.to_numpy()
    rows = [i for i in range(28, len(yf)) if obs[i]]
    X = np.array([lag_feats(yf[:i], dows[i]) for i in rows])
    rf = RandomForestRegressor(n_estimators=60, min_samples_leaf=leaf, max_depth=depth, random_state=SEED, n_jobs=1)
    rf.fit(X, yf[rows])
    buf, out = list(yf), []
    for d in idx.dayofweek:
        p = float(rf.predict(np.array([lag_feats(buf, d)]))[0])
        out.append(p)
        buf.append(p)
    return clip0(out)


GRIDS = {
    "MA": (f_ma, [{"w": w} for w in (3, 5, 7, 10, 14, 21, 28, 42, 56, 84)]),
    "SMA": (f_sma, [{"K": k} for k in (1, 2, 3, 4, 6, 8, 12, 16)]),
    "SES": (f_ses, [{"alpha": a} for a in (.02, .05, .1, .2, .3, .5, .7)]),
    "HW": (partial(f_hw, tuned=True), [{"trend": t} for t in ("none", "damped")]),
    "Ridge": (f_ridge, [{"alpha": a} for a in (.01, .1, 1, 10, 100)]),
    "GBR": (f_gbr, [{"n": n, "depth": d, "leaf": l, "lr": .05} for n in (50, 150) for d in (2, 3) for l in (5, 15)]),
    "RF": (f_rf, [{"leaf": l, "depth": d} for l in (5, 15) for d in (4, None)]),
}


def f_auto(y, idx, key):
    fn, grid = GRIDS[key]
    if len(y) < CV_START + H_CV + 7:
        return fn(y, idx, **grid[0])
    p, _, _ = tune(fn, grid, y)
    return fn(y, idx, **p)


# metrics and rolling-origin

def mase_scale(train):
    v = train.to_numpy()
    d = np.abs(v[PERIOD:] - v[:-PERIOD])
    return np.nanmean(d)


def weekly_wape(idx, yt, yp, min_days=5):
    df = pd.DataFrame({"t": yt, "p": yp}, index=idx).dropna(subset=["t"])
    g = df.groupby(df.index.to_period("W"))
    s = g[["t", "p"]].sum()[g.size() >= min_days]
    return float((s.p - s.t).abs().sum() / s.t.sum())


def metrics(yt, yp, scale, train_mean, idx=None, lo=None, hi=None):
    m = ~np.isnan(yt)
    e, y = (yp - yt)[m], yt[m]
    d = {"MAE": np.abs(e).mean(), "RMSE": math.sqrt(np.mean(e ** 2)), "WAPE": np.abs(e).sum() / y.sum(),
         "MASE": np.abs(e).mean() / scale, "bias %": 100 * e.sum() / y.sum(),
         "R2 vs mean": 1 - np.sum(e ** 2) / np.sum((y - train_mean) ** 2)}
    if idx is not None:
        d["weekly WAPE"] = weekly_wape(idx, yt, yp)
    if lo is not None:
        d["80% coverage"] = np.mean((y >= lo[m]) & (y <= hi[m]))
    return d


def cv_resid(fn, y, h=H_CV, start=CV_START, step=CV_STEP):
    R, D = [], []
    for o in range(start, len(y) - h + 1, step):
        p = fn(y.iloc[:o], y.index[o:o + h])
        R.append(y.iloc[o:o + h].to_numpy() - p)
        D.append(y.index[o:o + h].dayofweek.to_numpy())
    return np.array(R), np.array(D)


def tune(fn, grid, y):
    rows, best = [], None
    for p in grid:
        R, D = cv_resid(partial(fn, **p), y)
        mae = float(np.nanmean(np.abs(R)))
        rows.append({**{k: str(v) for k, v in p.items()}, "CV_MAE": mae})
        if best is None or mae < best[0]:
            best = (mae, p, R, D)
    return best[1], pd.DataFrame(rows), (best[2], best[3])


def pi_quant(R, D, q=(.1, .9)):
    out = np.zeros((7, 2))
    allr = R[~np.isnan(R)]
    for k in range(7):
        r = R[(D == k) & ~np.isnan(R)]
        out[k] = np.quantile(r if len(r) >= 15 else allr, q)
    return out


def paired(a, b, rng):
    m = ~(np.isnan(a) | np.isnan(b))
    d = (b - a)[m]
    p = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
    return {"mean MAE improvement": d.mean(), "relative %": 100 * d.mean() / b[m].mean(),
            "CI95 low": np.quantile(bs, .025), "CI95 high": np.quantile(bs, .975), "Wilcoxon p": p, "origins": int(m.sum())}


# properties

def training_properties(y, T0):
    tr = y.iloc[:T0]
    yf = gapfill(tr).to_numpy()
    yo = tr.dropna().to_numpy()
    nz = yo[yo > 0]
    adi, cv2 = len(yo) / len(nz), (nz.std(ddof=1) / nz.mean()) ** 2
    fr, pw = signal.periodogram(yf - yf.mean())
    top = 1 / fr[1:][np.argsort(pw[1:])[::-1][:3]]
    a = acf(yf, nlags=14, fft=True)
    info = {"observations in training sample": len(yo), "share of zeros": (yo == 0).mean(), "ADI": adi, "CV2": cv2,
            "ADF p (levels)": adfuller(yf)[1], "ADF p (Δ1)": adfuller(np.diff(yf))[1],
            "KPSS p (levels)": kpss(yf, nlags="auto")[1], "KPSS p (Δ1)": kpss(np.diff(yf), nlags="auto")[1],
            "Ljung-Box p (lag 14)": float(acorr_ljungbox(yf, lags=[14]).lb_pvalue.iloc[0]),
            "ACF(1)": a[1], "ACF(7)": a[7],
            "dominant periods (days)": ", ".join(f"{t:.1f}" for t in top)}
    return dict(info=info, periodogram=(fr, pw), train=tr, yf=yf)


# optimization

def sarima_search(train, out_rows):
    rows = []
    for d in (0, 1):
        for p in (0, 1, 2):
            for q in (0, 1):
                for so in ((0, 0), (1, 0), (0, 1)):
                    try:
                        m = SARIMAX(train.to_numpy(float), order=(p, d, q), seasonal_order=(so[0], 0, so[1], PERIOD),
                                    trend="c" if d == 0 else "n", enforce_stationarity=False, enforce_invertibility=False)
                        r = m.fit(disp=False, maxiter=60)
                        rows.append({"order": (p, d, q), "sorder": (so[0], 0, so[1]), "AIC": r.aic})
                    except Exception:
                        pass
    df = pd.DataFrame(rows)
    cand = pd.concat([g.nsmallest(2, "AIC") for _, g in df.groupby(df.order.map(lambda o: o[1]))])
    cv = []
    for _, r in cand.iterrows():
        R, D = cv_resid(partial(f_sarima, order=r.order, sorder=r.sorder[::2]), train)
        cv.append(float(np.nanmean(np.abs(R))))
    cand = cand.assign(CV_MAE=cv)
    out_rows.append(df.sort_values("AIC"))
    best = cand.sort_values("CV_MAE").iloc[0]
    return best.order, best.sorder[::2], cand


def make_models(P):
    so = P["SARIMA"]
    return {
        "Mean": f_mean,
        "SNaive": partial(f_sma, K=1),
        "WDmean": partial(f_sma, K=None),
        "MA(def)": partial(f_ma, w=7), "MA(opt)": partial(f_ma, **P["MA"]),
        "SMA(def)": partial(f_sma, K=4), "SMA(opt)": partial(f_sma, **P["SMA"]),
        "SES(def)": partial(f_ses, alpha=.3), "SES(opt)": partial(f_ses, **P["SES"]),
        "HW(def)": partial(f_hw, trend="damped", tuned=False), "HW(opt)": partial(f_hw, tuned=True, **P["HW"]),
        "MA(auto)": partial(f_auto, key="MA"), "SMA(auto)": partial(f_auto, key="SMA"), "SES(auto)": partial(f_auto, key="SES"),
        "SARIMA-auto": partial(f_sarima, order=so[0], sorder=so[1]),
        "Ridge(opt)": partial(f_ridge, **P["Ridge"]),
        "GBR(def)": f_gbr, "GBR(opt)": partial(f_gbr, **P["GBR"]),
        "RF(def)": f_rf, "RF(opt)": partial(f_rf, **P["RF"]),
    }


GROUP = {"Mean": "baseline", "SNaive": "baseline", "WDmean": "baseline", "MA(def)": "window", "MA(opt)": "window", "SMA(def)": "window",
         "SMA(opt)": "window", "MA(auto)": "window", "SMA(auto)": "window", "SES(auto)": "window", "SES(def)": "window", "SES(opt)": "window", "HW(def)": "window", "HW(opt)": "window",
         "SARIMA-auto": "ARIMA", "Ridge(opt)": "training", "GBR(def)": "training", "GBR(opt)": "training",
         "RF(def)": "training", "RF(opt)": "training"}


# plots

def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out, name), dpi=130)
    plt.close(fig)
    print("saved:", os.path.join(out, name))


def plot_properties(y, T0, props, out):
    tr = props["train"]
    yf = props["yf"]
    fr, pw = props["periodogram"]
    fig, ax = plt.subplots(2, 3, figsize=(15, 7))
    ax[0, 0].plot(y.index, y, color=COL[0], lw=.7)
    ax[0, 0].axvline(y.index[T0], color=COL[7], ls="--")
    ax[0, 0].set_title("Series: training | test")
    plot_acf(yf, lags=40, ax=ax[0, 1], color=COL[0], title="ACF (training)")
    plot_pacf(yf, lags=40, ax=ax[0, 2], color=COL[0], method="ywm", title="PACF (training)")
    plot_acf(np.diff(yf), lags=40, ax=ax[1, 0], color=COL[1], title="ACF of first difference")
    ax[1, 1].plot(1 / fr[1:], pw[1:], color=COL[6])
    ax[1, 1].set_xscale("log")
    ax[1, 1].set_title("Periodogram (period, days)")
    dm = tr.groupby(tr.index.dayofweek).mean()
    ax[1, 2].bar(WD, dm.reindex(range(7)).to_numpy(), color=COL[2])
    ax[1, 2].set_title("Average revenue by day of week")
    save(fig, out, "l5_1_properties.png")


def plot_optimization(TAB, P, y, T0, out):
    train, fut = y.iloc[:T0], y.iloc[T0:]
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    for a, (k, xc, de) in zip(ax[0], [("MA", "w", 7), ("SMA", "K", 4), ("SES", "alpha", .3)]):
        t = TAB[k]
        x = t[xc].astype(float)
        a.plot(x, t.CV_MAE, "o-", color=COL[0])
        a.axvline(float(P[k][xc]), color=COL[2], ls="--", label=f"optimum {P[k][xc]}")
        a.axvline(de, color=COL[7], ls=":", label=f"typical {de}")
        if k != "SES":
            a.set_xscale("log")
        a.set_title(f"CV MAE: {k}, parameter {xc}")
        a.legend()
    for a, (nm, fn, grid, xl) in zip(ax[1][:2], [("MA", f_ma, [3, 7, 14, 28, 56, 84, 150], "w"),
                                                    ("SMA", f_sma, [1, 2, 4, 8, 12, 16, None], "K")]):
        for i, f in enumerate(FRACS):
            n = int(round(f * T0))
            vals = [np.nanmean(np.abs(fn(train, fut.index[:n], **{xl: g}) - fut.to_numpy()[:n])) for g in grid]
            a.plot([x if x else 200 for x in grid], vals, "o-", color=COL[i], label=f"{f} of interval")
        a.set_xscale("log")
        a.set_title(f"Test MAE vs window ({nm}); K=None -> 200")
        a.legend()
    t = TAB["SARIMA_AIC"].head(12).copy()
    ax[1, 2].barh([f"{o} x {s}" for o, s in zip(t.order, t.sorder)][::-1], t.AIC.to_numpy()[::-1], color=COL[6])
    ax[1, 2].set_xlim(t.AIC.min() - 10, t.AIC.max() + 5)
    ax[1, 2].set_title("SARIMA: top 12 by AIC")
    save(fig, out, "l5_2_optimization.png")


def plot_long(y, T0, preds, pis, out):
    fut = y.iloc[T0:]
    show = ["WDmean", "SMA(opt)", "HW(opt)", "SARIMA-auto", "Ridge(opt)", "GBR(opt)", "RF(opt)"]
    fig, ax = plt.subplots(2, 1, figsize=(14, 9))
    ax[0].plot(y.index, y.rolling(28, min_periods=10, center=True).mean(), color="black", lw=2, label="actual (rolling 28 d)")
    for i, n in enumerate(show):
        ax[0].plot(fut.index, pd.Series(preds[n], index=fut.index).rolling(28, min_periods=1).mean(), color=COL[i % 8], lw=1.3, label=n)
    ax[0].axvline(y.index[T0], color="grey", ls="--")
    for f in FRACS:
        ax[0].axvline(y.index[min(T0 + int(round(f * T0)), len(y) - 1)], color="grey", ls=":")
    ax[0].set_title("Extrapolation: rolling 28 d of the forecast; dotted lines - 0.5 / 1 / 1.5 / 2 of the interval")
    ax[0].legend(ncol=4)
    n = 56
    ax[1].plot(fut.index[:n], fut.iloc[:n], "o-", color="black", ms=3, lw=.8, label="actual")
    for i, nm in enumerate(["SMA(opt)", "SARIMA-auto"]):
        ax[1].plot(fut.index[:n], preds[nm][:n], color=COL[i], lw=1.5, label=nm)
        ax[1].fill_between(fut.index[:n], pis[nm][0][:n], pis[nm][1][:n], color=COL[i], alpha=.12, label=f"80% interval {nm}")
    ax[1].set_title("First 8 weeks of extrapolation: forecast and 80% intervals")
    ax[1].legend(ncol=3)
    save(fig, out, "l5_3_extrapolation.png")


def plot_metrics(long_df, out):
    show = ["WDmean", "MA(opt)", "SMA(opt)", "SES(opt)", "HW(opt)", "SARIMA-auto", "Ridge(opt)", "GBR(opt)", "RF(opt)"]
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.5))
    for a, (c, t) in zip(ax, [("MASE", "MASE"), ("weekly WAPE", "WAPE of weekly sums"), ("bias %", "Bias, % of actual sum"),
                              ("80% coverage", "80% interval coverage")]):
        for i, n in enumerate(show):
            s = long_df[long_df.model == n]
            a.plot(s.fraction, s[c], "o-", color=COL[i % 8], label=n, ls="-" if i < 8 else "--")
        a.set_title(t)
        a.set_xlabel("fraction of observation interval")
    ax[3].axhline(.8, color="grey", ls=":")
    ax[0].axhline(1, color="grey", ls=":")
    ax[0].legend(fontsize=7)
    save(fig, out, "l5_4_metrics_by_horizon.png")


def plot_rolling(roll_df, P, T, ef, out):
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    for i, n in enumerate(["SNaive", "WDmean", "MA(opt)", "SMA(opt)", "HW(opt)", "SARIMA-auto", "GBR(opt)", "RF(opt)"]):
        ax[0].plot(range(1, H_ROLL + 1), np.nanmean(np.abs(P[n] - T), 0), color=COL[i % 8], label=n)
    ax[0].set_title("MAE vs horizon h (rolling-origin)")
    ax[0].set_xlabel("h, days")
    ax[0].legend(fontsize=7)
    r = roll_df.sort_values("MASE")
    ax[1].barh(r.model[::-1], r.MASE[::-1], color=[COL[{"baseline": 4, "window": 0, "ARIMA": 2, "training": 1}[g]] for g in r.group[::-1]])
    ax[1].axvline(1, color="grey", ls=":")
    ax[1].set_title("MASE (color: baseline / window / ARIMA / training)")
    ax[2].barh(ef.algorithm[::-1], ef["relative %"][::-1],
               color=[COL[2] if p < .05 else COL[3] for p in ef["Wilcoxon p"][::-1]])
    ax[2].axvline(0, color="grey")
    ax[2].set_title("MAE improvement: optimum vs default, % (green: p<0.05)")
    save(fig, out, "l5_5_rolling_efficacy.png")


def plot_final(y, fut_idx, res, out):
    fig, ax = plt.subplots(figsize=(14, 4.5))
    ax.plot(y.index, y.rolling(28, min_periods=10, center=True).mean(), color="black", lw=2, label="actual (28-day MA)")
    for i, (nm, v) in enumerate(res.items()):
        ax.plot(fut_idx, pd.Series(v, index=fut_idx).rolling(28, min_periods=1).mean(), color=COL[i], label=nm)
    for f in FRACS:
        ax.axvline(fut_idx[int(round(f * len(y))) - 1], color="grey", ls=":")
    ax.axvline(y.index[-1], color="grey", ls="--")
    ax.set_title("Extrapolation beyond the data at 0.5 / 1 / 1.5 / 2 intervals (backtest only validates up to ~446 days)")
    ax.legend()
    save(fig, out, "l5_6_final_extrapolation.png")


if __name__ == "__main__":
    main()