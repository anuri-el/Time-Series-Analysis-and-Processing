import math
import os
import sys
import time
import warnings
from datetime import datetime, timedelta

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.stattools import acf, adfuller, kpss

warnings.filterwarnings("ignore")
CURRENCIES = ["USD", "EUR", "GBP"]
COLORS = {"USD": "#2a78d6", "EUR": "#1baf7a", "GBP": "#eb6834"}
C_ALT = ["#eb6834", "#6250d6", "#eda100", "#e34948", "#e87ba4"]
SEED = 42
H_CV = 60
CV_START, CV_STEP = 100, 7
PARSIMONY = 0.01
TRAIN_FRAC = 2 / 3
FUT_FRAC = 0.5
SEASON = 7
CVM = f"CV MAE (h=1..{H_CV})"
MAEH = f"MAE (h=1..{H_CV})"
CVH = f"CV MAE h={H_CV}"
MAEHL = f"MAE h={H_CV}"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "legend.frameon": False, "font.size": 9})


def main():
    PATH = "outputs/l1_nbu_exchange_rates_1y.csv"
    OUT_DIR = "outputs"
    os.makedirs(OUT_DIR, exist_ok=True)
    df = load_data(PATH)
    print(f"Data: {df.index[0].date()} .. {df.index[-1].date()}, {len(df)} days, currencies {CURRENCIES}")

    print("\n=== 1. Data properties ===")
    props = {c: properties(df[c]) for c in CURRENCIES}
    print(pd.DataFrame(props).round(4).to_string())
    plot_properties(df, props, OUT_DIR)

    print("\n=== 2-4. Model selection, smoothing, extrapolation, KPIs ===")
    store, kpis, sels = {}, [], {}
    for c in CURRENCIES:
        yc = df[c]
        N = len(yc)
        T = int(round(N * TRAIN_FRAC))
        train, test = yc.iloc[:T], yc.iloc[T:]
        H_test = len(test)

        cfg, sel_df, errs = select_model(train, c)
        sels[c] = sel_df

        fc, lo, hi, nv, dr, bt = backtest_currency(train, test, cfg)
        ro_tab, pw, n_origins = rolling_origin_currency(yc, cfg, T)
        r_full, rep = smoothing_report(yc, cfg)
        fut = future_currency(yc, r_full, N)

        kpis.append({"currency": c, "model": label(cfg), **{f"smooth.: {k}": v for k, v in rep.items() if k != "model"},
                     **{f"extrap. {H_test}d: {k}": v for k, v in bt.loc[label(cfg)].items()},
                     "extrap.: Theil U2 vs Naive": bt.loc[label(cfg), "Theil U2"],
                     "rolling: rel. MAE to Naive": ro_tab.loc[label(cfg), "rel. MAE to Naive"], "rolling: Wilcoxon p": pw})

        print(f"\n--- {c}: extrapolation on held-out slice: {H_test} days ({H_test / T:.2f} of training) ---")
        print(bt.round(4).to_string())

        dd = ro_tab.loc["Naive", MAEH] - ro_tab.loc[label(cfg), MAEH]
        print(f"\n--- {c}: rolling-origin on held-out slice ({n_origins} origins, h<={H_CV}) ---")
        print(ro_tab.round(4).to_string())
        print(f"  ETS vs Naive: mean MAE difference {dd.mean():+.4f} (positive = ETS better), Wilcoxon p = {pw:.3f}")
        print(f"\n--- {c}: smoothing on full sample ({label(cfg)}) ---")
        for k, v in rep.items():
            print(f"  {k:<42} {v:.5g}" if isinstance(v, (float, np.floating)) else f"  {k:<42} {v}")
   
        print(f"\n--- {c}: extrapolation beyond the data for {len(fut)} days (0.5 of sample): {fut.index[0].date()} .. {fut.index[-1].date()} ---")
        for h in (7, 30, 90, len(fut)):
            print(f"  h={h:>3}: {fut.forecast.iloc[h - 1]:.3f}  [{fut.lower95.iloc[h - 1]:.3f}; {fut.upper95.iloc[h - 1]:.3f}]")

        store[c] = dict(y=yc, T=T, cfg=cfg, test=test, fc=fc, lo=lo, hi=hi, nv=nv, dr=dr, r_full=r_full, fut=fut,
                        sel=sel_df, bt=bt, ro=ro_tab, pw=pw)      
        sels[c].to_csv(os.path.join(OUT_DIR, f"l6_model_selection_{c}.csv"), index=False)

    plot_selection(sels, {c: ses_alpha_curve(df[c]) for c in CURRENCIES}, OUT_DIR)
    plot_smoothing(store, OUT_DIR)
    plot_backtest(store, OUT_DIR)
    plot_future(store, OUT_DIR)

    pd.DataFrame(props).to_csv(os.path.join(OUT_DIR, "l6_properties.csv"))
    pd.DataFrame(kpis).set_index("currency").T.to_csv(os.path.join(OUT_DIR, "l6_kpi_summary.csv"))
    pd.concat({c: store[c]["fut"] for c in CURRENCIES}, axis=1).to_csv(os.path.join(OUT_DIR, "l6_forecast_future.csv"))
    pd.DataFrame({f"{c}_{k}": v for c in CURRENCIES for k, v in
                  {"data": store[c]["y"], "smoothed_level": store[c]["r_full"].level,
                   "1-step": store[c]["r_full"].fittedvalues}.items()}).to_csv(os.path.join(OUT_DIR, "l6_smoothed.csv"))
    conclusions(store, props)


# data

def fetch_nbu(currency, date):
    import requests
    url = (f"https://bank.gov.ua/NBUStatService/v1/statdirectory/exchange?valcode={currency}"
           f"&date={date:%Y%m%d}&json")
    try:
        data = requests.get(url, timeout=10).json()
        return data[0]["rate"] if data else None
    except Exception:
        return None


def load_data(path):
    if os.path.exists(path):
        df = pd.read_csv(path, parse_dates=["date"])
    else:
        today = datetime.today()
        rows = [{"date": (today - timedelta(days=i)).date(), **{c: fetch_nbu(c, today - timedelta(days=i)) for c in CURRENCIES}}
                for i in range(365, -1, -1)]
        df = pd.DataFrame(rows).dropna()
        df["date"] = pd.to_datetime(df["date"])
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        df.to_csv(path, index=False)
    df = df.set_index("date")[CURRENCIES].asfreq("D")
    return df.interpolate()


# properties

def hurst_rs(x, min_chunk=8):
    x = np.asarray(x, float)
    n = len(x)
    sizes = np.unique(np.floor(np.logspace(math.log10(min_chunk), math.log10(n // 2), 12)).astype(int))
    lx, ly = [], []
    for s in sizes:
        v = []
        for i in range(n // s):
            c = x[i * s:(i + 1) * s]
            if c.std() > 0:
                z = np.cumsum(c - c.mean())
                v.append((z.max() - z.min()) / c.std())
        if v:
            lx.append(math.log(s))
            ly.append(math.log(np.mean(v)))
    return float(np.polyfit(lx, ly, 1)[0])


def properties(y):
    v = y.to_numpy()
    d = np.diff(v)
    t = np.arange(len(v))
    sl, ic, r, p, _ = stats.linregress(t, v)
    wd = [d[(y.index[1:].dayofweek == k)] for k in range(7)]
    return {
        "N": len(v), "mean": v.mean(), "SD": v.std(ddof=1), "CV %": 100 * v.std(ddof=1) / v.mean(),
        "min": v.min(), "max": v.max(),
        "linear trend slope /day": sl, "R2 of linear trend": r ** 2,
        "ADF p (levels)": adfuller(v)[1], "ADF p (Δ1)": adfuller(d)[1],
        "KPSS p (levels)": kpss(v, nlags="auto")[1], "KPSS p (Δ1)": kpss(d, nlags="auto")[1],
        "ACF(1) levels": acf(v, nlags=1, fft=True)[1], "ACF(1) increments": acf(d, nlags=1, fft=True)[1],
        "Ljung-Box p increments (lag 14)": float(acorr_ljungbox(d, lags=[14]).lb_pvalue.iloc[0]),
        "Hurst H (levels)": hurst_rs(v),
        "share of zero increments": float(np.mean(d == 0)),
        "Kruskal p (increments by day of week)": stats.kruskal(*[w for w in wd if len(w)]).pvalue,
        "ARCH-LM p (increments)": float(het_arch(d - d.mean(), nlags=7)[1]),
        "Jarque-Bera p (increments)": stats.jarque_bera(d).pvalue,
    }


# ets

CONFIGS = [("add", None, False, None), ("add", "add", False, None), ("add", "add", True, None),
           ("add", None, False, "add"), ("add", "add", False, "add"), ("add", "add", True, "add"),
           ("mul", None, False, None), ("mul", "add", False, None), ("mul", "add", True, None)]


def label(cfg):
    e, t, d, s = cfg
    return f"ETS({'A' if e == 'add' else 'M'},{'N' if t is None else ('Ad' if d else 'A')},{'N' if s is None else 'A'})"


def fit_ets(y, cfg):
    e, t, d, s = cfg
    m = ETSModel(y, error=e, trend=t, damped_trend=d, seasonal=s, seasonal_periods=SEASON if s else None,
                 initialization_method="estimated")
    return m.fit(disp=False, maxiter=300)


def f_naive(y, H):
    return np.full(H, y.iloc[-1])


def f_drift(y, H):
    return y.iloc[-1] + (y.iloc[-1] - y.iloc[0]) / (len(y) - 1) * np.arange(1, H + 1)


def f_ets(y, H, cfg):
    try:
        return np.asarray(fit_ets(y, cfg).forecast(H))
    except Exception:
        return f_naive(y, H)


def cv_errors(y, fn, H=H_CV, start=CV_START, step=CV_STEP):
    E, O = [], []
    for o in range(start, len(y) - H + 1, step):
        p = fn(y.iloc[:o], H)
        E.append(p - y.iloc[o:o + H].to_numpy())
        O.append(o)
    return np.array(E), O


def select_model(y_train, cur):
    rows, errs = [], {}
    for cfg in CONFIGS:
        t0 = time.time()
        try:
            r = fit_ets(y_train, cfg)
            aicc, aic, params = r.aicc, r.aic, dict(zip(r.param_names, np.round(r.params, 4)))
        except Exception:
            continue
        E, _ = cv_errors(y_train, lambda h, H, c=cfg: f_ets(h, H, c))
        errs[label(cfg)] = E
        rows.append({"model": label(cfg), "AICc": aicc, "AIC": aic, CVM: np.abs(E).mean(),
                     "CV MAE h=1": np.abs(E[:, 0]).mean(), "CV MAE h=7": np.abs(E[:, 6]).mean(),
                     CVH: np.abs(E[:, -1]).mean(), "CV RMSE": math.sqrt(np.mean(E ** 2)),
                     "parameters": str({k: v for k, v in params.items() if not k.startswith("initial")}),
                     "n_params": len(r.params), "_cfg": cfg, "_t": time.time() - t0})
    for nm, fn in (("Naive (baseline)", f_naive), ("Drift (baseline)", f_drift)):
        E, _ = cv_errors(y_train, fn)
        errs[nm] = E
        rows.append({"model": nm, "AICc": np.nan, "AIC": np.nan, CVM: np.abs(E).mean(),
                     "CV MAE h=1": np.abs(E[:, 0]).mean(), "CV MAE h=7": np.abs(E[:, 6]).mean(),
                     CVH: np.abs(E[:, -1]).mean(), "CV RMSE": math.sqrt(np.mean(E ** 2)), "parameters": "", "_cfg": None, "_t": 0})
    df = pd.DataFrame(rows)
    ets = df[df._cfg.notna()].copy()
    ets["ΔAICc"] = ets.AICc - ets.AICc.min()
    top = ets[ets[CVM] <= ets[CVM].min() * (1 + PARSIMONY)]
    best = top.sort_values(["n_params", "AICc"]).iloc[0]
    best_aic = ets.sort_values("AICc").iloc[0]
    nv = df[df.model == "Naive (baseline)"].iloc[0][CVM]
    df = df.merge(ets[["model", "ΔAICc"]], on="model", how="left")
    df["rel. MAE to Naive"] = df[CVM] / nv
    print(f"\n--- {cur}: model selection (rolling-origin CV on {len(y_train)} days, h<={H_CV}, {len(errs[label(CONFIGS[0])])} origins) ---")
    show = df.drop(columns=["_cfg", "_t", "AIC", "parameters", "n_params"]).sort_values(CVM)
    print(show.round(4).to_string(index=False))
    print(f"  Minimum CV MAE: {ets.sort_values(CVM).iloc[0].model}; selected by parsimony rule (within {PARSIMONY:.0%}): "
          f"{best.model} (parameters {best.parameters}); best by AICc: {best_aic.model}"
          f"{' (matches)' if best.model == best_aic.model else ' (does NOT match - see table)'}")
    return best._cfg, df.drop(columns=["_cfg", "_t"]), errs


def ses_alpha_curve(y):
    v = y.to_numpy()
    al = np.linspace(0.02, 1.0, 50)
    mse = []
    for a in al:
        l, e = v[0], []
        for x in v[1:]:
            e.append(x - l)
            l = a * x + (1 - a) * l
        mse.append(np.mean(np.square(e)))
    return al, np.array(mse)


# kpi

def kpi(y, yhat, scale, y_naive=None, lo=None, hi=None):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    e = yhat - y
    d = {"MAE": np.abs(e).mean(), "RMSE": math.sqrt(np.mean(e ** 2)), "MAPE %": 100 * np.mean(np.abs(e / y)),
         "MASE": np.abs(e).mean() / scale, "bias": e.mean()}
    if y_naive is not None:
        d["Theil U2"] = math.sqrt(np.sum(e ** 2) / np.sum((np.asarray(y_naive) - y) ** 2))
    if lo is not None:
        d["95% coverage"] = float(np.mean((y >= lo) & (y <= hi)))
        d["PI width"] = float(np.mean(hi - lo))
    return d


def smoothing_report(y, cfg):
    r = fit_ets(y, cfg)
    fit = r.fittedvalues
    res = (y - fit).to_numpy()
    v = y.to_numpy()
    naive1 = v[:-1]
    rep = {"model": label(cfg), **{k: float(x) for k, x in zip(r.param_names, r.params) if not k.startswith("initial")},
           "AICc": r.aicc, "MAE (1-step)": np.abs(res).mean(), "RMSE (1-step)": math.sqrt(np.mean(res ** 2)),
           "MAPE % (1-step)": 100 * np.mean(np.abs(res / v)), "R2 levels": 1 - np.sum(res ** 2) / np.sum((v - v.mean()) ** 2),
           "RMSE rel. to Naive(1-step)": math.sqrt(np.mean(res[1:] ** 2)) / math.sqrt(np.mean((v[1:] - naive1) ** 2)),
           "mean residuals": res.mean(), "Durbin-Watson": durbin_watson(res),
           "Ljung-Box p (lag 14)": float(acorr_ljungbox(res, lags=[14]).lb_pvalue.iloc[0]),
           "Jarque-Bera p": stats.jarque_bera(res).pvalue,
           "smoothing: SD(Δ level)/SD(Δ data)": float(np.std(np.diff(r.level.to_numpy())) / np.std(np.diff(v)))}
    return r, rep


def backtest_currency(train, test, cfg):
    T = len(train)
    H_test = len(test)
    scale = np.mean(np.abs(np.diff(train.to_numpy())))
    r_tr = fit_ets(train, cfg)
    pf = r_tr.get_prediction(start=T, end=T + H_test - 1).summary_frame(alpha=0.05)
    fc, lo, hi = pf["mean"].to_numpy(), pf["pi_lower"].to_numpy(), pf["pi_upper"].to_numpy()
    nv, dr = f_naive(train, H_test), f_drift(train, H_test)
    rows_bt = {}
    for nm, f_, l_, h_ in ((label(cfg), fc, lo, hi), ("Naive", nv, None, None), ("Drift", dr, None, None)):
        rows_bt[nm] = kpi(test, f_, scale, nv, l_, h_)
    bt = pd.DataFrame(rows_bt).T
    return fc, lo, hi, nv, dr, bt


def rolling_origin_currency(y, cfg, T):
    fn_best = lambda h, H, c=cfg: f_ets(h, H, c)
    ro = {nm: cv_errors(y, fn, H=H_CV, start=T, step=CV_STEP)[0] for nm, fn in
          ((label(cfg), fn_best), ("Naive", lambda h, H: f_naive(h, H)), ("Drift", lambda h, H: f_drift(h, H)))}
    ro_tab = pd.DataFrame({nm: {"MAE h=1": np.abs(E[:, 0]).mean(), "MAE h=7": np.abs(E[:, 6]).mean(),
                                MAEHL: np.abs(E[:, -1]).mean(), MAEH: np.abs(E).mean(),
                                "RMSE": math.sqrt(np.mean(E ** 2))} for nm, E in ro.items()}).T
    m_ets, m_nv = np.abs(ro[label(cfg)]).mean(1), np.abs(ro["Naive"]).mean(1)
    dd = m_nv - m_ets
    pw = stats.wilcoxon(dd).pvalue if np.any(dd != 0) else 1.0
    ro_tab["rel. MAE to Naive"] = ro_tab[MAEH] / ro_tab.loc["Naive", MAEH]
    return ro_tab, pw, len(m_ets)


def future_currency(y, r_full, N):
    Hf = int(round(FUT_FRAC * N))
    pfut = r_full.get_prediction(start=N, end=N + Hf - 1).summary_frame(alpha=0.05)
    fut_idx = pd.date_range(y.index[-1] + pd.Timedelta(days=1), periods=Hf, freq="D")
    fut = pd.DataFrame({"forecast": pfut["mean"].to_numpy(), "lower95": pfut["pi_lower"].to_numpy(),
                        "upper95": pfut["pi_upper"].to_numpy()}, index=fut_idx)
    return fut


def conclusions(store, props):
    print("\n================ CONCLUSIONS ================")
    for c in CURRENCIES:
        s, p = store[c], props[c]
        cfg = label(s["cfg"])
        r = s["r_full"]
        nv = s["ro"].loc["Naive", MAEH]
        mm = s["ro"].loc[cfg, MAEH]
        trend_txt = "trend present (series non-stationary)" if p["ADF p (levels)"] > .05 else "series stationary by ADF"
        wn = "residuals free of autocorrelation" if float(acorr_ljungbox(s["y"] - r.fittedvalues, lags=[14]).lb_pvalue.iloc[0]) > .05 \
            else "autocorrelation remains in residuals"
        print(f"- {c}: {trend_txt} (ADF p={p['ADF p (levels)']:.3f}; increments stationary, ADF p={p['ADF p (Δ1)']:.3g}); "
              f"ACF(1) of increments {p['ACF(1) increments']:.2f}. Selected model {cfg}; {wn}. "
              f"Rolling-origin MAE {mm:.3f} vs Naive {nv:.3f} (rel. {mm / nv:.2f}). "
              f"Interval over 0.5 of the sample: [{s['fut'].lower95.iloc[-1]:.2f}; {s['fut'].upper95.iloc[-1]:.2f}] with forecast {s['fut'].forecast.iloc[-1]:.2f}.")
    print("\nInterpretation (based on rolling-origin results on the held-out part):")
    for c in CURRENCIES:
        s = store[c]
        cfg = label(s["cfg"])
        rel = s["ro"].loc[cfg, MAEH] / s["ro"].loc["Naive", MAEH]
        if rel > 1.05 and s["pw"] < .05:
            msg = (f"{cfg} is SIGNIFICANTLY worse than Naive (rel. MAE {rel:.2f}, p={s['pw']:.3f}): the trend estimated on the training part "
                   "does not hold further on; for long extrapolation, a model without a trend / with a damped trend and wide intervals is more reliable.")
        elif rel < 0.95 and s["pw"] < .05:
            msg = f"{cfg} is SIGNIFICANTLY better than Naive (rel. MAE {rel:.2f}, p={s['pw']:.3f}): the detected dynamics is stable, the model is suitable for forecasting."
        else:
            msg = (f"{cfg} is not statistically different from Naive (rel. MAE {rel:.2f}, p={s['pw']:.3f}): the rate is close to a random walk; "
                   "the value of the model is the smoothed level and intervals, not point forecasts.")
        print(f"- {c}: {msg}")


# plots

def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out, name), dpi=130)
    plt.close(fig)
    print("saved:", os.path.join(out, name))


def plot_properties(df, props, out):
    fig, ax = plt.subplots(3, 3, figsize=(16, 10))
    for i, c in enumerate(CURRENCIES):
        y = df[c]
        t = np.arange(len(y))
        sl, ic, *_ = stats.linregress(t, y.to_numpy())
        ax[i, 0].plot(y.index, y, color=COLORS[c], lw=1, label=c)
        ax[i, 0].plot(y.index, y.rolling(30, center=True, min_periods=7).mean(), color="black", lw=1.6, label="rolling 30 d")
        ax[i, 0].plot(y.index, ic + sl * t, color="grey", ls="--", label=f"lin. trend {sl:+.4f}/day")
        ax[i, 0].set_title(f"{c}/UAH: series and trend")
        ax[i, 0].legend(fontsize=7)
        d = y.diff().dropna()
        a = acf(d, nlags=30, fft=True)
        ax[i, 1].vlines(range(31), 0, a, color=COLORS[c])
        ax[i, 1].axhspan(-1.96 / math.sqrt(len(d)), 1.96 / math.sqrt(len(d)), color="grey", alpha=.2)
        ax[i, 1].set_title(f"{c}: ACF of increments (ADF p={props[c]['ADF p (Δ1)']:.3f})")
        ax[i, 2].plot(d.index, d.abs().rolling(14, min_periods=5).mean(), color=COLORS[c])
        ax[i, 2].set_title(f"{c}: volatility (14-day rolling |Δ|), ARCH p={props[c]['ARCH-LM p (increments)']:.3f}")
    save(fig, out, "l6_1_properties.png")


def plot_selection(sel, curves, out):
    fig, ax = plt.subplots(3, 3, figsize=(17, 11))
    for i, c in enumerate(CURRENCIES):
        df = sel[c]
        e = df[df.AICc.notna()].sort_values("ΔAICc")
        ax[i, 0].barh(e.model[::-1], e["ΔAICc"][::-1], color=COLORS[c])
        ax[i, 0].set_title(f"{c}: ΔAICc (0 = best)")
        s = df.sort_values(CVM)
        col = [("#999999" if "baseline" in m else COLORS[c]) for m in s.model]
        ax[i, 1].barh(s.model[::-1], s[CVM][::-1], color=col[::-1])
        ax[i, 1].set_title(f"{c}: CV MAE (grey - Naive/Drift)")
        al, mse = curves[c]
        ax[i, 2].plot(al, np.sqrt(mse), color=COLORS[c])
        k = int(np.argmin(mse))
        ax[i, 2].plot(al[k], np.sqrt(mse[k]), "o", color="black")
        ax[i, 2].set_title(f"{c}: SES, 1-step RMSE vs alpha (min at {al[k]:.2f})")
        ax[i, 2].set_xlabel("alpha")
    save(fig, out, "l6_2_model_selection.png")


def plot_smoothing(store, out):
    fig, ax = plt.subplots(3, 3, figsize=(17, 10))
    for i, c in enumerate(CURRENCIES):
        s = store[c]
        y, r = s["y"], s["r_full"]
        ax[i, 0].plot(y.index, y, color="#999999", lw=.8, label="data")
        ax[i, 0].plot(y.index, r.fittedvalues, color=COLORS[c], lw=1.4, label=f"{label(s['cfg'])}: 1-step forecast")
        ax[i, 0].plot(y.index, r.level, color="black", lw=1.2, ls="--", label="smoothed level")
        ax[i, 0].set_title(f"{c}: data and smoothing")
        ax[i, 0].legend(fontsize=7)
        res = (y - r.fittedvalues)
        ax[i, 1].plot(res.index, res, color=COLORS[c], lw=.7)
        ax[i, 1].axhline(0, color="black", lw=.8)
        ax[i, 1].set_title(f"{c}: residuals (σ={res.std():.3f})")
        a = acf(res, nlags=30, fft=True)
        ax[i, 2].vlines(range(31), 0, a, color=COLORS[c])
        ax[i, 2].axhspan(-1.96 / math.sqrt(len(res)), 1.96 / math.sqrt(len(res)), color="grey", alpha=.2)
        ax[i, 2].set_title(f"{c}: ACF of residuals")
    save(fig, out, "l6_3_smoothing.png")


def plot_backtest(store, out):
    fig, ax = plt.subplots(3, 1, figsize=(13, 11))
    for i, c in enumerate(CURRENCIES):
        s = store[c]
        y, T = s["y"], s["T"]
        te = s["test"]
        ax[i].plot(y.index[max(0, T - 120):T], y.iloc[max(0, T - 120):T], color="#999999", label="training data")
        ax[i].plot(te.index, te, color="black", lw=1.3, label="actual (validation)")
        ax[i].plot(te.index, s["fc"], color=COLORS[c], lw=2, label=label(s["cfg"]))
        ax[i].fill_between(te.index, s["lo"], s["hi"], color=COLORS[c], alpha=.15, label="95% PI")
        ax[i].plot(te.index, s["nv"], color=C_ALT[1], ls=":", label="Naive")
        ax[i].plot(te.index, s["dr"], color=C_ALT[2], ls=":", label="Drift")
        ax[i].set_title(f"{c}: extrapolation to the held-out part ({len(te)} days)")
        ax[i].legend(ncol=3, fontsize=7)
    save(fig, out, "l6_4_extrapolation_backtest.png")


def plot_future(store, out):
    fig, ax = plt.subplots(3, 1, figsize=(13, 11))
    for i, c in enumerate(CURRENCIES):
        s = store[c]
        y, f = s["y"], s["fut"]
        ax[i].plot(y.index, y, color="black", lw=1, label="data")
        ax[i].plot(f.index, f.forecast, color=COLORS[c], lw=2, label=f"{label(s['cfg'])}: forecast")
        ax[i].fill_between(f.index, f.lower95, f.upper95, color=COLORS[c], alpha=.18, label="95% PI")
        ax[i].axvline(y.index[-1], color="grey", ls="--")
        ax[i].set_title(f"{c}: extrapolation beyond the data for {len(f)} days (0.5 of the sample)")
        ax[i].legend()
    save(fig, out, "l6_5_extrapolation_future.png")


if __name__ == "__main__":
    main()
