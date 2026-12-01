import os
import math
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats, signal
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, adfuller, kpss



SEED = 42
PERIOD = 7
PATH = "Data_Set_7.xlsx"
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)
L1_CSV = os.path.join(OUT_DIR, "l1_nbu_exchange_rates_1y.csv")
L1_COLUMN = "USD"
FALLBACK_PROPS = dict(n=366, coeffs=np.array([-0.00002201, 0.017799, 41.300157]), sigma=0.246, phi=0.946)



N_SIM = 200
WD = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
COL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]


def main():
    df = load(PATH)
    print(f"Data: {len(df)} rows, {df.OrderDate.min():%Y-%m-%d} .. {df.OrderDate.max():%Y-%m-%d}, revenue {df.Revenue.sum():,.0f}")
    y, missing, dead = build_series(df)


    print("\n============= 1. Decomposition and properties =============")
    dec, ft, fs = decompose(y)
    props = properties(y, ft, fs)
    for k, v in props.items():
        print(f"  {k:<22} {v:.4g}" if isinstance(v, (float, np.floating)) else f"  {k:<22} {v}")
    plot_overview(y, OUT_DIR)
    plot_decomposition(y, dec, ft, fs, OUT_DIR)
    plot_seasonality(y, OUT_DIR)
    dec.to_csv(os.path.join(OUT_DIR, "l4_decomposition.csv"))
    pd.Series(props).to_csv(os.path.join(OUT_DIR, "l4_properties.csv"), header=["value"])


    print("\n============= 2. Clustering =============")
    cust = cluster_customers(df, dead)
    ctry = cluster_countries(df, dead)
    cf, lab1, sil1, k1 = cust["features"], cust["labels"], cust["silhouettes"], cust["k"]
    lab2, sil2, k2 = ctry["labels"], ctry["silhouettes"], ctry["k"]
    print(f"\nCustomers: k={k1}, silhouette={sil1[k1]:.2f}")
    print(cf.assign(cluster=lab1).groupby("cluster").agg(n=("orders", "size"), orders=("orders", "mean"),
          avg_line=("avg_line", "mean"), active_months=("active_months", "mean"),
          unpaid_share=("unpaid_share", "mean")).round(2).to_string())
    print(f"\nCountries: k={k2}, silhouette={sil2[k2]:.2f}")
    for c in sorted(set(lab2)):
        print(f"  cluster {c}: {', '.join(lab2.index[lab2 == c])}")
    plot_clusters(cust, ctry, OUT_DIR)


    print("\n============= 3. Correlation analysis =============")
    daily = daily_correlations(df, y, missing)
    wk = weekly_country_matrix(df, y, missing)
    pr = country_pair_stats(wk)
    print("\nCorrelations of daily metrics (Pearson):\n", daily.corr().round(2).to_string())
    print(f"\nWeekly revenue by country ({len(wk)} weeks): significant pairs (p<0.05, with n_eff): "
          f"levels {int((pr.p_levels < .05).sum())}/{len(pr)}, changes {int((pr.p_changes < .05).sum())}/{len(pr)}")
    print(pr.head(6).round(3).to_string(index=False))
    plot_correlations(daily, wk, pr, OUT_DIR)


    print("\n============= 4. Synthesis and adequacy =============")
    gen, summary = fit_generator(y)
    sims = simulate_ensemble(gen, N_SIM, SEED)
    tbl = adequacy_table(y, sims)
    print(f"\nModel: activity window {summary['h_occ']} days, sums window {summary['h_amt']} days; "
          f"P(active) by day of week {summary['p_ph']}")
    print(f"\nAdequacy (ensemble of {len(sims)} realizations): real statistics within 95% interval of synthetic")
    print(tbl.round(3).to_string(index=False))
    print(f"Passed {(tbl.within == 'yes').sum()} of {len(tbl)}")
    ks = stats.ks_2samp(y.dropna(), sims[0].dropna())
    print(f"KS test of distributions (real vs 1 realization): D={ks.statistic:.3f}, p={ks.pvalue:.2f}")
    pd.DataFrame({"date": y.index, "real": y.values, "synthetic": sims[0].values}).to_csv(
        os.path.join(OUT_DIR, "l4_synthetic_series.csv"), index=False)
    tbl.to_csv(os.path.join(OUT_DIR, "l4_adequacy.csv"), index=False)
    plot_synthesis(y, sims, tbl, OUT_DIR)


# data

def load(path):
    df = pd.read_excel(path, sheet_name="qrySales")
    df["OrderDate"] = pd.to_datetime(df["OrderDate"])
    df["Paid"] = df["Paid?"].astype(str).str.lower().str.strip().eq("yes")
    for c in ("CustomerName", "EmployeeName"):
        df[c] = df[c].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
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
    y = rev.where(~missing)
    print(f"Dead months: {[str(m) for m in dead]}; empty days of month: {bad_dom}; "
          f"zeros {(rev == 0).mean():.0%} -> {(y.dropna() == 0).mean():.0%} after masking")
    return y, missing, dead

def gapfill(y):
    return y.interpolate(method="time", limit_direction="both")


# decomposition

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


def spectral_entropy(x):
    _, p = signal.periodogram(x - np.mean(x), detrend="linear")
    p = p[1:] / p[1:].sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / math.log(len(p) + 1))


def decompose(y):
    yf = gapfill(y)
    r = STL(yf, period=PERIOD, robust=True).fit()
    dec = pd.DataFrame({"observed": y, "trend": r.trend, "seasonal": r.seasonal, "resid": r.resid})
    m = y.notna().to_numpy()
    vr = dec.resid[m].var()
    ft = max(0, 1 - vr / (dec.trend + dec.resid)[m].var())
    fs = max(0, 1 - vr / (dec.seasonal + dec.resid)[m].var())
    return dec, ft, fs


def properties(y, ft, fs):
    yo, yf = y.dropna().to_numpy(), gapfill(y).to_numpy()
    nz = yo[yo > 0]
    a = acf(yf, nlags=2 * PERIOD, fft=True)
    adi = len(yo) / len(nz)
    cv2 = (nz.std(ddof=1) / nz.mean()) ** 2
    cls = ("smooth" if cv2 < .49 else "erratic") if adi < 1.32 else ("intermittent" if cv2 < .49 else "lumpy")
    tau, p_mk = stats.kendalltau(np.arange(len(yo)), yo)
    return {
        "observations": len(yo), "mean": yo.mean(), "median": np.median(yo), "std": yo.std(ddof=1),
        "coef. of variation": yo.std(ddof=1) / yo.mean(), "skewness": stats.skew(yo), "kurtosis": stats.kurtosis(yo),
        "share of zeros": (yo == 0).mean(), "ADI": adi, "CV2 of non-zeros": cv2, "demand class": cls,
        "ADF p": adfuller(yf, result_object=False)[1], "KPSS p": kpss(yf, nlags="auto", result_object=False)[1], "Mann-Kendall tau": tau, "Mann-Kendall p": p_mk,
        "trend strength": ft, "seasonality strength": fs, "ACF(1)": a[1], "ACF(7)": a[PERIOD], "ACF(14)": a[2 * PERIOD],
        "Hurst H": hurst_rs(yf), "spectral entropy": spectral_entropy(yf),
    }


# clustering

def cluster(X, normalize, k_range=range(2, 7)):
    A = X.to_numpy(float)
    if normalize == "row":
        sd = A.std(1, keepdims=True)
        A = (A - A.mean(1, keepdims=True)) / np.where(sd > 0, sd, 1)
    else:
        A = StandardScaler().fit_transform(A)
    sil = {k: silhouette_score(A, KMeans(k, n_init=20, random_state=SEED).fit_predict(A)) for k in k_range if k < len(A)}
    k = max(sil, key=sil.get)
    lab = KMeans(k, n_init=20, random_state=SEED).fit_predict(A)
    return pd.Series(lab, index=X.index), sil, k, PCA(2, random_state=SEED).fit_transform(A)


def customer_features(df, dead):
    months = [m for m in pd.period_range(df.OrderDate.min(), df.OrderDate.max(), freq="M") if m not in set(dead)]
    rows = {}
    for name, g in df.groupby("CustomerName"):
        mo = g.groupby(g.OrderDate.dt.to_period("M")).Revenue.sum().reindex(months).fillna(0).to_numpy()
        rows[name] = dict(log_revenue=np.log1p(g.Revenue.sum()), orders=g.OrderDate.nunique(),
                          avg_line=g.Revenue.mean(), active_months=(mo > 0).mean(),
                          CV_months=mo.std() / mo.mean() if mo.mean() else 0, unpaid_share=1 - g.Paid.mean())
    return pd.DataFrame(rows).T


def cluster_customers(df, dead):
    cf = customer_features(df, dead)
    lab, sil, k, P = cluster(cf, "col")
    return dict(features=cf, labels=lab, silhouettes=sil, k=k, proj=P)


def cluster_countries(df, dead):
    mc = df.pivot_table(index=df.OrderDate.dt.to_period("M"), columns="CustomerCountry", values="Revenue", aggfunc="sum")
    mc = mc.drop(index=[m for m in dead if m in mc.index]).fillna(0)
    mc = mc.loc[:, (mc > 0).sum() >= 6]
    lab, sil, k, P = cluster(mc.T, "row")
    return dict(matrix=mc, labels=lab, silhouettes=sil, k=k, proj=P)


# correlation

def r1(x):
    x = x - x.mean()
    return float(np.sum(x[1:] * x[:-1]) / np.sum(x ** 2))


def corr_neff(x, y):
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    r = np.corrcoef(x, y)[0, 1]
    n = len(x)
    ne = float(np.clip(n * (1 - r1(x) * r1(y)) / (1 + r1(x) * r1(y)), 4, n))
    t = r * math.sqrt((ne - 2) / max(1 - r * r, 1e-12))
    return r, 2 * stats.t.sf(abs(t), ne - 2), ne


def ccf(x, y, L):
    lags = np.arange(-L, L + 1)
    out = []
    for k in lags:
        a, b = (x[:len(x) - k], y[k:]) if k >= 0 else (x[-k:], y[:len(y) + k])
        out.append(np.corrcoef(a, b)[0, 1])
    return lags, np.array(out)


def daily_correlations(df, y, missing):
    days = y.index
    iso = pd.Series(np.where(missing, np.nan, 1.0), index=days)
    orders = df.drop_duplicates(["CustomerID", "OrderDate"]).groupby("OrderDate").size().reindex(days).fillna(0)
    daily = pd.DataFrame({
        "revenue": y,
        "quantity": df.groupby("OrderDate").Quantity.sum().reindex(days).fillna(0) * iso,
        "lines": df.groupby("OrderDate").size().reindex(days).fillna(0) * iso,
        "orders": orders * iso,
    }).dropna()
    return daily


def weekly_country_matrix(df, y, missing, top_n=8):
    days = y.index
    top = df.groupby("CustomerCountry").Revenue.sum().nlargest(top_n).index
    pv = df.pivot_table(index="OrderDate", columns="CustomerCountry", values="Revenue", aggfunc="sum")[top].reindex(days).fillna(0)
    pv = pv.where(~np.broadcast_to(missing[:, None], pv.shape))
    w = pv.resample("W-SUN")
    wk = (w.mean() * 7).where(w.count() >= 3).dropna()
    return wk


def country_pair_stats(wk):
    pair_rows = []
    cols = list(wk.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r, p, ne = corr_neff(wk[cols[i]].to_numpy(), wk[cols[j]].to_numpy())
            rd, pd_, ned = corr_neff(wk[cols[i]].diff().dropna().to_numpy(), wk[cols[j]].diff().dropna().to_numpy())
            pair_rows.append(dict(a=cols[i], b=cols[j], r_levels=r, p_levels=p, n_eff=ne, r_changes=rd, p_changes=pd_))
    return pd.DataFrame(pair_rows).sort_values("r_levels", key=abs, ascending=False)


# synthesis

BW = (3, 5, 7, 10, 14, 21, 28, 42, 56, 84, 120, 180)


def kern(n, h):
    i = np.arange(n)
    return np.exp(-0.5 * ((i[:, None] - i[None, :]) / h) ** 2)


class Generator:

    def fit(self, y):
        self.idx, self.obs = y.index, y.notna().to_numpy()
        v = y.to_numpy()
        n = len(v)
        ph = self.ph = self.idx.dayofweek.to_numpy()
        act = self.obs & (np.nan_to_num(v) > 0)
        p_ph = np.array([act[self.obs & (ph == k)].mean() for k in range(7)])
        self.alpha = np.log(np.clip(p_ph, .02, .98) / (1 - np.clip(p_ph, .02, .98)))
        al, actf, obs = self.alpha[ph], act.astype(float), self.obs
        same = (ph[:, None] == ph[None, :]).astype(float)

        def level(K):
            g = np.zeros(n)
            for _ in range(5):
                p = 1 / (1 + np.exp(-(al[None, :] + g[:, None])))
                g = np.clip(g + np.sum(K * (actf[None, :] - p) * obs[None, :], 1) /
                            np.maximum(np.sum(K * p * (1 - p) * obs[None, :], 1), 1e-6), -6, 6)
            return g

        best = None
        for h in BW:
            K = kern(n, h) * same
            np.fill_diagonal(K, 0)
            p = np.clip(1 / (1 + np.exp(-(al + level(K)))), .005, .995)
            ll = np.sum(np.where(act, np.log(p), np.log(1 - p))[obs])
            if best is None or ll > best[0]:
                best = (ll, h)
        self.h_occ = best[1]
        self.g = level(kern(n, self.h_occ) * same)
        ly = np.where(act, np.log(np.where(v > 0, v, 1)), np.nan)
        c = np.array([np.nanmean(ly[act & (ph == k)]) for k in range(7)])
        self.c = c - np.nanmean(ly)
        r = np.where(act, ly - self.c[ph], 0.0)
        best = None
        for h in BW:
            K = kern(n, h) * act[None, :]
            np.fill_diagonal(K, 0)
            sse = np.sum(((r - K @ r / np.maximum(K.sum(1), 1e-9)) ** 2)[act])
            if best is None or sse < best[0]:
                best = (sse, h)
        self.h_amt = best[1]
        K = kern(n, self.h_amt) * act[None, :]
        self.mu = K @ r / np.maximum(K.sum(1), 1e-9)
        e = (r - self.mu)[act]
        e -= e.mean()
        ma = self.mu[act]
        nb = int(np.clip(len(e) // 40, 3, 8))
        ed = np.quantile(ma, np.linspace(0, 1, nb + 1))
        bi = np.clip(np.searchsorted(ed, ma, side="right") - 1, 0, nb - 1)
        self.scale = np.polyfit([ma[bi == b].mean() for b in range(nb)], np.log([e[bi == b].std() for b in range(nb)]), 1)
        u = e / np.exp(np.polyval(self.scale, ma))
        self.u = u - u.mean()
        self.p_ph = p_ph
        return self

    def simulate(self, rng):
        n = len(self.idx)
        p = 1 / (1 + np.exp(-(self.alpha[self.ph] + self.g)))
        e = rng.choice(self.u, n) * np.exp(np.polyval(self.scale, self.mu))
        amt = np.exp(self.mu + self.c[self.ph] + e)
        return pd.Series(np.where(self.obs, np.where(rng.random(n) < p, amt, 0.0), np.nan), index=self.idx)


def stat_vector(s):
    yo, yf = s.dropna().to_numpy(), gapfill(s)
    a = acf(yf, nlags=2 * PERIOD, fft=True)
    r = STL(yf, period=PERIOD, robust=True).fit()
    m = s.notna().to_numpy()
    vr = np.var(r.resid[m])
    return {"mean": yo.mean(), "std": yo.std(ddof=1), "coef. of variation": yo.std(ddof=1) / yo.mean(),
            "skewness": stats.skew(yo), "kurtosis": stats.kurtosis(yo), "share of zeros": (yo == 0).mean(),
            "95th percentile": np.percentile(yo, 95), "ACF(1)": a[1], "ACF(7)": a[PERIOD], "ACF(14)": a[2 * PERIOD],
            "trend strength": max(0, 1 - vr / np.var((r.trend + r.resid)[m])),
            "seasonality strength": max(0, 1 - vr / np.var((r.seasonal + r.resid)[m])), "Hurst H": hurst_rs(yf)}


def fit_generator(y):
    gen = Generator().fit(y)
    summary = dict(h_occ=gen.h_occ, h_amt=gen.h_amt, p_ph=np.round(gen.p_ph, 2).tolist())
    return gen, summary


def simulate_ensemble(gen, n_sim, seed):
    rng = np.random.default_rng(seed)
    return [gen.simulate(rng) for _ in range(n_sim)]


def adequacy_table(y, sims):
    real = stat_vector(y)
    syn = pd.DataFrame([stat_vector(s) for s in sims])
    rows = []
    for k, v in real.items():
        lo, hi = syn[k].quantile([.025, .975])
        rows.append(dict(metric=k, real=v, synthetic_mean=syn[k].mean(), lower_2_5=lo, upper_97_5=hi,
                         within="yes" if lo <= v <= hi else "NO"))
    return pd.DataFrame(rows)


# plots

def save(fig, out, name):
    fig.tight_layout()
    p = os.path.join(out, name)
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print(f"saved: {p}")


def plot_decomposition(y, dec, ft, fs, out):
    fig, ax = plt.subplots(4, 1, figsize=(13, 9), sharex=True)
    for a, c, t, k in zip(ax, ["observed", "trend", "seasonal", "resid"],
                          ["Daily revenue", f"Trend (strength {ft:.2f})", f"Weekly seasonality (strength {fs:.2f})", "Residual"], COL):
        a.plot(dec.index, dec[c], color=k, lw=1)
        a.set_title(t)
    save(fig, out, "l4_1_decomposition.png")


def plot_overview(y, out):
    yf = gapfill(y)
    yo = y.dropna()
    fig = plt.figure(figsize=(14, 8))
    gs = fig.add_gridspec(2, 3)
    a = fig.add_subplot(gs[0, :])
    a.plot(y.index, y, color=COL[0], lw=.8, label="revenue")
    a.plot(y.index, yf.rolling(28, center=True, min_periods=7).mean(), color=COL[1], lw=2, label="28-day moving average")
    a.set_title("Daily revenue (gaps - line breaks)")
    a.legend()
    a = fig.add_subplot(gs[1, 0])
    a.hist(yo, bins=40, color=COL[0])
    a.set_title("Distribution")
    a = fig.add_subplot(gs[1, 1])
    pos = yo[yo > 0]
    (osm, osr), (sl, ic, r) = stats.probplot(np.log(pos), dist="norm")
    a.scatter(osm, osr, s=8, color=COL[6])
    a.plot(osm, sl * osm + ic, color="grey")
    a.set_title(f"Q-Q of logarithms (r={r:.3f})")
    a = fig.add_subplot(gs[1, 2])
    nl = 60
    ac = acf(yf, nlags=nl, fft=True)
    a.vlines(range(nl + 1), 0, ac, color=COL[0])
    a.axhspan(-1.96 / math.sqrt(len(yf)), 1.96 / math.sqrt(len(yf)), color="grey", alpha=.2)
    a.set_title("ACF (peaks at lags 7, 14, ...)")
    save(fig, out, "l4_2_overview_acf.png")


def plot_seasonality(y, out):
    ph = y.index.dayofweek
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    m = [y[ph == k].mean() for k in range(7)]
    se = [y[ph == k].sem() * 1.96 for k in range(7)]
    ax[0].bar(WD, m, yerr=se, color=COL[0], capsize=3)
    ax[0].set_title("Average revenue by day of week (95% CI)")
    ax[1].bar(WD, [(y[ph == k].dropna() > 0).mean() * 100 for k in range(7)], color=COL[2])
    ax[1].set_title("Share of active days, %")
    ms = y.resample("MS").sum(min_count=1)
    for i, (yr, g) in enumerate(ms.groupby(ms.index.year)):
        ax[2].plot(g.index.month, g.values, "o-", color=COL[i], label=str(yr))
    ax[2].set_title("Monthly totals by year")
    ax[2].legend()
    save(fig, out, "l4_3_seasonality.png")


def plot_clusters(cust, ctry, out):
    lab1, sil1, k1, P1 = cust["labels"], cust["silhouettes"], cust["k"], cust["proj"]
    lab2, sil2, k2, P2 = ctry["labels"], ctry["silhouettes"], ctry["k"], ctry["proj"]
    mc = ctry["matrix"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    for c in sorted(set(lab1)):
        s = (lab1 == c).to_numpy()
        ax[0].scatter(P1[s, 0], P1[s, 1], color=COL[c], s=30, label=f"cluster {c} ({s.sum()})")
    ax[0].set_title(f"Customers: PCA, k={k1} (silhouette {sil1[k1]:.2f})")
    ax[0].legend()
    for c in sorted(set(lab2)):
        s = (lab2 == c).to_numpy()
        ax[1].scatter(P2[s, 0], P2[s, 1], color=COL[c], s=40, label=f"cluster {c} ({s.sum()})")
    for i, n in enumerate(mc.columns):
        ax[1].annotate(n, P2[i], fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax[1].set_title(f"Countries by dynamics shape, k={k2} (silhouette {sil2[k2]:.2f})")
    ax[1].legend()
    ax[2].plot(list(sil1), list(sil1.values()), "o-", color=COL[0], label="customers")
    ax[2].plot(list(sil2), list(sil2.values()), "s-", color=COL[1], label="countries")
    ax[2].set_title("Silhouette vs k")
    ax[2].legend()
    save(fig, out, "l4_4_clusters.png")


def plot_correlations(daily, wk, pr, out):
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    cm = wk.corr()
    im = ax[0].imshow(cm, cmap="RdBu", vmin=-1, vmax=1)
    ax[0].set_xticks(range(len(cm)), cm.columns, rotation=60, ha="right")
    ax[0].set_yticks(range(len(cm)), cm.index)
    ax[0].grid(False)
    for i in range(len(cm)):
        for j in range(len(cm)):
            ax[0].text(j, i, f"{cm.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax[0].set_title("Weekly revenue by country (Pearson)")
    fig.colorbar(im, ax=ax[0], fraction=.04)
    ax[1].scatter(pr.r_levels, pr.r_changes, color=COL[0])
    ax[1].plot([-1, 1], [-1, 1], color="grey")
    ax[1].set_xlabel("r (levels)")
    ax[1].set_ylabel("r (changes)")
    ax[1].set_title("Levels vs changes")
    a_, b_ = pr.iloc[0].a, pr.iloc[0].b
    lags, c = ccf(wk[a_].to_numpy(), wk[b_].to_numpy(), 8)
    ax[2].vlines(lags, 0, c, color=COL[0], lw=3)
    ax[2].axhspan(-1.96 / math.sqrt(len(wk)), 1.96 / math.sqrt(len(wk)), color="grey", alpha=.2)
    ax[2].set_title(f"CCF: {a_} -> {b_}")
    ax[2].set_xlabel("lag, weeks")
    save(fig, out, "l4_5_correlation.png")


def plot_synthesis(y, sims, tbl, out):
    ph = y.index.dayofweek
    fig, ax = plt.subplots(2, 2, figsize=(14, 8))
    ax[0, 0].plot(y.index, y, color=COL[0], lw=.8, label="real")
    ax[0, 0].plot(y.index, sims[0], color=COL[1], lw=.8, alpha=.85, label="synthetic")
    ax[0, 0].set_title("Real vs synthetic")
    ax[0, 0].legend()
    A = np.array([acf(gapfill(s), nlags=30, fft=True)[1:] for s in sims])
    L = np.arange(1, 31)
    ax[0, 1].fill_between(L, *np.percentile(A, [2.5, 97.5], 0), color=COL[1], alpha=.25, label="95% ensemble")
    ax[0, 1].plot(L, acf(gapfill(y), nlags=30, fft=True)[1:], color=COL[0], lw=2, label="real")
    ax[0, 1].set_title("ACF")
    ax[0, 1].legend()
    P = np.array([[s[ph == k].mean() for k in range(7)] for s in sims])
    ax[1, 0].fill_between(range(7), *np.percentile(P, [2.5, 97.5], 0), color=COL[1], alpha=.25, label="95% ensemble")
    ax[1, 0].plot(range(7), [y[ph == k].mean() for k in range(7)], "o-", color=COL[0], label="real")
    ax[1, 0].set_xticks(range(7), WD)
    ax[1, 0].set_title("Average revenue by day of week")
    ax[1, 0].legend()
    qq = np.linspace(.01, .97, 97)
    pooled = np.concatenate([s.dropna().to_numpy() for s in sims[:50]])
    ax[1, 1].scatter(np.quantile(pooled, qq), np.quantile(y.dropna(), qq), s=12, color=COL[6])
    mx = np.quantile(y.dropna(), .97)
    ax[1, 1].plot([0, mx], [0, mx], color="grey")
    ax[1, 1].set_title("Q-Q: real vs synthetic")
    save(fig, out, "l4_6_synthetic.png")


if __name__ == "__main__":
    main()
