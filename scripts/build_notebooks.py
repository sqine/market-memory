from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]

SETUP = r'''import sys, yaml
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
pd.set_option("display.width", 200)
CFG = yaml.safe_load(open(ROOT / "configs/base.yaml"))
RES = ROOT / "results"; (RES / "figures").mkdir(parents=True, exist_ok=True)
NAME = {"S&P 500": "S&P 500", "NASDAQ": "NASDAQ", "KOSPI": "KOSPI", "Apple": "Apple", "Google": "Google", "Intel": "Intel",
        "cocacola": "Coca-Cola", "nvdia": "NVIDIA", "tesla": "Tesla", "Samsung": "Samsung Electronics", "sk hynix": "SK hynix",
        "Bitcoin": "Bitcoin", "eth": "Ethereum"}
FREQ = {"1d": "daily", "1wk": "weekly", "1mo": "monthly"}'''

ORIGINAL = r'''ORIG = {
    ("1wk", "S&P 500"): (0.5547, 0.4918), ("1wk", "NASDAQ"): (0.5763, 0.5211), ("1wk", "Apple"): (0.5506, 0.5923),
    ("1wk", "Bitcoin"): (0.6553, 0.6016), ("1wk", "KOSPI"): (0.5495, 0.5254), ("1wk", "Samsung"): (0.5178, 0.5458),
    ("1wk", "Google"): (0.5399, 0.6052), ("1wk", "Intel"): (0.5266, 0.5144), ("1wk", "cocacola"): (0.4994, 0.5222),
    ("1wk", "nvdia"): (0.5611, 0.5790), ("1wk", "tesla"): (0.5990, 0.5901), ("1wk", "sk hynix"): (0.5336, 0.5661),
    ("1wk", "eth"): (0.6655, 0.5291),
    ("1mo", "S&P 500"): (0.6102, 0.6159), ("1mo", "NASDAQ"): (0.6122, 0.5124), ("1mo", "Apple"): (0.5604, 0.5762),
    ("1mo", "Bitcoin"): (0.7886, 0.6156), ("1mo", "KOSPI"): (0.5765, 0.5977), ("1mo", "Samsung"): (0.5198, 0.5465),
    ("1mo", "Google"): (0.5674, 0.5819), ("1mo", "Intel"): (0.5196, 0.5119), ("1mo", "cocacola"): (0.5245, 0.5313),
    ("1mo", "nvdia"): (0.5705, 0.6883), ("1mo", "tesla"): (0.7061, 0.5131), ("1mo", "sk hynix"): (0.5320, 0.5876),
    ("1mo", "eth"): (0.7653, 0.6983),
}'''


def hurst_nb():
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    return [
        md("""# 01. Hurst exponent (R/S analysis)

- Original assignment (Investment Engineering, fall 2025): R/S Hurst exponents for 13 assets on weekly and monthly log returns, each compared with **one** shuffled ("scrambled") copy.
- Here the same R/S calculation is reproduced first. Then the returns are shuffled **500 times** to build a null distribution (no memory), and each H is judged by its one-sided p-value.
- Data: Yahoo Finance closes (the CSVs used in the assignment), through 2024-12."""),
        code(SETUP + "\n" + r'''from market_memory.hurst import hurst_test, log_returns, rs_hurst
H = CFG["hurst"]
def load(name, unit):
    return pd.read_csv(ROOT / H["data_dir"] / f"{name}_{unit}.csv")["Close"]'''),
        md("## 1. Reproducing the original values (unscrambled)"),
        code(ORIGINAL + "\n" + r'''rep = pd.DataFrame([{"freq": u, "asset": a, "original_h": h, "recomputed_h": rs_hurst(log_returns(load(a, u))), "original_scrambled_once": s}
                    for (u, a), (h, s) in ORIG.items()])
rep["diff"] = rep["recomputed_h"] - rep["original_h"]
print("matching to 4 decimals:", int((rep["diff"].abs() < 5e-5).sum()), "/", len(rep))
rep.round(4)'''),
        md("## 2. Against a 500-shuffle null distribution"),
        code(r'''rows = []
for u in H["units"]:
    for a in H["assets"]:
        r = hurst_test(load(a, u), n_shuffles=H["n_shuffles"], seed=H["seed"])
        rows.append({"freq": u, "asset": a, **{k: v for k, v in r.items()}})
tab = pd.DataFrame(rows)
tab["significant_5pct"] = tab["p_value"] < 0.05
p = tab["p_value"].to_numpy(); order = np.argsort(p); n = len(p)
q = np.empty(n); q[order] = np.minimum.accumulate((p[order] * n / np.arange(1, n + 1))[::-1])[::-1]
tab["q_bh"] = np.minimum(q, 1.0)
tab["significant_bh_10pct"] = tab["q_bh"] < 0.10
tab.insert(2, "asset_name", tab["asset"].map(NAME))
tab.to_csv(RES / "hurst_table.csv", index=False)
tab.round(4)'''),
        md("## 3. Where did the original single shuffle fall in the null distribution?"),
        code(r'''chk = rep.merge(tab[["freq", "asset", "null_mean", "null_lo", "null_hi", "p_value"]], on=["freq", "asset"])
chk["once_inside_95"] = chk["original_scrambled_once"].between(chk["null_lo"], chk["null_hi"])
chk["original_says_memory"] = chk["original_h"] > chk["original_scrambled_once"]
chk.insert(2, "asset_name", chk["asset"].map(NAME))
chk.to_csv(RES / "hurst_original_check.csv", index=False)
print("original single shuffle inside the 95% null band:", int(chk["once_inside_95"].sum()), "/", len(chk))
print("original 'H > scrambled' (read as memory):", int(chk["original_says_memory"].sum()), "/", len(chk))
print("of those, significant against the 500-shuffle null:", int((chk["original_says_memory"] & (chk["p_value"] < 0.05)).sum()))
chk.round(4)'''),
        md("## 4. Summary tables"),
        code(r'''piv = tab.pivot(index="asset", columns="freq", values=["H", "null_mean", "p_value"]).reindex(H["assets"])
lines = ["| Asset | " + " | ".join(f"{FREQ[u]} H (null mean, p)" for u in H["units"]) + " |", "|---|" + "---|" * len(H["units"])]
for a in H["assets"]:
    cells = []
    for u in H["units"]:
        h, m, pv = piv.loc[a, ("H", u)], piv.loc[a, ("null_mean", u)], piv.loc[a, ("p_value", u)]
        cells.append(f"{h:.3f} ({m:.3f}, {pv:.3f}){' *' if pv < 0.05 else ''}")
    lines.append(f"| {NAME[a]} | " + " | ".join(cells) + " |")
md_t = "\n".join(lines)
(RES / "hurst_summary.md").write_text(md_t + "\n")
print(md_t)
byf = tab.groupby("freq").agg(mean_h=("H", "mean"), mean_null=("null_mean", "mean"), mean_null_std=("null_std", "mean"),
                              n_sig_5pct=("significant_5pct", "sum"), n_sig_bh_10pct=("significant_bh_10pct", "sum")).reindex(H["units"])
byf.to_csv(RES / "hurst_by_frequency.csv")
print(); print(byf.round(4))
print(); print(tab[tab["significant_5pct"]][["freq", "asset_name", "H", "null_mean", "excess", "p_value", "q_bh"]].round(4).to_string(index=False))'''),
        md("## 5. Figure"),
        code(r'''fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
for ax, u in zip(axes, H["units"]):
    d = tab[tab["freq"] == u].set_index("asset").reindex(H["assets"])
    y = np.arange(len(d))
    ax.hlines(y, d["null_lo"], d["null_hi"], color="lightgray", lw=6, label="500 shuffles, 95% band")
    ax.scatter(d["null_mean"], y, color="gray", s=12, label="shuffle mean")
    ax.scatter(d["H"], y, color=np.where(d["p_value"] < 0.05, "crimson", "steelblue"), zorder=3, label="actual H (red = p < 0.05)")
    ax.axvline(0.5, color="k", ls=":", lw=1)
    ax.set_yticks(y); ax.set_yticklabels([NAME[a] for a in d.index]); ax.set_title(f"{FREQ[u]} log returns"); ax.grid(alpha=.3)
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=9, frameon=False)
plt.tight_layout(rect=(0, 0.06, 1, 1)); plt.savefig(RES / "figures/hurst_null.png", dpi=150); plt.show()'''),
    ]


def chaos_nb():
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    return [
        md("""# 02. Correlation dimension and Lyapunov exponent (gold)

- Original assignment: monthly gold prices regressed on CPI and a time trend; the residual (detrended price) was used for the correlation dimension and the Lyapunov exponent, compared with one shuffled copy.
- Shuffling also destroys autocorrelation, so "different from shuffled" can come from plain autocorrelation rather than chaos.
- Added here: **phase-randomized surrogates**, which keep the autocorrelation (power spectrum) and remove only non-linear structure. Only a difference from these counts as evidence of non-linear determinism.
- 19 surrogates of each kind, so the smallest one-sided rank p-value is 0.05."""),
        code(SETUP + "\n" + r'''from market_memory.chaos import (correlation_dimension, detrend_with_cpi, lyapunov_rosenstein,
                                  phase_surrogate, shuffle_surrogate, zscore)
C = CFG["chaos"]
gold = pd.read_csv(ROOT / C["gold_file"], parse_dates=["Date"]).set_index("Date")["Price"].dropna()
cpi = pd.read_csv(ROOT / C["cpi_file"], parse_dates=["DATE"]).set_index("DATE")["CPIAUCSL"]
monthly = gold.resample("MS").first().dropna()
detr = detrend_with_cpi(monthly, cpi)
daily_ret = np.log(gold / gold.shift(1)).dropna().iloc[-C["daily_window"]:]
SERIES = {"Monthly detrended price": zscore(detr.values), f"Daily log returns (last {C['daily_window']} days)": zscore(daily_ret.values)}
print(f"monthly: {detr.index.min().date()} – {detr.index.max().date()}, N={len(detr)}")
print(f"daily: {daily_ret.index.min().date()} – {daily_ret.index.max().date()}, N={len(daily_ret)}")'''),
        md("## 1. Correlation dimension D2(m): actual vs shuffled vs phase-randomized"),
        code(r'''radii = np.logspace(-2, 0.7, 40)
m_values = list(range(C["m_range"][0], C["m_range"][1] + 1))
rng = np.random.default_rng(C["seed"])
d2 = {}
for name, x in SERIES.items():
    sh = [shuffle_surrogate(x, rng) for _ in range(C["n_surrogates"])]
    ph = [phase_surrogate(x, rng) for _ in range(C["n_surrogates"])]
    rows = []
    for m in m_values:
        obs = correlation_dimension(x, m, radii, C["tau"])
        s_sh = np.array([correlation_dimension(s, m, radii, C["tau"]) for s in sh])
        s_ph = np.array([correlation_dimension(s, m, radii, C["tau"]) for s in ph])
        rows.append({"m": m, "actual": obs, "shuffle_mean": np.nanmean(s_sh), "shuffle_min": np.nanmin(s_sh),
                     "phase_mean": np.nanmean(s_ph), "phase_min": np.nanmin(s_ph),
                     "p_below_shuffle": (np.sum(s_sh <= obs) + 1) / (len(s_sh) + 1),
                     "p_below_phase": (np.sum(s_ph <= obs) + 1) / (len(s_ph) + 1)})
    d2[name] = pd.DataFrame(rows).set_index("m")
    d2[name].to_csv(RES / f"d2_{'monthly' if name.startswith('Monthly') else 'daily'}.csv")
    print(name); display(d2[name].round(3))'''),
        md("## 2. Largest Lyapunov exponent (Rosenstein)"),
        code(r'''L = C["lyap"]
stat = lambda x: lyapunov_rosenstein(x, m=L["m"], tau=L["tau"], max_t=L["max_t"], fit_range=tuple(L["fit_range"]))["lyap"]
rng = np.random.default_rng(C["seed"] + 1)
ly_rows, curves = [], {}
for name, x in SERIES.items():
    obs = lyapunov_rosenstein(x, m=L["m"], tau=L["tau"], max_t=L["max_t"], fit_range=tuple(L["fit_range"]))
    curves[name] = obs["log_div"]
    for kind, gen in [("shuffle", shuffle_surrogate), ("phase", phase_surrogate)]:
        s = np.array([stat(gen(x, rng)) for _ in range(C["n_surrogates"])])
        ly_rows.append({"series": name, "surrogate": kind, "actual_lambda": obs["lyap"], "surrogate_mean": s.mean(), "surrogate_min": s.min(),
                        "surrogate_max": s.max(), "p_above": (np.sum(s >= obs["lyap"]) + 1) / (len(s) + 1),
                        "p_below": (np.sum(s <= obs["lyap"]) + 1) / (len(s) + 1)})
ly = pd.DataFrame(ly_rows)
ly.to_csv(RES / "lyapunov.csv", index=False)
ly.round(4)'''),
        md("## 3. Summary table"),
        code(r'''lines = ["| Series | N | D2(m=10) actual | shuffle mean | phase mean | p(below phase) | λ actual | λ phase mean | p(λ above phase) |", "|---|---|---|---|---|---|---|---|---|"]
for name, x in SERIES.items():
    r = d2[name].loc[m_values[-1]]
    l = ly[(ly["series"] == name) & (ly["surrogate"] == "phase")].iloc[0]
    lines.append(f"| {name} | {len(x)} | {r['actual']:.2f} | {r['shuffle_mean']:.2f} | {r['phase_mean']:.2f} | {r['p_below_phase']:.2f} | "
                 f"{l['actual_lambda']:.4f} | {l['surrogate_mean']:.4f} | {l['p_above']:.2f} |")
md_t = "\n".join(lines)
(RES / "chaos_summary.md").write_text(md_t + "\n")
print(md_t)'''),
        md("## 4. Figure"),
        code(r'''fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, (name, t) in zip(axes[:2], d2.items()):
    ax.plot(t.index, t["actual"], "o-", color="crimson", label="actual")
    ax.plot(t.index, t["shuffle_mean"], "s--", color="gray", label="shuffle mean")
    ax.plot(t.index, t["phase_mean"], "^--", color="steelblue", label="phase-randomized mean")
    ax.plot(t.index, t.index, ":", color="k", lw=1, label="D2 = m")
    ax.set_title(f"Correlation dimension D2(m): {name}", fontsize=10); ax.set_xlabel("embedding dimension m"); ax.legend(fontsize=8); ax.grid(alpha=.3)
for name, c in curves.items():
    axes[2].plot(np.arange(len(c)), c, label=name)
lo, hi = CFG["chaos"]["lyap"]["fit_range"]
axes[2].axvspan(lo, hi, color="gold", alpha=.2, label="slope fit range")
axes[2].set_title("Rosenstein mean log divergence"); axes[2].set_xlabel("t (steps)"); axes[2].legend(fontsize=8); axes[2].grid(alpha=.3)
plt.tight_layout(); plt.savefig(RES / "figures/chaos_overview.png", dpi=150); plt.show()'''),
    ]


def main():
    (ROOT / "notebooks").mkdir(exist_ok=True)
    for name, cells in [("01_hurst.ipynb", hurst_nb()), ("02_chaos.ipynb", chaos_nb())]:
        nb = nbf.v4.new_notebook(); nb.cells = cells
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nbf.write(nb, ROOT / "notebooks" / name)
        print("wrote", name)


if __name__ == "__main__":
    main()
