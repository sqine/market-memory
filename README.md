# market-memory

**Do financial returns remember their past, and is gold price behaviour chaotic? A re-test of two classic claims against proper null models.**

This repository reproduces a fall-2025 Investment Engineering assignment (Hurst exponent; correlation dimension and Lyapunov exponent) and replaces its weak comparison (actual vs **one** shuffled series) with null distributions and surrogate tests. Every number below comes from `notebooks/` and is saved in `results/`.

## At a glance

| Question | Method | Result |
|---|---|---|
| Do returns have long memory? | R/S Hurst exponent on 13 assets × 3 frequencies; null distribution from 500 shuffles; Benjamini–Hochberg correction across 39 tests | 7 of 39 tests have p < 0.05 (Bitcoin at all 3 frequencies, Ethereum at 2). **None survive multiple-testing correction** (smallest q = 0.18) |
| Is H = 0.5 the right benchmark? | Mean H of shuffled (memoryless) series | Shuffled series give H = 0.541 – 0.569 on average. Comparing with 0.5 makes everything look persistent |
| Was the original method reliable? | Place the original single-shuffle values in the 500-shuffle distribution | 25 of 26 single-shuffle values fall inside the 95% band. Of 12 cases the original read as "memory", 4 hold up |
| Is gold low-dimensional chaos? | Correlation dimension (Grassberger–Procaccia) and Rosenstein Lyapunov exponent vs 19 shuffled and 19 phase-randomized surrogates | Different from shuffled, **not** different from phase-randomized at m = 10 (D2 p = 0.10, λ p = 0.25). The structure is linear autocorrelation, not chaos |

**Takeaway:** most "memory" and "chaos" in the original work came from the benchmark, not the data. With the right null, equity indices and large caps look like random walks, crypto shows consistent but statistically fragile persistence, and gold shows no evidence of low-dimensional chaos.

## 1. Problem

- **Long memory.** Is the Hurst exponent H of log returns different from a memoryless series? H > 0.5 would mean trends persist; H < 0.5 would mean they revert. If returns have memory, past returns contain information about future ones, which matters for momentum strategies and for scaling risk across horizons (the square-root-of-time rule assumes no memory).
- **Chaos.** Is the gold price driven by a low-dimensional deterministic system (in principle short-term predictable) or by noise?

The original assignment answered both by comparing the actual value with a single shuffled copy. One shuffle is one random draw; it can land anywhere. The core change here is to **compare against a distribution**, and for chaos, against a null that keeps the autocorrelation.

## 2. Data

| Analysis | Series | Frequency | Period |
|---|---|---|---|
| Hurst | S&P 500, NASDAQ, KOSPI, Apple, Google, Intel, Coca-Cola, NVIDIA, Tesla, Samsung Electronics, SK hynix, Bitcoin, Ethereum | Daily, weekly, monthly log returns | Listing / first available date to 2024-12. From 11,343 daily returns (S&P 500) to 85 monthly returns (Ethereum) |
| Chaos | Gold futures (GC=F), US CPI (FRED CPIAUCSL) | Monthly detrended price; daily log returns | 2000-08 – 2025-08 (N = 301); 2017-10-30 – 2025-10-13 (N = 2,000) |

Source: Yahoo Finance closes and FRED, the same CSVs used in the assignment. Data is not committed; `scripts/download_data.py` downloads it again (adjusted prices may differ slightly after vendor revisions).

## 3. Methods

### 3-1. Hurst exponent

| Step | Detail | Why |
|---|---|---|
| R/S estimate | Split returns into windows of 20 log-spaced sizes from 10 to n/2, average the rescaled range per size, H = slope of log(R/S) on log(size) | Same as the original, so the original numbers can be reproduced first |
| Null distribution | Shuffle the return order 500 times; one-sided p = share of shuffled H ≥ actual H | Shuffling keeps the return distribution and removes only time order. R/S is biased upward in finite samples, so the right benchmark is this distribution, not 0.5 |
| Multiple testing | Benjamini–Hochberg false discovery rate across all 39 tests | With 39 tests, 1.95 results with p < 0.05 are expected by chance alone |

### 3-2. Correlation dimension and Lyapunov exponent

| Step | Detail | Why |
|---|---|---|
| Detrending | Monthly log gold price regressed on log CPI and a time trend; residual kept | Same as the original: removes inflation and the long-run trend |
| Correlation dimension D2(m) | Delay embedding m = 1 – 10; Chebyshev-distance correlation integral C(r); D2 = log-log slope where C is between 0.001 and 0.1 | For a deterministic system D2 saturates as m grows; for noise it keeps rising with m |
| Largest Lyapunov exponent | Rosenstein (1993): slope of the mean log divergence of nearest-neighbour trajectories (m = 5, τ = 2, t = 1 – 10) | A positive value means sensitivity to initial conditions, a necessary condition for chaos |
| Surrogates | 19 shuffled (as in the original) and 19 phase-randomized series | Shuffling also destroys autocorrelation. Phase randomization keeps the power spectrum (autocorrelation) and destroys only non-linear structure. Evidence for chaos requires a difference from **both**. 19 surrogates give a minimum rank p of 0.05 |

## 4. Results

### 4-1. Reproducing the original (`results/hurst_original_check.csv`)

- **24 of 26** original Hurst values (weekly and monthly, 13 assets) are reproduced to four decimals. The two exceptions are SK hynix (weekly 0.5336 → 0.5590, monthly 0.5320 → 0.5575); the cause was not identified.
- **25 of 26** of the original single-shuffle values fall inside the 500-shuffle 95% band, so they were ordinary random draws, not a stable benchmark.
- The original read "H above the single shuffle" as memory in 12 of 26 cases. Against the 500-shuffle null, **4** of those 12 are significant at 5%.

### 4-2. Hurst exponents against the null (`results/hurst_table.csv`)

Cells: H (shuffle mean, one-sided p). `*` = p < 0.05.

| Asset | Daily | Weekly | Monthly |
|---|---|---|---|
| S&P 500 | 0.540 (0.537, 0.465) | 0.555 (0.548, 0.397) | 0.610 (0.565, 0.198) |
| NASDAQ | 0.575 (0.538, 0.036) * | 0.576 (0.548, 0.152) | 0.612 (0.562, 0.164) |
| KOSPI | 0.547 (0.542, 0.411) | 0.549 (0.552, 0.527) | 0.577 (0.569, 0.439) |
| Apple | 0.539 (0.537, 0.463) | 0.551 (0.549, 0.451) | 0.560 (0.560, 0.513) |
| Google | 0.522 (0.541, 0.808) | 0.540 (0.557, 0.689) | 0.567 (0.573, 0.547) |
| Intel | 0.522 (0.537, 0.770) | 0.527 (0.547, 0.768) | 0.520 (0.562, 0.806) |
| Coca-Cola | 0.495 (0.537, 0.976) | 0.499 (0.546, 0.956) | 0.524 (0.567, 0.828) |
| NVIDIA | 0.546 (0.540, 0.393) | 0.561 (0.552, 0.371) | 0.571 (0.567, 0.485) |
| Tesla | 0.577 (0.546, 0.106) | 0.599 (0.558, 0.158) | 0.706 (0.576, 0.044) * |
| Samsung Electronics | 0.520 (0.542, 0.832) | 0.518 (0.552, 0.846) | 0.520 (0.566, 0.770) |
| SK hynix | 0.550 (0.542, 0.347) | 0.559 (0.551, 0.391) | 0.558 (0.568, 0.597) |
| Bitcoin | 0.606 (0.547, 0.006) * | 0.655 (0.563, 0.014) * | 0.789 (0.583, 0.020) * |
| Ethereum | 0.603 (0.548, 0.014) * | 0.666 (0.568, 0.028) * | 0.765 (0.582, 0.070) |

**By frequency** (`results/hurst_by_frequency.csv`)

| Frequency | Mean actual H | Mean shuffled H | Null std (range across assets) | p < 0.05 | BH q < 0.10 |
|---|---|---|---|---|---|
| Daily | 0.5494 | 0.5410 | 0.018 – 0.026 | 3 / 13 | 0 |
| Weekly | 0.5657 | 0.5531 | 0.027 – 0.053 | 2 / 13 | 0 |
| Monthly | 0.6060 | 0.5692 | 0.048 – 0.118 | 2 / 13 | 0 |

**The seven p < 0.05 results**

| Frequency | Asset | H | Shuffle mean | Excess | p | BH q |
|---|---|---|---|---|---|---|
| Daily | Bitcoin | 0.6063 | 0.5468 | +0.0595 | 0.006 | 0.182 |
| Daily | Ethereum | 0.6033 | 0.5477 | +0.0556 | 0.014 | 0.182 |
| Daily | NASDAQ | 0.5748 | 0.5383 | +0.0365 | 0.036 | 0.234 |
| Weekly | Bitcoin | 0.6553 | 0.5625 | +0.0928 | 0.014 | 0.182 |
| Weekly | Ethereum | 0.6655 | 0.5685 | +0.0970 | 0.028 | 0.218 |
| Monthly | Bitcoin | 0.7886 | 0.5825 | +0.2060 | 0.020 | 0.195 |
| Monthly | Tesla | 0.7061 | 0.5758 | +0.1303 | 0.044 | 0.245 |

What this shows:

- **The 0.5 benchmark is wrong for R/S.** Memoryless shuffled series average 0.541 (daily), 0.553 (weekly) and 0.569 (monthly). The original concluded that the S&P 500 (monthly 0.6102) and KOSPI (0.5765) are biased random walks; against the null their p-values are 0.198 and 0.439.
- **Lower frequency means wider null bands.** The null standard deviation grows from 0.018 – 0.026 (daily) to 0.048 – 0.118 (monthly), because monthly series are short. A monthly H of 0.70 can be noise; Ethereum's monthly 0.765 (85 returns) has p = 0.070.
- **Indices and large caps are consistent with no memory.** S&P 500, KOSPI, Apple, Google, Intel, Coca-Cola, NVIDIA, Samsung Electronics and SK hynix are insignificant at every frequency. Coca-Cola, Intel, Google and Samsung Electronics sit below their null means at all three frequencies (mild mean reversion, not significant).
- **Crypto is the only consistent signal.** Bitcoin is significant at all three frequencies and Ethereum at two, with the largest excess H. Taken together, 7 significant results out of 39 would occur with probability 0.003 if all tests were independent and memoryless. But the tests are not independent (the same asset appears three times), and after Benjamini–Hochberg correction no single test survives (smallest q = 0.182). The crypto result is a consistent pattern, not a confirmed finding.

![hurst](results/figures/hurst_null.png)

Grey bars: 95% band of 500 shuffles. Red dots: p < 0.05.

### 4-3. Correlation dimension and Lyapunov exponent (`results/d2_monthly.csv`, `results/d2_daily.csv`, `results/lyapunov.csv`)

**Correlation dimension D2(m), monthly detrended gold price (N = 301)**

| m | Actual | Shuffle mean | Phase mean | p (below shuffle) | p (below phase) |
|---|---|---|---|---|---|
| 2 | 1.91 | 2.01 | 1.90 | 0.15 | 0.65 |
| 4 | 3.08 | 3.53 | 3.23 | 0.05 | 0.20 |
| 6 | 3.53 | 4.83 | 3.94 | 0.05 | 0.05 |
| 7 | 3.80 | 5.44 | 4.20 | 0.05 | 0.05 |
| 8 | 3.89 | 5.93 | 4.34 | 0.05 | 0.10 |
| 10 | 4.14 | 6.90 | 4.59 | 0.05 | 0.10 |

**Correlation dimension D2(m), daily gold log returns (N = 2,000)**

| m | Actual | Shuffle mean | Phase mean | p (below shuffle) | p (below phase) |
|---|---|---|---|---|---|
| 4 | 3.59 | 3.62 | 3.74 | 0.20 | 0.05 |
| 6 | 4.96 | 4.76 | 5.13 | 1.00 | 0.05 |
| 8 | 5.86 | 5.72 | 6.48 | 0.80 | 0.05 |
| 10 | 6.54 | 6.56 | 7.46 | 0.55 | 0.05 |

**Largest Lyapunov exponent**

| Series | Actual λ | Shuffle mean [min, max] | p (above shuffle) | Phase mean [min, max] | p (above phase) |
|---|---|---|---|---|---|
| Monthly detrended price | 0.1072 | 0.0371 [0.0322, 0.0427] | 0.05 | 0.0974 [0.0868, 0.1105] | 0.25 |
| Daily log returns | 0.0423 | 0.0440 [0.0417, 0.0474] | 0.90 | 0.0434 [0.0422, 0.0445] | 0.95 |

What this shows:

- **Monthly detrended price.** Against shuffled series it looks like the original conclusion: D2 levels off near 4 while shuffled D2 keeps rising to 6.90 (p = 0.05 from m = 3 to 10), and λ is 2.9 times the shuffled mean (0.1072 vs 0.0371). Against phase-randomized series, which keep the autocorrelation, the gap mostly closes: D2 is lower only at m = 6 and 7 (p = 0.05), not at m = 8 – 10 (p = 0.10), and λ (0.1072) lies inside the phase-randomized range [0.0868, 0.1105]. **The apparent low dimension is explained by linear autocorrelation, not non-linear determinism.**
- **Daily log returns.** D2 matches the shuffled series (6.54 vs 6.56 at m = 10) and is below the phase-randomized series at every m from 3. Since shuffled and actual agree, the difference is in the return distribution, not in time structure: phase randomization pushes the distribution towards normal, while real returns are fat-tailed. The log-divergence curve saturates at the first step, so λ carries no information here.
- **Conclusion: no evidence of low-dimensional chaos in gold.**

![chaos](results/figures/chaos_overview.png)

## 5. Limitations

- **Statistical power.** After correcting for 39 tests nothing is significant, but the monthly series are short (85 – 479 returns) and the null bands are wide. "Not significant" here does not prove "no memory".
- **R/S is sensitive to short-term autocorrelation.** Modified R/S (Lo, 1991) or detrended fluctuation analysis (DFA) were not used as cross-checks.
- **Surrogates.** Phase randomization also changes the marginal distribution; IAAFT surrogates, which keep the distribution, would be stricter. With 19 surrogates the p-value resolution is 0.05, and the D2 tests across m were not corrected for multiple testing.
- **Short series for D2.** 301 monthly observations is small for a correlation dimension, which is biased downward on short series.
- **Fixed parameters.** Embedding delay τ and the fit ranges (C between 0.001 and 0.1; t from 1 to 10) were fixed, not chosen by mutual information or false nearest neighbours.
- **Changes from the original.** The original Lyapunov value (0.00121) used random sampling and could not be reproduced; the original `lyapunov.py` Rosenstein method is used instead. The SK hynix Hurst difference is unexplained.

## 6. Reproduce

```bash
pip install -r requirements.txt
python scripts/download_data.py     # creates data/raw/ (yfinance, FRED)
bash scripts/run_all.sh             # 13 tests, then build and execute the 2 notebooks, refreshing results/
```

The tests check that the vectorized R/S equals a loop implementation, that original values are reproduced, that the logistic map (λ > 0, low D2) is separated from white noise (high D2), and that phase randomization preserves the power spectrum. Settings are in [`configs/base.yaml`](configs/base.yaml).
