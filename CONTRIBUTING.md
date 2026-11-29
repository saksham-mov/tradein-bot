# QuantLab X v3 — Engineering & Honesty Constitution (DO NOT BUILD)

Every contributor and automated agent working in this repository MUST enforce these hard constraints:

## 1. Explicitly Forbidden Components ("Do Not Build")
- **NO Reinforcement Learning (RL)** for trading or execution (academic simulation only; zero credible out-of-sample reliability on low-SNR financial series).
- **NO Deep Sequence Models** (LSTM, GRU, Transformers, PatchTST, Informer, N-BEATS) — tree ensembles (GBDT) beat deep nets at ~2k–10k daily tabular samples with far lower variance.
- **NO Tick Imbalance Bars** unless multi-year raw L1 trade-tick archives are locally stored and checksummed.
- **NO CME-Gap Fade Strategies** (empirically invalidated negative result vs equidistant synthetic controls).
- **NO DCA / Grid / 3Commas-style martingale averaging bots** (no credible long-sample statistical edge; tail-risk hiding).
- **NO Day-of-Week or Calendar Priors** without out-of-sample tearsheet verification (`|RankIC| >= 0.02`, positive ICIR).
- **NO Real Money Orders or Broker Signing** — this is a strictly paper-only system consuming public read-only market endpoints.
- **NO Unvalidated Features or Uncalibrated Claims** — no feature ships without passing a point-in-time tearsheet check; every displayed UI metric carries a gate level (`L1`–`L4`), uncertainty interval, and `dataset_version`.

## 2. Hard Methodological Rules
1. **Execution alignment**: Any signal generated on bar `t` close fills strictly no earlier than bar `t+1` open (`fillBarIdx === signalBarIdx + 1`).
2. **Walk-forward hygiene**: All rolling ML splits use purge (`>= horizon`) + embargo (`>= 1%` or `>= 2` bars). Standardization, feature selection, and probability calibration are fitted inside training/calibration splits ONLY.
3. **Multiple-testing accounting**: Every parameter configuration evaluated in a sweep increments the cumulative registry `N` used by Deflated Sharpe Ratio (DSR) and PBO/CSCV.
4. **Chan invariance**: Every systematic strategy must pass the truncation test (`positions(full) === positions(truncated)` up to `T - N`) and stay within `<= 5` free parameters (`>= 252` data points per parameter).
5. **UI Honesty**: Gate verdicts live on the homepage. Single-session paper P&L is labeled `"one sample — not a result"`.
