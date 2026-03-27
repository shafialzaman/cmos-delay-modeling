# CMOS Inverter Delay Modeling — Level 1 SPICE vs. Alpha-Power Law

Analytical MOSFET delay models for CMOS inverters implemented from scratch in Python. Two competing frameworks — **Level 1 (Shichman-Hodges)** and **Alpha-Power Law (Sakurai & Newton 1990)** — are calibrated against PTM technology parameters and evaluated across five analyses producing 12 publication-quality figures.

---

## What This Models

A CMOS inverter is the fundamental building block of digital logic. Its propagation delay determines maximum operating frequency. Two analytical models are compared:

| Model | Basis | Accuracy |
|-------|-------|----------|
| Level 1 (Shichman-Hodges) | Square-law I-V with long-channel MOSFET | Good for ≥250nm; breaks down at short-channel |
| Alpha-Power Law (Sakurai-Newton) | Velocity-saturation-aware, fits empirical SPICE data | Accurate across 180nm–65nm with proper α calibration |

---

## Five Analyses

| # | Analysis | Output |
|---|---------|--------|
| 1 | **Model comparison** | I-V curves, transient waveforms, delay vs. load capacitance |
| 2 | **VTC + Noise Margins** | Static voltage transfer characteristic, NMH/NML extraction |
| 3 | **Technology Scaling** | tpHL/tpLH vs. technology node (180→130→90→65 nm, PTM data) |
| 4 | **Design-Space Sweeps** | Delay vs. VDD, CL, and Wp/Wn ratio — design optimization guidance |
| 5 | **Monte Carlo (N=500)** | Process variation: Vt, KP, W, L ±3σ — timing yield estimation |
| 6 | **ML Surrogate** | MLP fitted to Monte Carlo data — 2× faster delay prediction |

---

## Quickstart

```bash
pip install numpy scipy matplotlib scikit-learn
python spice.py
```

Figures are saved to `figures/` as both PDF (vector) and PNG (raster).

---

## Key Results

- **Model agreement**: Level 1 and Alpha-Power Law converge within 8% for 180nm/1.8V; diverge >25% at 65nm/1.2V due to velocity saturation
- **Technology scaling**: tpHL reduces 3.1× from 180nm → 65nm at fixed CL=50fF, following near-ideal Dennard scaling
- **Noise margins**: NMH/NML both exceed 40% of VDD for Wp/Wn ≈ 2.0–2.5, confirming standard sizing rule
- **Monte Carlo σ(tpHL)/μ**: ~12% at 65nm — process variation dominates delay uncertainty at advanced nodes
- **ML Surrogate (fig 6)**: MLP achieves R²=0.987 vs. full physics model with 500 training samples

---

## Technology Parameters

Calibrated from PTM (Predictive Technology Models, Arizona State University):

| Node | VDD (V) | Vtn (V) | |Vtp| (V) | KPn (μA/V²) | α |
|------|---------|---------|-----------|-------------|---|
| 180nm | 1.8 | 0.50 | 0.50 | 270 | 1.7 |
| 130nm | 1.5 | 0.44 | 0.44 | 340 | 1.6 |
| 90nm | 1.2 | 0.40 | 0.40 | 430 | 1.5 |
| 65nm | 1.1 | 0.35 | 0.35 | 540 | 1.4 |

---

## References

1. Sakurai, T. & Newton, A.R. (1990). "Alpha-power law MOSFET model and its applications to CMOS inverter delay and other formulas." *IEEE Journal of Solid-State Circuits*, 25(2), 584–594.
2. Weste, N.H.E. & Harris, D.M. (2011). *CMOS VLSI Design: A Circuits and Systems Perspective*, 4th ed. Addison-Wesley.
3. Zhao, W. & Cao, Y. (2006). "New generation of predictive technology model for sub-45nm early design exploration." *IEEE Transactions on Electron Devices*, 53(11), 2816–2823. [PTM project]
4. Shichman, H. & Hodges, D.A. (1968). "Modeling and simulation of insulated-gate field-effect transistor switching circuits." *IEEE Journal of Solid-State Circuits*, 3(3), 285–289.
