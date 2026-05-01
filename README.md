# IEEE 14-Bus Load Flow Analysis — Newton-Raphson Method

A Python implementation of power flow analysis on the IEEE 14-bus test system using the Newton-Raphson numerical method — built from scratch without ETAP or PSCAD.

## What It Does

- Builds the **Y-bus admittance matrix** from branch impedance data
- Solves the **non-linear power flow equations** iteratively using Newton-Raphson
- Outputs voltage magnitudes and angles at every bus
- Calculates **active/reactive power flows** and losses on all 20 branches
- Flags any buses outside the ±5% voltage limit (0.95–1.05 pu)
- Generates a 4-panel results plot

## Results Summary

| Metric | Value |
|--------|-------|
| Convergence | 6 iterations |
| Final mismatch | 7.83 × 10⁻⁷ pu |
| Total active power loss | 9.37 MW |
| Total reactive power loss | 54.8 MVAr |
| Buses within voltage limits | 10 / 14 |

## System Overview

The IEEE 14-bus system is a benchmark test network modelling part of the American Electric Power grid (1960s). It contains:
- **14 buses** (1 slack, 4 PV generators, 9 PQ load buses)
- **20 branches** (transmission lines + transformers)
- **259 MW** of total load

## Installation

```bash
pip install numpy matplotlib pandas
```

## Usage

```bash
python ieee14_loadflow.py
```

Outputs:
- Terminal printout of all bus voltages, angles, and power injections
- `ieee14_loadflow_results.png` — voltage profile, angle profile, line flows, convergence curve

## How Newton-Raphson Works

1. Start with a flat voltage profile (all buses at 1.0 pu, 0° angle)
2. Calculate power mismatch between scheduled and calculated injections
3. Build the **Jacobian matrix** (partial derivatives of P and Q)
4. Solve `J · Δx = ΔS` for voltage corrections
5. Update voltages and angles
6. Repeat until mismatch < 1 × 10⁻⁶ pu

Typically converges in 3–6 iterations — much faster than Gauss-Seidel.

## Real-World Relevance

Load flow analysis is run daily by utilities like Hydro One, OPG, and IESO to:
- Verify voltage limits before switching operations
- Plan N-1 contingency scenarios (what if a line trips?)
- Study the impact of new generation (solar, wind) on the grid
- Set protection relay parameters

## Tech Stack

- `numpy` — matrix operations and complex number math
- `matplotlib` — result visualization
- `pandas` — tabular results formatting

## File Structure

```
ieee14_loadflow.py       # Main solver — all logic in one file
README.md                # This file
ieee14_loadflow_results.png  # Generated output plot
```

## Author

**Uday Uppal** — Electrical Engineering student, Power Systems focus.
```
