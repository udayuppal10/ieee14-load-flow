"""
IEEE 14-Bus Load Flow Analysis using Newton-Raphson Method
==========================================================
Author: Uday Uppal
Description: Solves power flow for the IEEE 14-bus test system,
             outputting voltage profiles, line flows, and losses.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 1.  IEEE 14-Bus System Data
# ─────────────────────────────────────────────

# Bus data: [bus_id, type, Pd(MW), Qd(MVAr), Pg(MW), Qg(MVAr), V_mag(pu), V_ang(deg)]
# Bus types: 1=Slack, 2=PV (generator), 3=PQ (load)
bus_data = np.array([
    [1,  1,   0.0,   0.0, 232.4, -16.9, 1.060,  0.0],
    [2,  2,  21.7,  12.7,  40.0,  42.4, 1.045,  0.0],
    [3,  2,  94.2,  19.0,   0.0,  23.4, 1.010,  0.0],
    [4,  3,  47.8,  -3.9,   0.0,   0.0, 1.000,  0.0],
    [5,  3,   7.6,   1.6,   0.0,   0.0, 1.000,  0.0],
    [6,  2,  11.2,   7.5,   0.0,  12.2, 1.070,  0.0],
    [7,  3,   0.0,   0.0,   0.0,   0.0, 1.000,  0.0],
    [8,  2,   0.0,   0.0,   0.0,  17.4, 1.090,  0.0],
    [9,  3,  29.5,  16.6,   0.0,   0.0, 1.000,  0.0],
    [10, 3,   9.0,   5.8,   0.0,   0.0, 1.000,  0.0],
    [11, 3,   3.5,   1.8,   0.0,   0.0, 1.000,  0.0],
    [12, 3,   6.1,   1.6,   0.0,   0.0, 1.000,  0.0],
    [13, 3,  13.5,   5.8,   0.0,   0.0, 1.000,  0.0],
    [14, 3,  14.9,   5.0,   0.0,   0.0, 1.000,  0.0],
])

# Branch data: [from, to, R(pu), X(pu), B/2(pu), tap]
branch_data = np.array([
    [1,  2,  0.01938, 0.05917, 0.02640, 1.0],
    [1,  5,  0.05403, 0.22304, 0.02460, 1.0],
    [2,  3,  0.04699, 0.19797, 0.02190, 1.0],
    [2,  4,  0.05811, 0.17632, 0.01700, 1.0],
    [2,  5,  0.05695, 0.17388, 0.01730, 1.0],
    [3,  4,  0.06701, 0.17103, 0.00640, 1.0],
    [4,  5,  0.01335, 0.04211, 0.00000, 1.0],
    [4,  7,  0.00000, 0.20912, 0.00000, 0.978],
    [4,  9,  0.00000, 0.55618, 0.00000, 0.969],
    [5,  6,  0.00000, 0.25202, 0.00000, 0.932],
    [6,  11, 0.09498, 0.19890, 0.00000, 1.0],
    [6,  12, 0.12291, 0.25581, 0.00000, 1.0],
    [6,  13, 0.06615, 0.13027, 0.00000, 1.0],
    [7,  8,  0.00000, 0.17615, 0.00000, 1.0],
    [7,  9,  0.00000, 0.11001, 0.00000, 1.0],
    [9,  10, 0.03181, 0.08450, 0.00000, 1.0],
    [9,  14, 0.12711, 0.27038, 0.00000, 1.0],
    [10, 11, 0.08205, 0.19207, 0.00000, 1.0],
    [12, 13, 0.22092, 0.19988, 0.00000, 1.0],
    [13, 14, 0.17093, 0.34802, 0.00000, 1.0],
])

S_BASE = 100.0  # MVA base

# ─────────────────────────────────────────────
# 2.  Build Y-bus Admittance Matrix
# ─────────────────────────────────────────────

def build_ybus(bus_data, branch_data):
    n = len(bus_data)
    Y = np.zeros((n, n), dtype=complex)

    for br in branch_data:
        i = int(br[0]) - 1
        j = int(br[1]) - 1
        R, X, Bsh, tap = br[2], br[3], br[4], br[5]

        z = complex(R, X)
        y = 1.0 / z if abs(z) > 1e-10 else complex(0, 1e10)
        b = complex(0, Bsh)

        if tap == 1.0:
            Y[i, i] += y + b
            Y[j, j] += y + b
            Y[i, j] -= y
            Y[j, i] -= y
        else:
            Y[i, i] += y / (tap ** 2)
            Y[j, j] += y
            Y[i, j] -= y / tap
            Y[j, i] -= y / tap

    return Y

# ─────────────────────────────────────────────
# 3.  Newton-Raphson Solver
# ─────────────────────────────────────────────

def newton_raphson(bus_data, Y, tol=1e-6, max_iter=50):
    n = len(bus_data)
    G = Y.real
    B = Y.imag

    # Initialise voltage magnitudes and angles
    V = bus_data[:, 6].copy()
    delta = np.deg2rad(bus_data[:, 7]).copy()

    # Scheduled power injections (convert MW/MVAr to pu)
    P_sch = (bus_data[:, 4] - bus_data[:, 2]) / S_BASE
    Q_sch = (bus_data[:, 5] - bus_data[:, 3]) / S_BASE

    bus_type = bus_data[:, 1].astype(int)
    slack_idx = np.where(bus_type == 1)[0]
    pv_idx    = np.where(bus_type == 2)[0]
    pq_idx    = np.where(bus_type == 3)[0]

    # Unknown indices: PQ buses for both P&Q, PV buses for P only
    p_idx = np.concatenate([pv_idx, pq_idx])   # buses with unknown delta
    q_idx = pq_idx                               # buses with unknown |V|

    iterations = 0
    mismatch_history = []

    for iteration in range(max_iter):
        # ── Calculate injected P and Q ──
        P_calc = np.zeros(n)
        Q_calc = np.zeros(n)
        for i in range(n):
            for j in range(n):
                P_calc[i] += V[i]*V[j]*(G[i,j]*np.cos(delta[i]-delta[j]) + B[i,j]*np.sin(delta[i]-delta[j]))
                Q_calc[i] += V[i]*V[j]*(G[i,j]*np.sin(delta[i]-delta[j]) - B[i,j]*np.cos(delta[i]-delta[j]))

        # ── Mismatch vectors ──
        dP = P_sch[p_idx] - P_calc[p_idx]
        dQ = Q_sch[q_idx] - Q_calc[q_idx]
        mismatch = np.concatenate([dP, dQ])
        mismatch_norm = np.max(np.abs(mismatch))
        mismatch_history.append(mismatch_norm)

        if mismatch_norm < tol:
            iterations = iteration + 1
            print(f"  ✓ Converged in {iterations} iterations (mismatch = {mismatch_norm:.2e} pu)")
            break

        # ── Build Jacobian ──
        np_idx = len(p_idx)
        nq_idx = len(q_idx)
        J = np.zeros((np_idx + nq_idx, np_idx + nq_idx))

        # J1 = dP/ddelta
        for ii, i in enumerate(p_idx):
            for jj, j in enumerate(p_idx):
                if i == j:
                    J[ii, jj] = -Q_calc[i] - B[i,i]*V[i]**2
                else:
                    J[ii, jj] = V[i]*V[j]*(G[i,j]*np.sin(delta[i]-delta[j]) - B[i,j]*np.cos(delta[i]-delta[j]))

        # J2 = dP/d|V|
        for ii, i in enumerate(p_idx):
            for jj, j in enumerate(q_idx):
                if i == j:
                    J[ii, np_idx+jj] = P_calc[i]/V[i] + G[i,i]*V[i]
                else:
                    J[ii, np_idx+jj] = V[i]*(G[i,j]*np.cos(delta[i]-delta[j]) + B[i,j]*np.sin(delta[i]-delta[j]))

        # J3 = dQ/ddelta
        for ii, i in enumerate(q_idx):
            for jj, j in enumerate(p_idx):
                if i == j:
                    J[np_idx+ii, jj] = P_calc[i] - G[i,i]*V[i]**2
                else:
                    J[np_idx+ii, jj] = -V[i]*V[j]*(G[i,j]*np.cos(delta[i]-delta[j]) + B[i,j]*np.sin(delta[i]-delta[j]))

        # J4 = dQ/d|V|
        for ii, i in enumerate(q_idx):
            for jj, j in enumerate(q_idx):
                if i == j:
                    J[np_idx+ii, np_idx+jj] = Q_calc[i]/V[i] - B[i,i]*V[i]
                else:
                    J[np_idx+ii, np_idx+jj] = V[i]*(G[i,j]*np.sin(delta[i]-delta[j]) - B[i,j]*np.cos(delta[i]-delta[j]))

        # ── Solve and update ──
        dx = np.linalg.solve(J, mismatch)
        delta[p_idx] += dx[:np_idx]
        V[q_idx]     += dx[np_idx:] * V[q_idx]

    else:
        print(f"  ✗ Did not converge after {max_iter} iterations")

    return V, delta, P_calc, Q_calc, mismatch_history

# ─────────────────────────────────────────────
# 4.  Calculate Line Flows and Losses
# ─────────────────────────────────────────────

def calc_line_flows(V, delta, branch_data):
    results = []
    total_loss_MW = 0
    total_loss_MVAr = 0

    for br in branch_data:
        i = int(br[0]) - 1
        j = int(br[1]) - 1
        R, X, Bsh, tap = br[2], br[3], br[4], br[5]
        z = complex(R, X)
        y = 1.0 / z if abs(z) > 1e-10 else complex(0, 1e10)

        Vi = V[i] * np.exp(1j * delta[i])
        Vj = V[j] * np.exp(1j * delta[j])

        if tap != 1.0:
            Iij = (Vi / tap - Vj) * y
        else:
            Iij = (Vi - Vj) * y

        Sij = Vi * np.conj(Iij) * S_BASE
        Sji = Vj * np.conj(-Iij) * S_BASE

        loss = Sij + Sji
        total_loss_MW   += loss.real
        total_loss_MVAr += loss.imag

        results.append({
            'From': int(br[0]), 'To': int(br[1]),
            'P_from (MW)':   round(Sij.real, 2),
            'Q_from (MVAr)': round(Sij.imag, 2),
            'P_to (MW)':     round(Sji.real, 2),
            'Q_to (MVAr)':   round(Sji.imag, 2),
            'Loss (MW)':     round(loss.real, 3),
        })

    return pd.DataFrame(results), round(total_loss_MW, 3), round(total_loss_MVAr, 3)

# ─────────────────────────────────────────────
# 5.  Run Simulation
# ─────────────────────────────────────────────

print("=" * 55)
print("  IEEE 14-Bus Load Flow Analysis — Newton-Raphson")
print("=" * 55)
print(f"\nSystem Base: {S_BASE} MVA")
print(f"Buses: {len(bus_data)}   |   Branches: {len(branch_data)}")
print("\nRunning Newton-Raphson solver...")

Y = build_ybus(bus_data, branch_data)
V, delta, P_calc, Q_calc, mismatch_history = newton_raphson(bus_data, Y)
line_df, total_P_loss, total_Q_loss = calc_line_flows(V, delta, branch_data)

# ── Bus Results Table ──
print("\n" + "=" * 55)
print("  BUS RESULTS")
print("=" * 55)
bus_results = []
for i in range(len(bus_data)):
    btype = {1: 'Slack', 2: 'PV', 3: 'PQ'}[int(bus_data[i,1])]
    within = "✓" if 0.95 <= V[i] <= 1.05 else "✗ VIOLATION"
    bus_results.append({
        'Bus': int(bus_data[i,0]),
        'Type': btype,
        '|V| (pu)': round(V[i], 4),
        'Angle (deg)': round(np.rad2deg(delta[i]), 3),
        'P_inj (MW)': round(P_calc[i]*S_BASE, 2),
        'Q_inj (MVAr)': round(Q_calc[i]*S_BASE, 2),
        'Voltage OK': within
    })

bus_df = pd.DataFrame(bus_results)
print(bus_df.to_string(index=False))

print(f"\nTotal Active Power Loss:   {total_P_loss} MW")
print(f"Total Reactive Power Loss: {total_Q_loss} MVAr")

# ─────────────────────────────────────────────
# 6.  Plotting
# ─────────────────────────────────────────────

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('IEEE 14-Bus Load Flow Results — Newton-Raphson Method\nUday Uppal',
             fontsize=14, fontweight='bold', y=0.98)

buses = np.arange(1, 15)
colors = ['#2ecc71' if 0.95 <= v <= 1.05 else '#e74c3c' for v in V]

# ── Plot 1: Voltage Profile ──
ax1 = axes[0, 0]
bars = ax1.bar(buses, V, color=colors, edgecolor='black', linewidth=0.6, width=0.7)
ax1.axhline(1.05, color='red',   linestyle='--', linewidth=1.2, label='Upper limit (1.05 pu)')
ax1.axhline(0.95, color='orange',linestyle='--', linewidth=1.2, label='Lower limit (0.95 pu)')
ax1.axhline(1.00, color='gray',  linestyle=':',  linewidth=0.8, label='Nominal (1.00 pu)')
ax1.set_xlabel('Bus Number', fontsize=11)
ax1.set_ylabel('Voltage Magnitude (pu)', fontsize=11)
ax1.set_title('Bus Voltage Profile', fontsize=12, fontweight='bold')
ax1.set_xticks(buses)
ax1.set_ylim(0.90, 1.12)
ax1.legend(fontsize=8)
ax1.grid(axis='y', alpha=0.3)
for bar, v in zip(bars, V):
    ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.003,
             f'{v:.3f}', ha='center', va='bottom', fontsize=7, fontweight='bold')

green_patch = mpatches.Patch(color='#2ecc71', label='Within limits')
red_patch   = mpatches.Patch(color='#e74c3c', label='Violation')
ax1.legend(handles=[green_patch, red_patch,
           plt.Line2D([0],[0], color='red',    linestyle='--', label='Upper 1.05'),
           plt.Line2D([0],[0], color='orange', linestyle='--', label='Lower 0.95')],
           fontsize=8, loc='lower right')

# ── Plot 2: Voltage Angle Profile ──
ax2 = axes[0, 1]
angles = np.rad2deg(delta)
ax2.plot(buses, angles, 'b-o', markersize=6, linewidth=1.8, label='Voltage Angle')
ax2.fill_between(buses, angles, alpha=0.15, color='blue')
ax2.set_xlabel('Bus Number', fontsize=11)
ax2.set_ylabel('Voltage Angle (degrees)', fontsize=11)
ax2.set_title('Voltage Angle Profile', fontsize=12, fontweight='bold')
ax2.set_xticks(buses)
ax2.grid(alpha=0.3)
ax2.legend(fontsize=9)
for i, (b, a) in enumerate(zip(buses, angles)):
    ax2.annotate(f'{a:.1f}°', (b, a), textcoords='offset points',
                 xytext=(0, 8), ha='center', fontsize=7)

# ── Plot 3: Active Line Flows ──
ax3 = axes[1, 0]
line_labels = [f"{r['From']}-{r['To']}" for _, r in line_df.iterrows()]
p_flows = [abs(r['P_from (MW)']) for _, r in line_df.iterrows()]
bar_colors = ['#e74c3c' if p > 50 else '#3498db' for p in p_flows]
ax3.barh(range(len(line_labels)), p_flows, color=bar_colors, edgecolor='black', linewidth=0.4)
ax3.set_yticks(range(len(line_labels)))
ax3.set_yticklabels(line_labels, fontsize=8)
ax3.set_xlabel('Active Power Flow (MW)', fontsize=11)
ax3.set_title('Line Active Power Flows', fontsize=12, fontweight='bold')
ax3.axvline(50, color='red', linestyle='--', linewidth=1, label='50 MW threshold')
ax3.legend(fontsize=8)
ax3.grid(axis='x', alpha=0.3)

# ── Plot 4: Newton-Raphson Convergence ──
ax4 = axes[1, 1]
ax4.semilogy(range(1, len(mismatch_history)+1), mismatch_history,
             'g-o', markersize=7, linewidth=2, markerfacecolor='darkgreen')
ax4.axhline(1e-6, color='red', linestyle='--', linewidth=1.2, label='Tolerance (1e-6)')
ax4.set_xlabel('Iteration Number', fontsize=11)
ax4.set_ylabel('Max Mismatch (pu) — log scale', fontsize=11)
ax4.set_title('Newton-Raphson Convergence', fontsize=12, fontweight='bold')
ax4.set_xticks(range(1, len(mismatch_history)+1))
ax4.legend(fontsize=9)
ax4.grid(alpha=0.3)
for i, m in enumerate(mismatch_history):
    ax4.annotate(f'{m:.1e}', (i+1, m), textcoords='offset points',
                 xytext=(5, 5), fontsize=8)

plt.tight_layout()
plt.savefig('ieee14_loadflow_results.png', dpi=150, bbox_inches='tight')
print("\nPlot saved as ieee14_loadflow_results.png")
plt.show()
