"""민감도 결과(sensitivity_cp_eval.py 출력)로 기준 대비 변화율 그림을 만든다.

사용법:
    python make_sensitivity_figure.py                              # results/sensitivity_v4/val
    python make_sensitivity_figure.py <민감도 결과 폴더> <출력 PNG>
"""
import os
import re
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = sys.argv[1] if len(sys.argv) > 1 else os.path.join("results", "sensitivity_v4", "val")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(D, "fig7_sensitivity.png")
COLORS = {"PID": "#257de0", "LQR": "#f47230", "PPO": "#00b894"}
MUTED = "#666666"
plt.rcParams.update({
    "font.size": 9.5, "axes.titlesize": 10.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#9c9c9c", "xtick.color": MUTED, "ytick.color": "#191919",
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.facecolor": "white",
})


def pretty(c):
    m = re.match(r"(K[pid])_(theta|x) x([\d.]+)", c)
    if m:
        sub = r"\theta" if m.group(2) == "theta" else "x"
        return rf"$K_{{{m.group(1)[1]},{sub}}}$ ×{m.group(3)}"
    table = [
        (r"^F_ref_([\d.]+)$", r"$F_{{ref}}$ = \1 N"), (r"^theta_ref_([\d.]+)deg$", r"$\\theta_{{ref}}$ = \1°"),
        (r"^thetadot_ref_([\d.]+)$", r"$\\dot{{\\theta}}_{{ref}}$ = \1 rad/s"),
        (r"^xdot_ref_([\d.]+)$", r"$\\dot{{x}}_{{ref}}$ = \1 m/s"), (r"^x_ref_([\d.]+)$", r"$x_{{ref}}$ = \1 m"),
        (r"^reward_F_([\d.]+)$", r"reward $F$ = \1 N"), (r"^reward_theta_([\d.]+)deg$", r"reward $\\theta$ = \1°"),
        (r"^reward_xdot_([\d.]+)$", r"reward $\\dot{{x}}$ = \1 m/s"),
    ]
    for pat, rep in table:
        if re.match(pat, c):
            return re.sub(pat, rep, c).replace("{{", "{").replace("}}", "}")
    return c


ctrl = [("PID", "pid", "gain ±10%"), ("LQR", "lqr", "Bryson reference"), ("PPO", "ppo", "reward reference (one model each)")]
data = {}
for name, f, _ in ctrl:
    d = pd.read_csv(os.path.join(D, f + ".csv"), encoding="utf-8-sig")
    data[name] = d[d.condition != "baseline"].reset_index(drop=True)
cols = [("delta_ts_success_pct", "Settling time Ts"), ("delta_effort_pct", "Control effort ∫F²dt"),
        ("delta_rmse_deg_pct", "Angle RMSE")]
lim = {k: max(5, np.nanmax(np.abs(np.concatenate([data[n][k].values for n, _, _ in ctrl])))) * 1.25 for k, _ in cols}

heights = [len(data[n]) for n, _, _ in ctrl]
fig, axes = plt.subplots(3, 3, figsize=(12, 0.36 * sum(heights) + 2.2), sharex="col",
                         gridspec_kw={"height_ratios": heights, "hspace": 0.28, "wspace": 0.08})
for i, (name, _, what) in enumerate(ctrl):
    d = data[name]
    y = np.arange(len(d))[::-1]
    labels = []
    for _, r in d.iterrows():
        lab = pretty(r["condition"])
        if r["n_success"] < r["n"]:
            lab += f"  (rail {int(r['n'] - r['n_success'])}/{int(r['n'])})"
        labels.append(lab)
    for j, (k, title) in enumerate(cols):
        ax = axes[i, j]
        v = d[k].values.astype(float)
        ax.barh(y, v, height=0.62, color=COLORS[name])
        ax.axvline(0, color="#9c9c9c", lw=0.9)
        for yy, vv in zip(y, v):
            if np.isfinite(vv):
                txt = "0.0" if abs(vv) < 0.05 else f"{vv:+.1f}"
                ax.text(vv + (1 if vv >= 0 else -1) * lim[k] * 0.02, yy, txt, va="center",
                        ha="left" if vv >= 0 else "right", fontsize=8, color="#191919")
        ax.set_xlim(-lim[k], lim[k]); ax.set_ylim(-0.6, len(d) - 0.4)
        ax.set_yticks(y, labels if j == 0 else [""] * len(y)); ax.grid(axis="y", visible=False)
        ax.xaxis.set_major_formatter(lambda t, _: f"{t:+.0f}%" if t else "0")
        if i == 0:
            ax.set_title(title + "  [% vs baseline]", loc="left", pad=26)
        if j == 0:
            ax.text(-0.02, 1.02, f"{name} — {what}", transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=10, weight="bold", color="#191919")
fig.subplots_adjust(top=0.9)
fig.suptitle("Sensitivity: change from each controller's baseline (validation set, n = 600)", x=0.01, y=0.975, ha="left", fontsize=11.5)
fig.text(0.99, 0.005, r"Success = no rail exit and last 2 s upright ($|\theta| \leq 3°$, $|\dot{\theta}| \leq 0.2$ rad/s). "
         "PPO conditions are single trained models (seed and checkpoint differ).",
         ha="right", va="bottom", fontsize=7.5, color=MUTED)
fig.savefig(OUT, dpi=200, bbox_inches="tight")
print("saved", OUT)
