"""evaluate.py 결과 CSV로 보고서용 PNG 그림을 만든다 (evaluate.py 와 같은 스타일·색).

사용법:
    python make_figures.py                      # results/ 의 CSV -> results/figures_report/
    python make_figures.py <csv 폴더> <출력 폴더>
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

D = sys.argv[1] if len(sys.argv) > 1 else "results"
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(D, "figures_report")
os.makedirs(OUT, exist_ok=True)

CTRL = ["PID", "LQR", "PPO"]
COLORS = {"PID": "#257de0", "LQR": "#f47230", "PPO": "#00b894"}
THETA_BAND, F_MAX, X_MAX = 3.0, 25.0, 2.4     # evaluate.py 그림 주석의 ±3° / ±25 N / ±2.4 m
RATE_LINE = 96.0                               # 50회 중 48회 (max_angle 두 파일에서 역산)
DPI = 200
MUTED = "#666666"


def style():
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#191919",
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
        "legend.frameon": False, "figure.facecolor": "white", "lines.linewidth": 1.6,
        "axes.axisbelow": True,
    })


def ref(ax, v, horizontal=True):
    kw = dict(color="#9c9c9c", lw=0.9, ls="--", zorder=1)
    (ax.axhline if horizontal else ax.axvline)(v, **kw)


def save(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("saved", p)


def ctrl_legend(ax, **kw):
    h = [Line2D([], [], color=COLORS[c], lw=2, label=c) for c in CTRL]
    return ax.legend(handles=h, **kw)


# ------------------------------------------------------------------ load
summ = pd.read_csv(f"{D}/summary.csv", encoding="utf-8-sig").set_index("controller")
by = pd.read_csv(f"{D}/summary_by_angle.csv", encoding="utf-8-sig")
ms = pd.read_csv(f"{D}/max_angle_summary.csv", encoding="utf-8-sig").set_index("controller")
md = pd.read_csv(f"{D}/max_angle_detail.csv", encoding="utf-8-sig")
pr = pd.read_csv(f"{D}/per_run.csv", encoding="utf-8-sig")
ts = {c: pd.read_csv(f"{D}/timeseries_{c}.csv") for c in CTRL}
angles = sorted(int(k.split("@")[1]) for k in ts["PID"].columns if k.startswith("theta_deg@"))
style()


# ------------------------------------------------------------------ 1. 요약 표
def fmt(v, f):
    if not np.isfinite(v):
        return "—"
    if f == "sci":
        return f"{v:.1e}" if v != 0 and abs(v) < 1e-3 else f"{v:.4f}"
    return format(v, f)


rows = [  # (label, df, field, field2, mode, fmt, better)
    ("Reliability", None),
    ("Runs", summ, "n", None, "", ".0f", None),
] + ([  # evaluate.py v4 판정 출력
    ("Success rate (v4) [%]", summ, "success_rate_pct", None, "", ".1f", "high"),
    ("Fail: rail exit", summ, "fail_rail", None, "", ".0f", "low"),
    ("Fail: not upright", summ, "fail_not_upright", None, "", ".0f", "low"),
    ("Fail: cart not stopped", summ, "fail_not_stopped", None, "", ".0f", "low"),
    ("Final |x|, mean / max [m]", summ, "x_end_abs_mean_m", "x_end_abs_max_m", "sl", ".3f", "low"),
] if "success_rate_pct" in summ.columns else [  # 이전 evaluate.py 출력
    ("Rail exits", summ, "rail_exits", None, "", ".0f", "low"),
    ("Settle rate [%]", summ, "settle_rate_pct", None, "", ".1f", "high"),
]) + [
    ("Response", None),
    ("Settling time Ts [s]" + (" (successes)" if "success_rate_pct" in summ.columns else ""),
     summ, "settling_mean_s", "settling_std_s", "pm", ".3f", "low"),
    ("Angle RMSE [°]", summ, "rmse_mean_deg", "rmse_std_deg", "pm", ".2f", "low"),
    ("Overshoot, mean / max [°]", summ, "overshoot_mean_deg", "overshoot_max_deg", "sl", ".2f", "low"),
    ("Peak increase, mean / max [°]", summ, "peak_inc_mean_deg", "peak_inc_max_deg", "sl", ".2f", "low"),
    ("Control input", None),
    ("Effort ∫F²dt [N²·s]", summ, "effort_mean_N2s", "effort_std_N2s", "pm", ".1f", "low"),
    ("Saturation ratio [%]", summ, "sat_ratio_mean_pct", None, "", ".2f", "low"),
    ("Residual oscillation", None),
    ("A_pp, mean / max [°]", summ, "A_pp_mean_deg", "A_pp_max_deg", "sl", "sci", "low"),
    ("e_ss, mean [°]", summ, "e_ss_mean_deg", None, "", "sci", "low"),
    ("Oscillation RMS, mean [°]", summ, "osc_rms_mean_deg", None, "", "sci", "low"),
    ("Max recoverable θ0", None),
    ("Baseline θmax (+ / −) [°]", ms, "baseline_theta_max_deg", ("baseline_pos_cont_deg", "baseline_neg_cont_deg"), "max", ".0f", "high"),
    ("Random θmax (+ / −) [°]", ms, "random_theta_max_deg", ("random_pos_cont_deg", "random_neg_cont_deg"), "max", ".0f", "high"),
]
cell_text, bold, groups = [], [], []
for r in rows:
    if r[1] is None:
        groups.append(len(cell_text)); cell_text.append([r[0], "", "", ""]); bold.append([False] * 4)
        continue
    label, df, f, f2, mode, fm, better = r
    vals = df.loc[CTRL, f].astype(float)
    best = None
    if better and vals.nunique() > 1:
        best = vals.min() if better == "low" else vals.max()
    line, b = [label], [False]
    for c in CTRL:
        v = float(df.loc[c, f]); s = fmt(v, fm)
        if mode == "pm":
            s += f" ± {fmt(float(df.loc[c, f2]), fm)}"
        elif mode == "sl":
            s += f" / {fmt(float(df.loc[c, f2]), fm)}"
        elif mode == "max":
            s += f"  (+{fmt(float(df.loc[c, f2[0]]), fm)} / −{fmt(float(df.loc[c, f2[1]]), fm)})"
        line.append(s); b.append(best is not None and v == best)
    cell_text.append(line); bold.append(b)

fig, ax = plt.subplots(figsize=(8.6, 0.27 * len(cell_text) + 0.5))
ax.axis("off")
tb = ax.table(cellText=cell_text, colLabels=["Metric"] + CTRL, cellLoc="right", colLoc="right",
              colWidths=[0.34, 0.22, 0.22, 0.22], loc="upper center")
tb.auto_set_font_size(False); tb.set_fontsize(9.5); tb.scale(1, 1.32)
for (i, j), cell in tb.get_celld().items():
    cell.set_edgecolor("#e6e6e6"); cell.visible_edges = "B"
    if j == 0:
        cell._loc = "left"; cell.set_text_props(ha="left")
    if i == 0:
        cell.set_text_props(weight="bold", color=COLORS.get(cell.get_text().get_text(), "#191919"))
        cell.visible_edges = "B"; cell.set_edgecolor("#9c9c9c")
        continue
    k = i - 1
    if k in groups:
        cell.set_text_props(color=MUTED, weight="bold", fontsize=8.5); cell.visible_edges = ""
    elif bold[k][j]:
        cell.set_text_props(weight="bold")
ax.set_title("Controller performance summary (test set; ± std, / max; bold = best)", loc="left")
save(fig, "fig1_summary_table.png")


# ------------------------------------------------------------------ 2. 초기각별 지표
panels = [
    ("settling_mean_s", "Settling time Ts [s]"),
    ("rmse_mean_deg", "Angle RMSE [°]"),
    ("effort_mean_N2s", "Control effort ∫F²dt [N²·s]"),
    ("overshoot_mean_deg", "Overshoot [°]"),
    ("peak_inc_mean_deg", "Peak increase over |θ0| [°]"),
    ("sat_ratio_mean_pct", "Input saturation ratio [%]"),
]
fig, axes = plt.subplots(2, 3, figsize=(11, 6.2))
for ax, (f, title) in zip(axes.flat, panels):
    for c in CTRL:
        d = by[by.controller == c].sort_values("theta0_deg")
        for side in (d[d.theta0_deg < 0], d[d.theta0_deg > 0]):
            ax.plot(side.theta0_deg, side[f], color=COLORS[c], marker="o", ms=4)
    ax.set_title(title, loc="left")
    ax.set_xticks(np.arange(-30, 31, 10)); ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}°")
    ax.set_ylim(bottom=0)
for ax in axes[1]:
    ax.set_xlabel("initial angle θ0")
ctrl_legend(axes[0, 0], loc="upper center")
fig.suptitle(r"Mean metrics by initial angle θ0 (random $x$, $\dot{x}$, $\dot{\theta}$ per angle)", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
save(fig, "fig2_metrics_by_angle.png")


# ------------------------------------------------------------------ 3. 정착 시간 vs 제어 에너지
fig, ax = plt.subplots(figsize=(8, 5))
for c in CTRL:
    d = pr[pr.controller == c]
    ax.scatter(d.settling_time_s, d.effort_N2s, s=10, color=COLORS[c], alpha=0.35, lw=0)
for c in CTRL:
    d = pr[pr.controller == c]
    ax.scatter(d.settling_time_s.mean(), d.effort_N2s.mean(), s=110, facecolor="white",
               edgecolor=COLORS[c], lw=2.5, zorder=5)
    ax.annotate(c, (d.settling_time_s.mean(), d.effort_N2s.mean()), xytext=(9, 6),
                textcoords="offset points", fontsize=9.5, weight="bold", color="#191919")
ax.set_xlim(left=0); ax.set_ylim(bottom=0)
ax.set_xlabel("settling time Ts [s]"); ax.set_ylabel("control effort ∫F²dt [N²·s]")
ax.set_title("Settling time vs. control effort — each dot is one run; ring = controller mean", loc="left")
h = [Line2D([], [], marker="o", ls="", color=COLORS[c], label=c) for c in CTRL]
h.append(Line2D([], [], marker="o", ls="", mfc="white", mec="#666666", mew=2, ms=9, label="mean"))
ax.legend(handles=h, loc="upper left")
save(fig, "fig3_settling_vs_effort.png")


# ------------------------------------------------------------------ 4. 최대 복원 가능 초기각
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1, 1.5]})
y = np.arange(len(CTRL))[::-1]
bh = 0.36
for i, c in enumerate(CTRL):
    b, r = ms.loc[c, "baseline_theta_max_deg"], ms.loc[c, "random_theta_max_deg"]
    a1.barh(y[i] + bh / 2 + 0.02, b, height=bh, color=COLORS[c])
    a1.barh(y[i] - bh / 2 - 0.02, r, height=bh, color=COLORS[c], alpha=0.45)
    a1.text(b + 0.6, y[i] + bh / 2 + 0.02, f"{b:g}°", va="center", fontsize=9)
    a1.text(r + 0.6, y[i] - bh / 2 - 0.02, f"{r:g}°", va="center", fontsize=9)
a1.set_yticks(y, CTRL); a1.grid(axis="y", visible=False)
a1.set_xlim(0, ms[["baseline_theta_max_deg", "random_theta_max_deg"]].values.max() * 1.15)
a1.xaxis.set_major_formatter(lambda v, _: f"{v:g}°")
a1.set_title("Max recoverable initial angle θmax", loc="left")
a1.legend(handles=[Patch(color="#666666", label="baseline s0 = [0, 0, θ0, 0]"),
                   Patch(color="#666666", alpha=0.45, label=r"random $x$, $\dot{x}$, $\dot{\theta}$")],
          loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=8.5)

rnd = md[md.test == "random"].copy()
rnd["a"] = rnd.theta0_deg.abs()
lo = rnd.loc[rnd.success_rate_pct < 100, "a"].min() - 5
hi = rnd.loc[rnd.success_rate_pct > 0, "a"].max() + 3
for c in CTRL:
    for tag, ls in (("pos", "-"), ("neg", "--")):
        d = rnd[(rnd.controller == c) & (rnd.direction == tag) & rnd.a.between(lo, hi)].sort_values("a")
        a2.plot(d.a, d.success_rate_pct, color=COLORS[c], ls=ls)
ref(a2, RATE_LINE)
a2.text(hi, RATE_LINE + 1.5, f"pass line {RATE_LINE:g}% (48/50)", ha="right", va="bottom", fontsize=8, color=MUTED)
a2.set_xlim(lo, hi); a2.set_ylim(-2, 104)
a2.xaxis.set_major_formatter(lambda v, _: f"{v:g}°")
a2.set_xlabel("|θ0|"); a2.set_ylabel("recovery success rate [%]")
a2.set_title(r"Recovery success rate vs. |θ0| (random $x$, $\dot{x}$, $\dot{\theta}$; n = 50 per angle)", loc="left")
h = [Line2D([], [], color=COLORS[c], lw=2, label=c) for c in CTRL]
h += [Line2D([], [], color="#666666", ls="-", label="+θ0"), Line2D([], [], color="#666666", ls="--", label="−θ0")]
a2.legend(handles=h, loc="lower left", ncol=1, fontsize=8.5)
fig.tight_layout()
save(fig, "fig4_max_initial_angle.png")


# ------------------------------------------------------------------ 5. 시간 응답 비교 (각 θ0)
def response(a, t_end=3.0):
    fig, axes = plt.subplots(3, 1, figsize=(8, 7.6), sharex=True)
    for c in CTRL:
        d = ts[c][ts[c].t_s <= t_end + 1e-9]
        axes[0].plot(d.t_s, d[f"theta_deg@{a}"], color=COLORS[c], label=c)
        axes[1].plot(d.t_s, d[f"x_m@{a}"], color=COLORS[c])
        axes[2].step(d.t_s, d[f"F_N@{a}"], where="post", color=COLORS[c])
    for s in (1, -1):
        ref(axes[0], s * THETA_BAND); ref(axes[2], s * F_MAX)
    axes[0].set_ylabel("θ [deg]"); axes[1].set_ylabel("x [m]"); axes[2].set_ylabel("F [N]")
    axes[2].set_xlabel("time [s]"); axes[2].set_xlim(0, t_end)
    axes[0].set_title(f"Controller comparison — s0 = [0, 0, {a}°, 0]", loc="left")
    axes[0].legend(loc="upper right")
    fig.text(0.99, 0.005, "dashed: ±3° upright band / ±25 N input limit", ha="right", va="bottom",
             fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.015, 1, 1))
    save(fig, f"fig5_response_{a}deg.png")


for a in angles:
    response(a)


# ------------------------------------------------------------------ 6. 카트 위치 전체 구간
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
shades = plt.cm.Greys(np.linspace(0.35, 0.95, len(angles)))
for ax, c in zip(axes, CTRL):
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("c", ["#ffffff", COLORS[c], "#000000"])
    cols = [cmap(v) for v in np.linspace(0.35, 0.8, len(angles))]
    for a, col in zip(angles, cols):
        ax.plot(ts[c].t_s, ts[c][f"x_m@{a}"], color=col, label=f"θ0 = {a}°")
    for s in (1, -1):
        ref(ax, s * X_MAX)
    ax.set_title(c, loc="left", color="#191919", weight="bold")
    ax.set_xlabel("time [s]"); ax.set_xlim(0, ts[c].t_s.max())
    ax.set_ylim(-X_MAX * 1.08, X_MAX * 1.08)
    ax.legend(fontsize=7.5, loc="lower right", ncol=2)
axes[0].set_ylabel("cart position x [m]")
fig.suptitle("Cart position over the full run — s0 = [0, 0, θ0, 0]  (dashed: ±2.4 m rail)", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
save(fig, "fig6_cart_position.png")
