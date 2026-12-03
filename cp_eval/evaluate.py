"""PID · LQR · PPO 제어기 성능 평가 (보고서 3장 기준) 및 θ, x, F 운동 그래프.

사용법:
    python evaluate.py                    # eval_config.json 사용
    python evaluate.py my_config.json

제어기는 eval_config.json 의 controllers 항목에 적힌 파일에서 불러온다.
지표를 끄려면 config 의 metrics 항목에서 false 로 바꾼다.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import metrics as M
from controllers import load_controller
from sim import CartPole, rollout

DEG = 180.0 / np.pi
COLORS = {"PID": "#257de0", "LQR": "#f47230", "PPO": "#00b894"}       # 제어기 고정 색
FALLBACK = ["#6a4ce2", "#ee7fac", "#008a17"]
SEQ_BLUE = ["#6aabf1", "#338ced", "#257de0", "#1b64be", "#1757ac", "#0e3d7e"]


# ------------------------------------------------------------------ 초기 상태 집합
def load_eval_set(c, base_dir):
    """file 이 있으면 CSV(x, x_dot, theta_deg 또는 theta[rad], theta_dot) 또는 .npy(N,4, rad)에서 읽고,
    없으면 기본 초기각 × 나머지 상태 균일분포로 생성한다."""
    if c.get("file"):
        path = os.path.join(base_dir, c["file"])
        if path.endswith(".npy"):
            S = np.load(path).astype(float)
        else:
            df = pd.read_csv(path)
            th = np.deg2rad(df["theta_deg"]) if "theta_deg" in df else df["theta"]
            S = np.stack([df["x"], df["x_dot"], th, df["theta_dot"]], axis=1).astype(float)
        return S
    rng = np.random.default_rng(c["seed"])
    angles = list(c["angles_deg"])
    if c.get("both_signs", True):
        angles = [s * a for a in angles for s in (1, -1)]
    r = c["other_range"]
    rows = []
    for a in angles:
        o = rng.uniform(-r, r, size=(c["n_per_angle"], 3))
        rows.append(np.column_stack([o[:, 0], o[:, 1], np.full(len(o), np.deg2rad(a)), o[:, 2]]))
    return np.vstack(rows)


# ------------------------------------------------------------------ 평가
def evaluate_runs(name, r, cfg):
    on, c = cfg["metrics"], cfg["criteria"]
    X0 = r["X"][:, 0]
    fail = r["fail_step"]
    df = pd.DataFrame({
        "controller": name,
        "x0": X0[:, 0], "x_dot0": X0[:, 1], "theta0_deg": np.round(X0[:, 2] * DEG, 6), "theta_dot0": X0[:, 3],
        "rail_exit": fail >= 0,
        "rail_exit_time_s": np.where(fail >= 0, fail * cfg["sim"]["dt"], np.nan),
    })
    if on.get("settling_time"):
        df["settling_time_s"] = M.settling_time(r, c)
    if on.get("angle_rmse"):
        df["angle_rmse_deg"] = M.angle_rmse(r)
    if on.get("transient"):
        df["peak_angle_deg"], df["peak_increase_deg"], df["overshoot_deg"] = M.transient(r)
    if on.get("control_effort"):
        df["effort_N2s"], df["sat_ratio_pct"] = M.control_effort(r, cfg["sim"]["f_max"], c["sat_ratio"])
    if on.get("residual_oscillation"):
        ro = M.residual_oscillation(r, c)
        for k, v in ro.items():
            df[k] = v
    return df


def summarize(df, cfg):
    on, c = cfg["metrics"], cfg["criteria"]
    out = {"n": len(df), "rail_exits": int(df["rail_exit"].sum())}
    if on.get("settling_time"):
        ts = df["settling_time_s"]
        out.update({"settle_rate_pct": 100 * ts.notna().mean(), "settling_mean_s": ts.mean(),
                    "settling_std_s": ts.std()})
    if on.get("angle_rmse"):
        out.update({"rmse_mean_deg": df["angle_rmse_deg"].mean(), "rmse_std_deg": df["angle_rmse_deg"].std()})
    if on.get("transient"):
        out.update({"peak_mean_deg": df["peak_angle_deg"].mean(), "peak_max_deg": df["peak_angle_deg"].max(),
                    "peak_inc_mean_deg": df["peak_increase_deg"].mean(),
                    "peak_inc_max_deg": df["peak_increase_deg"].max(),
                    "overshoot_mean_deg": df["overshoot_deg"].mean(), "overshoot_max_deg": df["overshoot_deg"].max()})
    if on.get("control_effort"):
        out.update({"effort_mean_N2s": df["effort_N2s"].mean(), "effort_std_N2s": df["effort_N2s"].std(),
                    "sat_ratio_mean_pct": df["sat_ratio_pct"].mean()})
    if on.get("residual_oscillation"):
        ev = df["A_pp_deg"].notna()
        out.update({"resid_n_eval": int(ev.sum()), "A_pp_mean_deg": df["A_pp_deg"].mean(),
                    "A_pp_max_deg": df["A_pp_deg"].max(), "e_ss_mean_deg": df["e_ss_deg"].mean(),
                    "osc_rms_mean_deg": df["osc_rms_deg"].mean(), "f_osc_mean_hz": df["f_osc_hz"].mean()})
        for thr in c["osc_amp_sensitivity_deg"]:
            out[f"A_pp<={thr}deg_pct"] = 100 * (df.loc[ev, "A_pp_deg"] <= thr).mean() if ev.any() else np.nan
        for cls in ("허용 범위", "감쇠 진동", "지속 진동", "증가 진동", "분류 유보"):
            out[f"class_{cls}"] = int((df["osc_class"] == cls).sum())
    return out


def max_initial_angle(name, ctrl, plant, cfg):
    """3.7 최대 복원 가능 초기각: (1) 기준 초기 상태 1° 간격 탐색, (2) 무작위 초기 상태 성공률"""
    c, mc, sim = cfg["criteria"], cfg["max_angle"], cfg["sim"]
    angles = np.arange(mc["step_deg"], mc["max_deg"] + 1e-9, mc["step_deg"])
    rows, summ = [], {"controller": name}
    # (1) s0 = [0, 0, θ0, 0]
    for sgn, tag in ((1, "pos"), (-1, "neg")):
        S0 = np.zeros((len(angles), 4)); S0[:, 2] = np.deg2rad(sgn * angles)
        ok = M.recovered(rollout(plant, ctrl, S0, sim["t_end"], sim["f_max"], sim["x_max"]), c)
        for a, s in zip(angles, ok):
            rows.append({"controller": name, "test": "baseline", "direction": tag, "theta0_deg": sgn * a,
                         "success": bool(s)})
        cont = M.continuous_max(angles, ok)
        summ[f"baseline_{tag}_cont_deg"] = cont
        summ[f"baseline_{tag}_best_single_deg"] = angles[ok].max() if ok.any() else 0.0
        summ[f"baseline_{tag}_reached_limit"] = bool(cont >= angles[-1])
    summ["baseline_theta_max_deg"] = min(summ["baseline_pos_cont_deg"], summ["baseline_neg_cont_deg"])
    # (2) 무작위 초기 상태: 같은 n 개의 (x, x_dot, theta_dot) 을 모든 각도·제어기에 사용
    rng = np.random.default_rng(mc["seed"])
    r_ = cfg["eval_set"]["other_range"]
    O = rng.uniform(-r_, r_, size=(mc["n_random"], 3))
    n = mc["n_random"]
    need = int(np.ceil(mc["success_rate"] * n - 1e-9))
    for sgn, tag in ((1, "pos"), (-1, "neg")):
        S0 = np.vstack([np.column_stack([O[:, 0], O[:, 1], np.full(n, np.deg2rad(sgn * a)), O[:, 2]])
                        for a in angles])
        ok = M.recovered(rollout(plant, ctrl, S0, sim["t_end"], sim["f_max"], sim["x_max"]), c).reshape(len(angles), n)
        k = ok.sum(axis=1)
        for a, kk in zip(angles, k):
            lo, hi = M.wilson_ci(kk, n)
            rows.append({"controller": name, "test": "random", "direction": tag, "theta0_deg": sgn * a,
                         "n_success": int(kk), "n": n, "success_rate_pct": 100 * kk / n,
                         "ci95_low_pct": 100 * lo, "ci95_high_pct": 100 * hi})
        summ[f"random_{tag}_cont_deg"] = M.continuous_max(angles, k >= need)
    summ["random_theta_max_deg"] = min(summ["random_pos_cont_deg"], summ["random_neg_cont_deg"])
    return pd.DataFrame(rows), summ


# ------------------------------------------------------------------ 그래프
def _style():
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#191919",
        "xtick.color": "#666666", "ytick.color": "#666666",
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
        "legend.frameon": False, "figure.facecolor": "white", "lines.linewidth": 1.6,
    })


def _ref_lines(axes, cfg):
    c, sim = cfg["criteria"], cfg["sim"]
    kw = dict(color="#9c9c9c", lw=0.9, ls="--", zorder=1)
    for s in (1, -1):
        axes[0].axhline(s * c["upright_theta_deg"], **kw)
        axes[1].axhline(s * sim["x_max"], **kw)
        axes[2].axhline(s * sim["f_max"], **kw)


def plot_controller_motion(name, res, angles, cfg, path):
    """한 제어기의 θ, x, F 응답 (초기각별)"""
    fig, axes = plt.subplots(3, 1, figsize=(8, 7.6), sharex=True)
    cols = SEQ_BLUE[-len(angles):] if len(angles) <= len(SEQ_BLUE) else plt.cm.Blues(np.linspace(0.35, 1, len(angles)))
    t = res["t"]
    for i, a in enumerate(angles):
        X, F = res["X"][i], res["F"][i]
        lab = f"θ0 = {a:g}°" + (" (rail exit)" if res["fail_step"][i] >= 0 else "")
        axes[0].plot(t, X[:, 2] * DEG, color=cols[i], label=lab)
        axes[1].plot(t, X[:, 0], color=cols[i])
        axes[2].step(t[:-1], F, where="post", color=cols[i])
    _ref_lines(axes, cfg)
    axes[0].set_ylabel("θ [deg]"); axes[1].set_ylabel("x [m]"); axes[2].set_ylabel("F [N]")
    axes[2].set_xlabel("time [s]")
    axes[0].set_title(f"{name} — response from s0 = [0, 0, θ0, 0]", loc="left")
    axes[0].legend(ncol=3, fontsize=8.5, loc="upper right")
    axes[2].set_xlim(t[0], t[-1])
    fig.text(0.99, 0.005, "dashed: ±3° upright band / ±2.4 m rail / ±25 N limit",
             ha="right", va="bottom", fontsize=7.5, color="#666666")
    fig.tight_layout(rect=(0, 0.015, 1, 1))
    fig.savefig(path, dpi=cfg["plots"]["dpi"]); plt.close(fig)


def plot_compare(results, a, cfg, path):
    """같은 초기각에서 세 제어기의 θ, x, F 비교"""
    fig, axes = plt.subplots(3, 1, figsize=(8, 7.6), sharex=True)
    for j, (name, res) in enumerate(results.items()):
        col = COLORS.get(name, FALLBACK[j % len(FALLBACK)])
        t = res["t"]
        Ts = M.settling_time(res, cfg["criteria"])[0]
        lab = name + (f"  (Ts = {Ts:.2f} s)" if np.isfinite(Ts) else "  (not settled)")
        axes[0].plot(t, res["X"][0, :, 2] * DEG, color=col, label=lab)
        axes[1].plot(t, res["X"][0, :, 0], color=col)
        axes[2].step(t[:-1], res["F"][0], where="post", color=col)
        if np.isfinite(Ts):
            axes[0].axvline(Ts, color=col, lw=0.9, ls=":")
    _ref_lines(axes, cfg)
    axes[0].set_ylabel("θ [deg]"); axes[1].set_ylabel("x [m]"); axes[2].set_ylabel("F [N]")
    axes[2].set_xlabel("time [s]")
    axes[0].set_title(f"Controller comparison — s0 = [0, 0, {a:g}°, 0]", loc="left")
    axes[0].legend(loc="upper right")
    axes[2].set_xlim(t[0], t[-1])
    fig.text(0.99, 0.005, "dotted: settling time  |  dashed: ±3° band / ±2.4 m rail / ±25 N limit",
             ha="right", va="bottom", fontsize=7.5, color="#666666")
    fig.tight_layout(rect=(0, 0.015, 1, 1))
    fig.savefig(path, dpi=cfg["plots"]["dpi"]); plt.close(fig)


def plot_success_rate(df_rand, cfg, path):
    fig, ax = plt.subplots(figsize=(8, 4))
    for j, (name, d) in enumerate(df_rand.groupby("controller", sort=False)):
        col = COLORS.get(name, FALLBACK[j % len(FALLBACK)])
        for tag, ls in (("pos", "-"), ("neg", "--")):
            dd = d[d["direction"] == tag]
            ax.plot(dd["theta0_deg"].abs(), dd["success_rate_pct"], color=col, ls=ls,
                    label=f"{name} ({'+' if tag == 'pos' else '−'}θ0)")
    ax.axhline(100 * cfg["max_angle"]["success_rate"], color="#9c9c9c", lw=0.9, ls="--")
    ax.set_xlabel("|θ0| [deg]"); ax.set_ylabel("recovery success rate [%]")
    ax.set_ylim(-2, 102)
    ax.set_title(r"Recovery success rate vs. initial angle (random $x$, $\dot{x}$, $\dot{\theta}$)", loc="left")
    ax.legend(ncol=3, fontsize=8.5)
    fig.tight_layout(); fig.savefig(path, dpi=cfg["plots"]["dpi"]); plt.close(fig)


# ------------------------------------------------------------------ main
def main(cfg_path):
    base = os.path.dirname(os.path.abspath(cfg_path))
    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)
    sim = cfg["sim"]
    plant = CartPole(**cfg["plant"], dt=sim["dt"])
    out = os.path.join(base, cfg.get("output_dir", "results"))
    fig_dir = os.path.join(out, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    _style()

    print("제어기 불러오기")
    ctrls = {}
    for name, spec in cfg["controllers"].items():
        if spec.get("enabled", True) is False:
            continue
        if spec.get("file") and not os.path.exists(os.path.join(base, spec["file"])):
            print(f"  {name:4s} [건너뜀] 파일 없음: {spec['file']}")
            continue
        ctrls[name] = load_controller(name, spec, cfg, plant, base)
        print(f"  {name:4s} ← {ctrls[name].describe()}")

    S = load_eval_set(cfg["eval_set"], base)
    print(f"평가 집합: 초기 상태 {len(S)}개, {sim['t_end']:g} s, dt = {sim['dt']} s")
    per_run, summ, by_angle = [], [], []
    for name, ctrl in ctrls.items():
        t0 = time.time()
        r = rollout(plant, ctrl, S, sim["t_end"], sim["f_max"], sim["x_max"])
        df = evaluate_runs(name, r, cfg)
        per_run.append(df)
        summ.append({"controller": name, **summarize(df, cfg)})
        for a, d in df.groupby(df["theta0_deg"].round(1)):
            by_angle.append({"controller": name, "theta0_deg": a, **summarize(d, cfg)})
        print(f"  {name}: {time.time() - t0:.1f} s")
    pd.concat(per_run).to_csv(os.path.join(out, "per_run.csv"), index=False, encoding="utf-8-sig")
    summary = pd.DataFrame(summ)
    summary.to_csv(os.path.join(out, "summary.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(by_angle).to_csv(os.path.join(out, "summary_by_angle.csv"), index=False, encoding="utf-8-sig")

    if cfg["metrics"].get("max_initial_angle"):
        print("최대 복원 가능 초기각 실험")
        rows, ms = [], []
        for name, ctrl in ctrls.items():
            t0 = time.time()
            d, s = max_initial_angle(name, ctrl, plant, cfg)
            rows.append(d); ms.append(s)
            print(f"  {name}: {time.time() - t0:.1f} s")
        dfm = pd.concat(rows)
        dfm.to_csv(os.path.join(out, "max_angle_detail.csv"), index=False, encoding="utf-8-sig")
        pd.DataFrame(ms).to_csv(os.path.join(out, "max_angle_summary.csv"), index=False, encoding="utf-8-sig")
        plot_success_rate(dfm[dfm["test"] == "random"], cfg, os.path.join(fig_dir, "max_angle_success_rate.png"))
        summary = summary.merge(pd.DataFrame(ms), on="controller")

    print("운동 그래프")
    angles = cfg["plots"]["angles_deg"]
    S_plot = np.zeros((len(angles), 4)); S_plot[:, 2] = np.deg2rad(angles)
    plot_res = {}
    for name, ctrl in ctrls.items():
        plot_res[name] = rollout(plant, ctrl, S_plot, sim["t_end"], sim["f_max"], sim["x_max"])
        plot_controller_motion(name, plot_res[name], angles, cfg, os.path.join(fig_dir, f"motion_{name}.png"))
        ts = pd.DataFrame({"t_s": plot_res[name]["t"]})
        for i, a in enumerate(angles):
            ts[f"theta_deg@{a:g}"] = plot_res[name]["X"][i, :, 2] * DEG
            ts[f"x_m@{a:g}"] = plot_res[name]["X"][i, :, 0]
            ts[f"F_N@{a:g}"] = np.append(plot_res[name]["F"][i], np.nan)
        ts.to_csv(os.path.join(out, f"timeseries_{name}.csv"), index=False)
    for a in cfg["plots"]["compare_angles_deg"]:
        S1 = np.array([[0.0, 0.0, np.deg2rad(a), 0.0]])
        res = {n: rollout(plant, c_, S1, sim["t_end"], sim["f_max"], sim["x_max"]) for n, c_ in ctrls.items()}
        plot_compare(res, a, cfg, os.path.join(fig_dir, f"compare_{a:g}deg.png"))

    pd.set_option("display.width", 200, "display.max_columns", 50)
    print("\n요약 (평가 집합)")
    print(summary.set_index("controller").T.to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"\n결과: {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                            "eval_config.json"))
