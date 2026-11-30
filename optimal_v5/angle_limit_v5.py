"""
Cart-Pole v5 — 최대 초기각 탐색 (PID / LQR / PPO)
================================================================
optimal_v5 에서 확정한 세 제어기의 파라미터를 그대로 고정하고, 기준 초기상태 [0, 0, θ0, 0] 의 초기각을
START_DEG 부터 STEP_DEG 간격으로 키우며 10 s 씩 실행해 각 제어기가 회복할 수 있는 최대 초기각을 찾습니다.

  제어기      PID  models/pid_gains_manual.json  (없으면 pid_tuning_v5.GAINS)
              LQR  Bryson 허용 크기 common_v5.BRYSON → common_v5.lqr_design()  (models/lqr_bryson.json 과 같은 K)
              PPO  models/ppo_v5_upright.zip  (--ppo-model 로 다른 정책 지정)
  시뮬레이터  common_v5.batch_run  (v5 평가와 같은 물리 모델 · RK4 · Δt = 0.02 s · 입력 포화 ±25 N)
  성공 판정   10 s 내내 레일 |x| ≤ 2.4 m  그리고  t = 10 s 에서 |θ| ≤ 3°, |θ̇| ≤ 0.2 rad/s
              (batch_run 의 survived & final_upright — v5 요약의 final_upright_count 와 같은 기준)
              실패 원인은 '레일 이탈' 또는 '종료 시 미직립'
  최대 초기각  START_DEG 부터 끊김 없이 성공한 마지막 각도. 방향별(+θ0, −θ0)로 구하고, 양방향(±)은 둘 중 작은 값.
              첫 실패 뒤에 다시 성공하는 각도가 있으면 '고립 성공'으로 따로 기록하고 한계로는 치지 않음.
              PID·LQR 은 홀대칭(선형 법칙 + 대칭 포화)이라 ± 결과가 같고, PPO 는 방향에 따라 다를 수 있음.

배치 시뮬레이터라 모든 각도를 한 번에 돌립니다 (첫 실패 뒤의 각도도 평가해 고립 성공을 확인).

실행 (이 폴더에서)
  python angle_limit_v5.py
  python angle_limit_v5.py --no-ppo
  python angle_limit_v5.py --ppo-model models/ppo_v5_upright_fmax50.zip --tag fmax50

출력 (results/upright_duration/angle_limit/, figures/upright_duration/angle_limit/)
  trials.csv                 초기각 × 제어기 1행 (성공 여부, 실패 원인, 레일 이탈 시각, 누적 직립시간, RMSE, E, 최대 |x| …)
  summary.csv                제어기 · 방향(+, −, ±)별 최대 초기각, 첫 실패 각도와 원인, 한계 각도에서의 지표
  summary.json               위 요약 + 탐색 설정 · 성공 기준 · 제어기 파라미터
  fig_limit_map.png          초기각 × 제어기 · 방향 성공 / 실패 지도
  fig_metrics_vs_angle.png   초기각에 따른 누적 직립시간 · 최대 |x| · E · 입력 포화 비율 (점선: 양방향 최대 초기각)
  fig_limit_response.png     제어기별 최대 초기각(실선) vs 첫 실패 각도(점선)의 θ / x / F 시간응답
"""

# ================================================================
# 0. 탐색 설정 — 여기만 바꾸면 됩니다
# ================================================================
START_DEG = 1                  # 시작 각도 [deg]
MAX_DEG = 90                   # 마지막 각도 [deg]  (이 각도까지 모두 성공하면 '한계 미발견'으로 표시)
STEP_DEG = 1                   # 간격 [deg]
CONTROLLERS = ["PID", "LQR", "PPO"]
PLOT_MARGIN_DEG = 5            # fig_metrics_vs_angle 가로축: 가장 늦은 첫 실패 각도 + 이 값까지
OUT_SUBDIR = "angle_limit"     # results/upright_duration/<OUT_SUBDIR>/, figures/upright_duration/<OUT_SUBDIR>/

# ================================================================
# 이하 구현부
# ================================================================
import os
import argparse
from datetime import datetime

import numpy as np
import common_v5 as V

C = V.C
SIGNS = (+1, -1)
SIGN_TXT = {+1: "+", -1: "−"}
RESULT_TXT = {"ok": "성공", "rail": "레일 이탈", "not_upright": "종료 시 미직립"}


# ---------------- 제어기 ----------------
def load_ppo(path):
    """PPO 정책 불러오기. 저장된 학습률·클리핑 스케줄(lambda)은 추론에 쓰이지 않으므로 상수로 바꿔 넣는다.
    → 학습한 PC 와 Python 버전이 달라도 (예: 3.11 에서 저장, 3.13 에서 실행) 모델을 열 수 있음."""
    from stable_baselines3 import PPO
    full = path if os.path.isabs(path) else V.P(path)
    if not os.path.exists(full):
        raise FileNotFoundError(f"{path} 가 없습니다. ppo_v5.py train → select 를 먼저 실행하거나 --no-ppo 를 쓰세요.")
    custom = dict(learning_rate=0.0, lr_schedule=lambda _: 0.0, clip_range=lambda _: 0.2)
    return PPO.load(full, device="cpu", custom_objects=custom)


def build_controllers(names, ppo_path):
    """optimal_v5 에 저장된 파라미터 그대로. (V.build_controllers 와 같지만 lqr_bryson.json 을 다시 쓰지 않음)"""
    ctrls, info = {}, {}
    if "PID" in names:
        import pid_tuning_v5
        src = V.PID_GAINS_PATH if os.path.exists(V.P(V.PID_GAINS_PATH)) else "pid_tuning_v5.GAINS"
        g = V.load_pid_gains(fallback=pid_tuning_v5.GAINS)
        ctrls["PID"] = V.BatchPID(g)
        info["PID"] = dict(source=src, gains=g, integral_limit=V.INTEGRAL_LIMIT)
    if "LQR" in names:
        lq = V.lqr_design()
        ctrls["LQR"] = V.BatchLinear(lq["K"])
        info["LQR"] = dict(source="common_v5.lqr_design (Bryson)", bryson=lq["z"], Q_diag=lq["Q"], R=lq["R"],
                           K=lq["K"], law="F = sat(±F_MAX)(-K s)")
    if "PPO" in names:
        ctrls["PPO"] = V.BatchPPO(load_ppo(ppo_path))
        info["PPO"] = dict(source=ppo_path, observation="[x, ẋ, sinθ, cosθ, θ̇]", action="F = F_MAX · a, deterministic")
    return ctrls, info


def print_controllers(ctrls, info):
    print("[제어기 — optimal_v5 파라미터]")
    if "PID" in ctrls:
        print(f"  PID  ({info['PID']['source']})  " + ", ".join(f"{k}={v:g}" for k, v in info["PID"]["gains"].items()))
    if "LQR" in ctrls:
        print("  LQR  F = sat(" + " + ".join(f"{c:.4g}·{s}" for c, s in zip(-ctrls["LQR"].K, ["x", "ẋ", "θ", "θ̇"])) + ")")
    if "PPO" in ctrls:
        print(f"  PPO  {info['PPO']['source']}")


# ---------------- 탐색 ----------------
def angle_grid():
    if not (0 < START_DEG <= MAX_DEG and STEP_DEG > 0):
        raise ValueError("0 < START_DEG ≤ MAX_DEG, STEP_DEG > 0 이어야 합니다.")
    n = int(np.floor((MAX_DEG - START_DEG) / STEP_DEG + 1e-9)) + 1
    return np.round(START_DEG + STEP_DEG * np.arange(n), 6)


def run_all(ctrls, mags):
    """모든 각도 (+θ0 전부, 그다음 −θ0 전부) 를 제어기별로 한 번에 실행"""
    thetas = np.concatenate([mags, -mags])
    S0 = np.array([[0.0, 0.0, C.deg2rad(a), 0.0] for a in thetas], dtype=np.float64)
    res = {}
    for n, c in ctrls.items():
        r = V.batch_run(c, S0, record=True)
        r["success"] = r["survived"] & r["final_upright"]
        dead = ~r["alive_hist"]                                       # (T+1, N)
        r["exit_idx"] = np.where(dead.any(axis=0), dead.argmax(axis=0), -1)
        r["rail_exit_time_s"] = np.where(r["exit_idx"] >= 0, r["exit_idx"] * C.DT, np.nan)
        r["result"] = np.where(r["success"], "ok", np.where(~r["survived"], "rail", "not_upright"))
        res[n] = r
    return thetas, res


def trial_rows(thetas, res):
    rows = []
    for n, r in res.items():
        for i, a in enumerate(thetas):
            rows.append(dict(
                controller=n, theta0_deg=float(a), abs_deg=float(abs(a)), sign=SIGN_TXT[1 if a > 0 else -1],
                success=bool(r["success"][i]), result=RESULT_TXT[r["result"][i]],
                rail_exit_time_s=float(r["rail_exit_time_s"][i]),
                upright_time_s=float(r["upright_time_s"][i]), upright_fraction=float(r["upright_fraction"][i]),
                stationary_upright_time_s=float(r["stationary_upright_time_s"][i]),
                settling_time_s=float(r["settling_time_s"][i]),
                angle_rmse_deg=float(r["angle_rmse_deg"][i]), control_effort=float(r["control_effort"][i]),
                max_abs_x=float(r["max_abs_x"][i]), final_x=float(r["final_x"][i]),
                peak_angle_deg=float(r["peak_angle_deg"][i]), saturation_pct=float(r["saturation_pct"][i]),
            ))
    return rows


# ---------------- 한계 찾기 ----------------
def _limit(mags, ok):
    """ok: mags(오름차순)에 대응하는 성공 여부 → (최대 성공 각도 인덱스 | None, 첫 실패 인덱스 | None, 고립 성공 각도)"""
    bad = np.flatnonzero(~ok)
    if not len(bad):
        return len(mags) - 1, None, []
    i = int(bad[0])
    return (i - 1 if i > 0 else None), i, [float(m) for m in mags[i:][ok[i:]]]


def _fail_text(r, j):
    if r["result"][j] == "rail":
        pk = r["peak_angle_deg"][j]                     # 이탈 전 최대 |θ| (±180° 로 감긴 값)
        how = f"이탈 전 최대 |θ| {pk:.0f}°" if pk < 90 else "진자가 먼저 넘어감 (|θ| > 90°)"
        return f"레일 이탈 (t={r['rail_exit_time_s'][j]:.2f} s, {how})"
    return f"종료 시 미직립 (|θ|={abs(np.degrees(r['S_hist'][-1, j, 2])):.1f}°)"


def find_limits(mags, thetas, res):
    """제어기 · 방향별 최대 초기각. 방향 '±' 는 두 방향 중 작은 한계 (양방향 모두 성공하는 최대 |θ0|)"""
    out = []
    for n, r in res.items():
        per = {}
        for sg in SIGNS:
            idx = np.array([int(np.flatnonzero(thetas == sg * m)[0]) for m in mags])
            ok = r["success"][idx]
            i_ok, i_bad, iso = _limit(mags, ok)
            row = dict(controller=n, direction=SIGN_TXT[sg],
                       max_success_deg=float(mags[i_ok]) if i_ok is not None else None,
                       first_fail_deg=float(mags[i_bad]) if i_bad is not None else None,
                       first_fail_reason=_fail_text(r, idx[i_bad]) if i_bad is not None else "",
                       isolated_success_deg=" ".join(f"{a:g}" for a in iso),
                       n_success=int(ok.sum()), n_tested=int(len(ok)))
            if i_ok is not None:                                    # 한계 각도에서의 지표 (여유가 얼마나 남았는지)
                j = idx[i_ok]
                row.update(at_limit_upright_time_s=float(r["upright_time_s"][j]),
                           at_limit_max_abs_x=float(r["max_abs_x"][j]),
                           at_limit_effort=float(r["control_effort"][j]),
                           at_limit_saturation_pct=float(r["saturation_pct"][j]),
                           at_limit_peak_angle_deg=float(r["peak_angle_deg"][j]))
            if i_bad is None:
                row["status"] = f"{MAX_DEG:g}°까지 모두 성공 (한계 미발견 → MAX_DEG 를 키우세요)"
            elif i_ok is None:
                row["status"] = f"시작 각도 {START_DEG:g}°부터 실패"
            else:
                row["status"] = "한계 발견"
            per[sg] = row
            out.append(row)
        # 양방향
        lims = [per[sg]["max_success_deg"] for sg in SIGNS]
        both = None if any(v is None for v in lims) else min(lims)
        fails = [per[sg] for sg in SIGNS if per[sg]["first_fail_deg"] is not None]
        first = min(fails, key=lambda s: s["first_fail_deg"]) if fails else None
        same = len(fails) == 2 and fails[0]["first_fail_deg"] == fails[1]["first_fail_deg"]
        out.append(dict(controller=n, direction="±", max_success_deg=both,
                        first_fail_deg=first["first_fail_deg"] if first else None,
                        first_fail_reason=(f"{'±' if same else first['direction']}θ0: {first['first_fail_reason']}"
                                           if first else ""),
                        isolated_success_deg="", n_success=sum(per[sg]["n_success"] for sg in SIGNS),
                        n_tested=sum(per[sg]["n_tested"] for sg in SIGNS),
                        status=(per[+1]["status"] if first is None
                                else f"시작 각도 {START_DEG:g}°부터 실패" if both is None else "한계 발견")))
    return out


def _deg(v, signed=""):
    return "—" if v is None else f"{signed}{v:g}°"


def print_limits(limits):
    print("\n━━ 최대 초기각 " + "━" * 70)
    print(f"  {'제어기':<5}{'방향':^5}{'최대 초기각':>10}{'첫 실패':>9}   실패 원인 / 한계 각도에서 직립 누적 · 최대|x| · E · 포화")
    for s in limits:
        sg = "" if s["direction"] == "±" else s["direction"]
        at = ""
        if "at_limit_upright_time_s" in s:
            at = (f"   [{s['at_limit_upright_time_s']:.2f} s · {s['at_limit_max_abs_x']:.2f} m · "
                  f"{s['at_limit_effort']:.0f} N²·s · {s['at_limit_saturation_pct']:.1f}%]")
        reason = s["first_fail_reason"] or s["status"]
        print(f"  {s['controller']:<7}{s['direction']:^5}{_deg(s['max_success_deg'], sg):>10}{_deg(s['first_fail_deg'], sg):>9}"
              f"   {reason}{at}")
        if s["isolated_success_deg"]:
            print(f"  {'':<12}※ 첫 실패 뒤 다시 성공한 각도 (한계로 치지 않음): {s['isolated_success_deg']}°")
    print("\n━━ 한 줄 요약 " + "━" * 71)
    for n in dict.fromkeys(s["controller"] for s in limits):
        p, m, b = [next(s for s in limits if s["controller"] == n and s["direction"] == d) for d in ("+", "−", "±")]
        if b["first_fail_deg"] is None:
            print(f"  {n}: ±{START_DEG:g}° ~ ±{MAX_DEG:g}° 모두 성공 (이 범위에서 한계를 찾지 못함)")
        elif b["max_success_deg"] is None:
            print(f"  {n}: 시작 각도 ±{START_DEG:g}° 에서 이미 실패")
        elif p["max_success_deg"] == m["max_success_deg"]:
            print(f"  {n}: 최대 초기각 ±{b['max_success_deg']:g}°  (첫 실패 ±{b['first_fail_deg']:g}°, {b['first_fail_reason']})")
        else:
            print(f"  {n}: 최대 초기각 +{_deg(p['max_success_deg'])} / −{_deg(m['max_success_deg'])}  → 양방향 ±{b['max_success_deg']:g}°"
                  f"  (첫 실패 {b['first_fail_reason']})")


# ---------------- 그래프 ----------------
def _out_fig(*parts):
    return os.path.join(OUT_SUBDIR, *parts)


def plot_map(mags, thetas, res, limits):
    plt = V.plt_setup()
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    names = list(res)
    keys = [(n, sg) for n in names for sg in SIGNS]
    code = {"ok": 2, "not_upright": 1, "rail": 0}
    M = np.zeros((len(keys), len(mags)))
    for i, (n, sg) in enumerate(keys):
        for j, m in enumerate(mags):
            M[i, j] = code[res[n]["result"][int(np.flatnonzero(thetas == sg * m)[0])]]
    colors = ["#f2a6a6", "#f6d38b", "#a9dba9"]
    fig, ax = plt.subplots(figsize=(min(18, max(9, 0.13 * len(mags) + 3)), 0.55 * len(keys) + 1.8))
    ax.imshow(M, cmap=ListedColormap(colors), vmin=0, vmax=2, aspect="auto", interpolation="nearest")
    for i, (n, sg) in enumerate(keys):
        s = next(s for s in limits if s["controller"] == n and s["direction"] == SIGN_TXT[sg])
        if s["max_success_deg"] is not None and s["first_fail_deg"] is not None:
            j = int(np.flatnonzero(mags == s["max_success_deg"])[0])
            ax.plot([j + 0.5, j + 0.5], [i - 0.5, i + 0.5], color="black", lw=2)
            ax.text(j + 0.2, i, f"{SIGN_TXT[sg]}{s['max_success_deg']:g}° ", ha="right", va="center", fontsize=8,
                    fontweight="bold", color="#1f5f1f")
    ticks = [j for j, m in enumerate(mags) if (m % 5 == 0) or j == 0 or j == len(mags) - 1]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{mags[j]:g}" for j in ticks], fontsize=8)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([f"{n}  {SIGN_TXT[sg]}θ0" for n, sg in keys])
    for i in range(2, len(keys), 2):
        ax.axhline(i - 0.5, color="white", lw=3)
    ax.grid(False)
    ax.set_xlabel(r"초기각 $|\theta_0|$ [°]   (기준 초기상태 [0, 0, θ0, 0])")
    ax.legend(handles=[Patch(color=colors[2], label="성공"), Patch(color=colors[0], label="레일 이탈"),
                       Patch(color=colors[1], label="종료 시 미직립")],
              loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False, fontsize=9)
    ax.set_title("최대 초기각 탐색 — 검은 선: 최대 초기각 (0° 쪽부터 연속 성공한 마지막 각도)", fontsize=10)
    fig.tight_layout()
    return V.savefig(fig, _out_fig("fig_limit_map.png"))


def plot_metrics(mags, thetas, res, limits):
    plt = V.plt_setup()
    panels = [("upright_time_s", "누적 직립시간 [s]"), ("max_abs_x", "최대 |x| [m]"),
              ("control_effort", "제어입력 사용량 E [N²·s]"), ("saturation_pct", "입력 포화 비율 [%]")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
    first_fails = [s["first_fail_deg"] for s in limits if s["first_fail_deg"] is not None]
    x_hi = min(MAX_DEG, max(first_fails) + PLOT_MARGIN_DEG) if first_fails else MAX_DEG
    for ax, (key, label) in zip(axes.ravel(), panels):
        for n, r in res.items():
            col = V.CONTROLLER_COLORS.get(n)
            for sg, ls in ((+1, "-"), (-1, "--")):
                idx = np.array([int(np.flatnonzero(thetas == sg * m)[0]) for m in mags])
                y, ok = r[key][idx], r["success"][idx]
                ax.plot(mags, y, ls, color=col, lw=1.4, label=f"{n} {SIGN_TXT[sg]}θ0")
                ax.plot(mags[~ok], y[~ok], "x", color=col, ms=5, mew=1.3)
            b = next(s for s in limits if s["controller"] == n and s["direction"] == "±")
            if b["max_success_deg"] is not None and b["first_fail_deg"] is not None:
                ax.axvline(b["max_success_deg"], color=col, ls=":", lw=1.3)
        if key == "max_abs_x":
            ax.axhline(C.X_MAX, color="black", ls="--", lw=0.9)
            ax.text(START_DEG, C.X_MAX, f" 레일 {C.X_MAX:g} m", va="bottom", fontsize=8)
        ax.set_xlim(START_DEG - 0.5, x_hi + 0.5)
        ax.set_xlabel(r"초기각 $|\theta_0|$ [°]")
        ax.set_ylabel(label)
    axes[0, 0].set_ylim(-0.2, C.SIM_TIME + 0.2)
    axes[0, 0].legend(frameon=False, fontsize=8, ncol=2, loc="lower left")
    fig.suptitle("초기각에 따른 지표 — 실선 +θ0, 파선 −θ0, ×: 실패, 점선: 양방향 최대 초기각", fontsize=10)
    fig.tight_layout()
    return V.savefig(fig, _out_fig("fig_metrics_vs_angle.png"))


def plot_response(thetas, res, limits):
    """제어기별: 한계가 더 작은 방향에서 최대 초기각(실선) vs 첫 실패 각도(파선)"""
    plt = V.plt_setup()
    names = list(res)
    fig, axes = plt.subplots(3, len(names), figsize=(4.6 * len(names), 8.2), sharex=True, squeeze=False)
    t = np.arange(V.N_STEPS + 1) * C.DT
    for j, n in enumerate(names):
        r, col = res[n], V.CONTROLLER_COLORS.get(n)
        dirs = [s for s in limits if s["controller"] == n and s["direction"] != "±"]
        fails = [s for s in dirs if s["first_fail_deg"] is not None]
        s = min(fails, key=lambda s: s["first_fail_deg"]) if fails else max(dirs, key=lambda s: s["max_success_deg"] or 0)
        sg = +1 if s["direction"] == "+" else -1
        cases = [(s["max_success_deg"], "-"), (s["first_fail_deg"], "--")]
        ax_th, ax_x, ax_u = axes[:, j]
        ax_th.axhspan(-V.CRIT["theta_deg"], V.CRIT["theta_deg"], color="gray", alpha=0.18, lw=0)
        for v in (-C.X_MAX, C.X_MAX):
            ax_x.axhline(v, color="black", ls="--", lw=0.8)
        for v in (-C.F_MAX, C.F_MAX):
            ax_u.axhline(v, color="red", ls=":", lw=0.8)
        for mag, ls in cases:
            if mag is None:
                continue
            i = int(np.flatnonzero(thetas == sg * mag)[0])
            k_end = r["exit_idx"][i] if r["exit_idx"][i] >= 0 else V.N_STEPS        # 이탈 이후는 그리지 않음
            Sh, Fh = r["S_hist"][: k_end + 1, i], r["F_hist"][:k_end, i]
            lab = f"θ0 = {sg * mag:+g}°: {RESULT_TXT[r['result'][i]]}"
            th = np.degrees(np.unwrap(Sh[:, 2]))          # ±180° 감김을 풀어 넘어간 각도를 그대로 표시
            ax_th.plot(t[: k_end + 1], th, ls, color=col, lw=1.5, label=lab)
            ax_x.plot(t[: k_end + 1], Sh[:, 0], ls, color=col, lw=1.5)
            ax_u.step(t[:k_end], Fh, ls, where="post", color=col, lw=1.0)
            if r["exit_idx"][i] >= 0:
                ax_th.plot(t[k_end], th[-1], "x", color="black", ms=9, mew=2)
                ax_x.plot(t[k_end], Sh[-1, 0], "x", color="black", ms=9, mew=2)
        ax_th.set_title(n + ("" if fails else f"  ({MAX_DEG:g}°까지 실패 없음)"), color=col, fontweight="bold")
        ax_th.legend(frameon=False, fontsize=8, loc="upper right")
        ax_u.set_xlabel("시간 [s]")
        ax_u.set_xlim(0, C.SIM_TIME)
        if j == 0:
            ax_th.set_ylabel(r"$\theta$ [°]")
            ax_x.set_ylabel("x [m]")
            ax_u.set_ylabel("F [N]")
    fig.suptitle("최대 초기각(실선) vs 첫 실패 각도(파선) — 회색 띠 |θ| ≤ 3°, 검은 파선 레일 ±2.4 m, ×: 레일 이탈",
                 fontsize=10)
    fig.tight_layout()
    return V.savefig(fig, _out_fig("fig_limit_response.png"))


# ---------------- main ----------------
def main(include_ppo=True, ppo_path=None, tag=""):
    global OUT_SUBDIR
    if tag:
        OUT_SUBDIR = f"{OUT_SUBDIR}_{tag}"
    names = [n for n in CONTROLLERS if include_ppo or n != "PPO"]
    ppo_path = ppo_path or V.PPO_PATH
    ctrls, info = build_controllers(names, ppo_path)
    print_controllers(ctrls, info)

    mags = angle_grid()
    crit = (f"{C.SIM_TIME:g} s 동안 레일 |x|≤{C.X_MAX:g} m, t={C.SIM_TIME:g} s 에서 |θ|≤{V.CRIT['theta_deg']:g}°, "
            f"|θ̇|≤{V.CRIT['theta_dot']:g} rad/s")
    print(f"\n[최대 초기각 탐색] 기준 초기상태 [0, 0, θ0, 0],  ±{START_DEG:g}° → ±{MAX_DEG:g}° ({STEP_DEG:g}° 간격, "
          f"{len(mags)}×2개),  F_MAX ±{C.F_MAX:g} N")
    print(f"  성공 기준: {crit}")

    thetas, res = run_all(ctrls, mags)
    limits = find_limits(mags, thetas, res)
    print_limits(limits)

    out = os.path.join(V.RESULT_DIR, OUT_SUBDIR)
    p1 = V.save_csv(os.path.join(out, "trials.csv"), trial_rows(thetas, res))
    fields = ["controller", "direction", "max_success_deg", "first_fail_deg", "first_fail_reason", "status",
              "isolated_success_deg", "n_success", "n_tested", "at_limit_upright_time_s", "at_limit_max_abs_x",
              "at_limit_effort", "at_limit_saturation_pct", "at_limit_peak_angle_deg"]
    p2 = V.save_csv(os.path.join(out, "summary.csv"), limits, fields=fields)
    V.save_json(os.path.join(out, "summary.json"), dict(
        evaluation_schema=V.EVALUATION_SCHEMA, saved=datetime.now().strftime("%Y-%m-%dT%H:%M"),
        initial_state="[0, 0, θ0, 0]", start_deg=START_DEG, max_deg=MAX_DEG, step_deg=STEP_DEG,
        success_criterion=crit, limit_definition="START_DEG 부터 연속 성공한 마지막 |θ0| (± 는 두 방향 중 작은 값)",
        sim=dict(sim_time_s=C.SIM_TIME, dt=C.DT, f_max=C.F_MAX, x_max=C.X_MAX),
        controllers=info, limits=limits))
    f1 = plot_map(mags, thetas, res, limits)
    f2 = plot_metrics(mags, thetas, res, limits)
    f3 = plot_response(thetas, res, limits)
    print(f"\n  결과: {p1}\n        {p2}\n  그림: {f1}\n        {f2}\n        {f3}")
    return limits


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="optimal_v5 PID · LQR · PPO 최대 초기각 탐색")
    ap.add_argument("--no-ppo", action="store_true", help="PID · LQR 만 실행")
    ap.add_argument("--ppo-model", help=f"PPO 모델 경로 (기본 {V.PPO_PATH})")
    ap.add_argument("--tag", default="", help="결과 폴더 이름 뒤에 붙일 꼬리표 (예: fmax50 → angle_limit_fmax50)")
    a = ap.parse_args()
    main(include_ppo=not a.no_ppo, ppo_path=a.ppo_model, tag=a.tag)
