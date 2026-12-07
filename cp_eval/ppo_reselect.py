"""
PPO 체크포인트 재선택 — 검증 집합 + PID 와 같은 선택 함수, 그리고 학습 곡선
================================================================================
리뷰 반영 (③ 데이터 사용 통일, ④ 학습 곡선, ① 시드별 결과의 준비 단계).
학습은 다시 하지 않는다. optimal_v5 에서 이미 학습한 5개 시드의 체크포인트(50,000 스텝 간격)를
검증 집합 600개로 평가하고, PID 최종 선택(pid_select_validate_v4.py)과 같은 함수로 시드마다 하나씩 고른다.

선택 함수 (pid_followup_utils_v4.py 를 그대로 import)
  1) 제약을 만족하는 체크포인트만 남김
       pid_exact : successful(s) — 검증 600개 모두 v4 성공(마지막 2 s |θ|≤3°, |θ̇|≤0.2, |ẋ|≤0.05), 레일 이탈 0
       upright   : 검증 600개 모두 마지막 2 s |θ|≤3°, |θ̇|≤0.2 (카트 정지 조건 제외), 레일 이탈 0
  2) (RMSE, Ts, E) 파레토 전선
  3) J = Σ w·(지표 − lo)/(hi − lo) 최소   (w = WEIGHTS['primary'], lo/hi = PID 최종 파일의 normalization 그대로)
  4) 제약을 만족하는 체크포인트가 없으면 (사전에 정한 대체 규칙)
       조건 만족 시행 수 ↓ → 레일 이탈 수 ↑ → J ↑ 순으로 하나를 고르고 constraint_met=false 로 기록
  * PID 의 극점 조건(strict)은 비선형 정책인 PPO 에는 적용하지 않는다 (보고서에 명시).

실행 (cp_eval 폴더에서)
  python ppo_reselect.py check            # 환경 · 재현성 점검 (먼저 한 번)
  python ppo_reselect.py score            # 모든 체크포인트 검증 평가 → results/ckpt_scores_val.csv (이어서 실행 가능)
  python ppo_reselect.py select --constraint pid_exact   # 또는 upright. 결과를 고정(덮어쓰기 금지)
  python ppo_reselect.py curve            # 학습 곡선 → results/learning_curves.png
  python ppo_reselect.py check --sb3      # (선택) torch 없는 numpy 정책과 SB3 predict(deterministic=True) 비교
  python ppo_reselect.py pid-check --val-csv <validation_all.csv>
                                                       # PID 검증 선택을 보고서 성공 정의(upright)로 다시 해 보기

필요: numpy, scipy, pandas, matplotlib (sb3 비교만 stable-baselines3·torch)
테스트 집합은 이 스크립트 어디에서도 쓰지 않는다.
"""
import argparse
import datetime as dt
import glob
import hashlib
import json
import os
import platform
import shutil
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                                              # 레포 루트 (InversePendulum)

# 폴더 위치: 레포 안(InversePendulum/optimal_v4) 또는 레포 옆(…/optimal_v4) 을 자동으로 찾는다.
# 직접 지정: --v4-dir "경로" / --runs-dir "경로"  (또는 환경변수 CP_V4_DIR / CP_RUNS_DIR)
_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--v4-dir")
_pre.add_argument("--runs-dir")
_PRE, _ = _pre.parse_known_args()
_V4_FILES = ("common_v4.py", "pid_followup_utils_v4.py")


def _candidates(explicit, env, sub):
    c = [explicit, os.environ.get(env), os.path.join(ROOT, sub), os.path.join(os.path.dirname(ROOT), sub)]
    out = []
    for x in c:
        if x and os.path.abspath(x) not in out:
            out.append(os.path.abspath(x))
    return out


def _find_v4_dir():
    """common_v4.py 와 pid_followup_utils_v4.py 가 함께 있는 폴더 (= PID 를 실제로 고른 optimal_v4)"""
    cands = _candidates(_PRE.v4_dir, "CP_V4_DIR", "optimal_v4")
    for c in cands:
        if all(os.path.exists(os.path.join(c, f)) for f in _V4_FILES):
            return c
    lines = [f"  {c}\n      " + ", ".join(f"{f}: {'있음' if os.path.exists(os.path.join(c, f)) else '없음'}" for f in _V4_FILES)
             for c in cands]
    sys.exit("common_v4.py 와 pid_followup_utils_v4.py 가 함께 있는 폴더를 찾지 못했습니다. 찾아본 곳:\n" + "\n".join(lines)
             + '\n→ PID 를 고른 optimal_v4 폴더를 --v4-dir "경로" 로 지정하세요.')


def _find_runs_dir():
    """PPO 시드 폴더(seed0~4) 가 있는 곳. 체크포인트(ckpt/*.zip) 가 있는 쪽을 우선한다."""
    cands = _candidates(_PRE.runs_dir, "CP_RUNS_DIR", os.path.join("optimal_v5", "models", "ppo_v5_upright_runs"))
    if _PRE.runs_dir or os.environ.get("CP_RUNS_DIR"):
        if os.path.isdir(cands[0]):
            return cands[0]
    for pattern in (("seed*", "ckpt", "*.zip"), ("seed*", "history.json")):
        for c in cands:
            if glob.glob(os.path.join(c, *pattern)):
                return c
    return None


V4_DIR = _find_v4_dir()
for p in (HERE, V4_DIR):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

import common_v4 as V                                                     # noqa: E402  (설계·검증 집합, 시뮬레이터, v4 지표)
import pid_followup_utils_v4 as U                                         # noqa: E402  (PID 선택 함수 그대로)
from controllers import PPOPolicy                                         # noqa: E402  (cp_eval: torch 없이 결정적 행동)

RUNS = _find_runs_dir()


def need_runs():
    if RUNS is None:
        sys.exit("PPO 학습 폴더(seed0~4 가 있는 ppo_v5_upright_runs)를 찾지 못했습니다.\n"
                 '→ --runs-dir "…\\optimal_v5\\models\\ppo_v5_upright_runs" 로 지정하세요.')


def show_paths():
    print(f"사용 경로\n  optimal_v4 : {V4_DIR}\n  common_v4  : {V.__file__}\n  cartpole_common : {V.C.__file__}\n"
          f"  PPO 학습   : {RUNS}\n  PID 파일   : {PID_FILE}\n")


PID_FILE = os.path.join(HERE, "example", "pid_gains.json")   # cp_eval 이 평가한 PID 최종 파일
OUT = os.path.join(HERE, "results_followup", "ppo_reselect")          # evaluate.py 의 results/ 와 섞이지 않게
MODELS = os.path.join(HERE, "models", "ppo_val")                        # 검증으로 고른 시드별 모델
SCORES = os.path.join(OUT, "ckpt_scores_val.csv")
SELECTION = os.path.join(MODELS, "selection_val.json")
SEEDS = [0, 1, 2, 3, 4]
STEPS = list(range(50_000, 2_000_001, 50_000))                        # 체크포인트 40개
OBJ = list(U.OBJ)                                                       # ('rmse_deg', 'ts_success', 'effort')
CONSTRAINTS = {
    "pid_exact": dict(feasible="feasible_pid_exact", J="J_pid_exact", ts="ts_success", count="n_success",
                      text="검증 600개 모두 v4 성공(|θ|≤3°, |θ̇|≤0.2 rad/s, |ẋ|≤0.05 m/s 를 마지막 2 s 유지) + 레일 이탈 0"),
    "upright": dict(feasible="feasible_upright", J="J_upright", ts="ts_upright", count="n_upright",
                    text="검증 600개 모두 마지막 2 s 동안 |θ|≤3°, |θ̇|≤0.2 rad/s (카트 정지 제외) + 레일 이탈 0"),
}
SEED_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]   # 고정 순서 (시드 0~4)


# ------------------------------------------------------------------ 공통
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def anchors_and_weights():
    """PID 최종 파일에 기록된 정규화 상수와 가중치를 그대로 쓴다 (새로 계산하지 않음)"""
    pid = U.load(PID_FILE)
    a = pid["normalization"]
    w = tuple(U.WEIGHTS["primary"])
    if list(a["objectives"]) != OBJ:
        raise RuntimeError(f"PID 파일의 정규화 지표 {a['objectives']} 가 {OBJ} 와 다릅니다.")
    if tuple(pid.get("weights", w)) != w:
        raise RuntimeError(f"PID 파일의 가중치 {pid['weights']} 가 WEIGHTS['primary'] {w} 와 다릅니다.")
    return pid, a, w


class Policy:
    """cp_eval 의 PPOPolicy(결정적 행동 = 가우시안 평균) 를 v4 batch_run 인터페이스로 감쌈"""

    def __init__(self, path, backend="numpy"):
        self.p = PPOPolicy(path, V.C.F_MAX, backend)

    def reset(self, N):
        pass

    def act(self, S):
        return self.p.act(S)


def upright_settling(r):
    """v4 batch_run(record=True) 결과에서 |θ|, |θ̇| 기준 정착시간을 '직립 유지' 시행 전체에 대해 계산.
    v4 summarize 의 ts_success 는 카트 정지까지 성공한 시행만 평균하므로, upright 제약용으로 따로 구한다."""
    m = V.stable_mask(r["S_hist"], theta_only=True)                      # (T+1, N)
    bad = ~m
    idx = np.arange(bad.shape[0])[:, None]
    last_bad = np.where(bad.any(axis=0), np.max(np.where(bad, idx, -1), axis=0), -1)
    ts = np.where(r["upright"], (last_bad + 1) * V.C.DT, np.nan)
    ok = r["success"]
    if ok.any() and not np.allclose(ts[ok], r["settling_time_s"][ok]):
        raise RuntimeError("직립 정착시간 계산이 v4 의 settling_time_s 와 다릅니다.")
    return ts


def evaluate(path, S, a, w, backend="numpy"):
    r = V.batch_run(Policy(path, backend), S, record=True)
    s = V.summarize(r)
    ts_up = upright_settling(r)
    n_up = int(r["upright"].sum())
    row = {k: s[k] for k in ("n", "n_success", "fail_rail", "fail_not_stopped", "fail_not_upright", "rmse_deg",
                             "rmse_p95", "ts_success", "ts_p95", "effort", "effort_p95", "max_abs_x_max",
                             "saturation_pct")}
    row["n_upright"] = n_up
    row["ts_upright"] = float(np.nanmean(ts_up)) if n_up else np.nan
    row["feasible_pid_exact"] = bool(U.successful(s))
    row["J_pid_exact"] = U.score(s, a, w) if all(U.finite(s[k]) for k in OBJ) else np.nan
    su = dict(rmse_deg=s["rmse_deg"], ts_success=row["ts_upright"], effort=s["effort"])
    row["feasible_upright"] = bool(n_up == s["n"] and s["fail_rail"] == 0 and all(U.finite(su[k]) for k in OBJ))
    row["J_upright"] = U.score(su, a, w) if all(U.finite(su[k]) for k in OBJ) else np.nan
    return row


def ckpt_paths(seed):
    return sorted(glob.glob(os.path.join(RUNS, f"seed{seed}", "ckpt", "*.zip")))


def history(seed):
    return U.load(os.path.join(RUNS, f"seed{seed}", "history.json"))


def old_selected_step(H):
    """optimal_v5 select 의 규칙(설계 집합 누적 직립시간)으로 골랐던 스텝"""
    return max(H, key=lambda r: (round(float(r["upright_time_s"]), 10), int(r["n_survived"]), float(r["mean_return"])))["step"]


# ------------------------------------------------------------------ check
def cmd_check(args):
    show_paths()
    need_runs()
    print("[0] PID 를 고를 때 쓴 코드와 같은 버전인지 (pid_gains.json 의 해시 기록과 대조)")
    rec = U.load(PID_FILE).get("environment", {})
    for f in (V.__file__, V.C.__file__, U.__file__):
        name = os.path.basename(f)
        if name in rec:
            same = sha256(f) == rec[name]
            print(f"    {name:28s} {'같음' if same else '다름 ← PID 선택 때와 다른 버전'}")
    print("[1] v4 공통 설정 · 상태 집합 크기 · 시드 (pid_followup_utils_v4.check_environment)")
    U.check_environment()
    print("    통과")

    print("[2] PID 최종 파일의 정규화 상수 · 가중치")
    pid, a, w = anchors_and_weights()
    print(f"    {PID_FILE}\n    lo={np.round(a['lo'], 4).tolist()}  hi={np.round(a['hi'], 4).tolist()}  w={w}")

    print("[3] PID 검증 결과 재현 (같은 평가 경로인지 확인) 과 PID 의 J")
    Sv, _ = V.eval_states("val")
    s = V.summarize(V.batch_run(V.BatchPID(pid["gains"]), Sv))
    ref = pid["validation_summary"]
    same = all(np.isclose(s[k], ref[k], rtol=1e-6, atol=1e-9) for k in (*OBJ, "n_success", "max_abs_x_max"))
    print(f"    재현 {'OK' if same else '불일치!'}  |  {V.fmt_summary(s)}")
    print(f"    PID J(primary, 검증) = {U.score(s, a, w):.4f}   ← PPO 체크포인트 J 와 같은 척도")
    if not same:
        raise RuntimeError("PID 검증 결과가 재현되지 않습니다. common_v4 / cartpole_common 버전을 확인하세요.")

    print("[4] 학습 당시 기록 재현: 기존 selected.zip 을 설계 집합으로 평가 → history.json 과 비교")
    Sd, _ = V.design_states()
    all_ok = True
    for seed in SEEDS:
        H = history(seed)
        step = old_selected_step(H)
        h = next(r for r in H if r["step"] == step)
        sel = os.path.join(RUNS, f"seed{seed}", "selected.zip")
        s = V.summarize(V.batch_run(Policy(sel), Sd))
        ok = all(np.isclose(s[k], h[k], rtol=1e-6, atol=1e-9) for k in ("rmse_deg", "effort", "max_abs_x_max"))
        all_ok &= ok
        print(f"    seed{seed} step {step:>7d}: {'OK' if ok else '불일치!'}  RMSE {s['rmse_deg']:.4f} (기록 {h['rmse_deg']:.4f}), "
              f"E {s['effort']:.2f} (기록 {h['effort']:.2f})")
    if not all_ok:
        raise RuntimeError("numpy 정책이 학습 당시 SB3 평가를 재현하지 못했습니다.")

    print("[5] 체크포인트 목록")
    missing = False
    for seed in SEEDS:
        files = ckpt_paths(seed)
        steps = sorted(int(os.path.splitext(os.path.basename(f))[0]) for f in files)
        lack = [s_ for s_ in STEPS if s_ not in steps]
        print(f"    seed{seed}: {len(files)}개" + (f"  (없는 스텝 {len(lack)}개: {lack[:4]}{' …' if len(lack) > 4 else ''})" if lack else "  (40개 모두 있음)"))
        missing |= len(files) == 0
    if missing:
        print("    ※ ckpt 폴더가 비어 있는 시드가 있습니다. ckpt/ 는 .gitignore 대상이라 학습한 컴퓨터에만 있습니다.\n"
              "      없다면 설정을 바꾸지 않고 optimal_v5 에서 `python ppo_v5.py train` 으로 다시 학습해야 합니다.")

    if args.sb3:
        print("[6] numpy 정책 vs SB3 predict(deterministic=True)")
        from stable_baselines3 import PPO
        for seed in SEEDS:
            path = os.path.join(RUNS, f"seed{seed}", "selected.zip")
            model = PPO.load(path, device="cpu")
            obs_S = Sv.copy()
            obs = np.stack([obs_S[:, 0], obs_S[:, 1], np.sin(obs_S[:, 2]), np.cos(obs_S[:, 2]), obs_S[:, 3]], 1).astype(np.float32)
            a_sb3, _ = model.predict(obs, deterministic=True)
            F_sb3 = V.C.F_MAX * np.asarray(a_sb3, dtype=np.float64).reshape(-1)
            F_np = Policy(path).act(obs_S)
            print(f"    seed{seed}: 최대 |ΔF| = {np.max(np.abs(F_sb3 - F_np)):.2e} N")
    print("\n점검 완료.")


# ------------------------------------------------------------------ score
def cmd_score(args):
    need_runs()
    _, a, w = anchors_and_weights()
    Sv, _ = V.eval_states("val")
    os.makedirs(OUT, exist_ok=True)
    done = pd.read_csv(SCORES) if os.path.exists(SCORES) else pd.DataFrame(columns=["seed", "step"])
    have = {(int(r.seed), int(r.step)) for r in done.itertuples()}
    rows = done.to_dict("records")
    for seed in SEEDS:
        files = ckpt_paths(seed)
        if not files:
            print(f"seed{seed}: 체크포인트 없음 — 건너뜀 (check 참고)")
            continue
        for f in files:
            step = int(os.path.splitext(os.path.basename(f))[0])
            if (seed, step) in have:
                continue
            row = dict(seed=seed, step=step, **evaluate(f, Sv, a, w), path=os.path.abspath(f), sha256=sha256(f))
            rows.append(row)
            print(f"seed{seed} {step:>8d}  성공 {row['n_success']}/600  직립 {row['n_upright']}/600  레일 {row['fail_rail']}  "
                  f"RMSE {row['rmse_deg']:.3f}  Ts {row['ts_upright']:.3f}  E {row['effort']:.1f}  "
                  f"J(pid_exact) {row['J_pid_exact']:.4f}  J(upright) {row['J_upright']:.4f}", flush=True)
        pd.DataFrame(rows).sort_values(["seed", "step"]).to_csv(SCORES, index=False, encoding="utf-8-sig")
    print(f"\n저장: {SCORES}  (검증 집합만 사용)")


# ------------------------------------------------------------------ select
def choose(df, c):
    """한 시드의 체크포인트들 → (선택 행, 제약 만족 여부, 제약 만족 개수)"""
    q = df[df[c["feasible"]].astype(bool)]
    if len(q):
        cands = [dict(summary=dict(rmse_deg=r["rmse_deg"], ts_success=r[c["ts"]], effort=r["effort"]), row=r)
                 for _, r in q.iterrows()]
        pf = U.pareto(cands)                                              # PID 와 같은 파레토 함수
        best = min(pf, key=lambda d: d["row"][c["J"]])["row"]
        return best, True, len(q)
    d = df.assign(_J=df[c["J"]].fillna(np.inf))
    best = d.sort_values([c["count"], "fail_rail", "_J"], ascending=[False, True, True]).iloc[0]
    return best, False, 0


def cmd_select(args):
    need_runs()
    if os.path.exists(SELECTION) and not args.force:
        sys.exit(f"이미 고정된 선택이 있습니다: {SELECTION}\n선택은 한 번만 합니다. 정말 다시 하려면 --force (이유를 보고서에 기록).")
    c = CONSTRAINTS[args.constraint]
    pid, a, w = anchors_and_weights()
    df = pd.read_csv(SCORES)
    os.makedirs(MODELS, exist_ok=True)
    per_seed = []
    for seed in SEEDS:
        d = df[df.seed == seed]
        if d.empty:
            sys.exit(f"seed{seed} 점수가 없습니다. score 를 먼저 실행하세요.")
        if len(d) != len(STEPS):
            print(f"  [주의] seed{seed}: 체크포인트 {len(d)}개 (예상 {len(STEPS)}개)")
        best, met, n_q = choose(d, c)
        src = best["path"] if os.path.isabs(best["path"]) else os.path.join(ROOT, best["path"])
        if sha256(src) != best["sha256"]:
            raise RuntimeError(f"{src} 가 score 이후 바뀌었습니다.")
        dst = os.path.join(MODELS, f"seed{seed}_val.zip")
        shutil.copy(src, dst)
        H = history(seed)
        per_seed.append(dict(
            seed=seed, selected_step=int(best["step"]), constraint_met=bool(met), n_qualified_ckpts=int(n_q),
            n_ckpts=int(len(d)), model=os.path.relpath(dst, ROOT), sha256=sha256(dst),
            old_selected_step_design=int(old_selected_step(H)),
            validation={k: (None if isinstance(best[k], float) and not np.isfinite(best[k]) else
                            (best[k].item() if hasattr(best[k], "item") else best[k]))
                        for k in ("n", "n_success", "n_upright", "fail_rail", "fail_not_stopped", "fail_not_upright",
                                  "rmse_deg", "ts_success", "ts_upright", "effort", "max_abs_x_max", "J_pid_exact", "J_upright")}))
    Sv, _ = V.eval_states("val")
    pid_val = V.summarize(V.batch_run(V.BatchPID(pid["gains"]), Sv))
    out = dict(
        note="PPO follow-up: validation-selected with the PID selection function; no test used",
        created=dt.datetime.now().isoformat(timespec="seconds"),
        constraint=args.constraint, constraint_text=c["text"],
        rule=["제약 만족 체크포인트만 → (RMSE, Ts, E) 파레토 → J 최소 (pid_followup_utils_v4: successful/pareto/score)",
              "제약 만족 체크포인트가 없으면: 조건 만족 시행 수 ↓ → 레일 이탈 ↑ → J ↑ (constraint_met=false)",
              "PID 의 극점 조건(strict)은 PPO 에 적용하지 않음"],
        weights=list(w), normalization=a, pid_reference=dict(file=os.path.abspath(PID_FILE),
                                                             J_val=U.score(pid_val, a, w), gains=pid["gains"]),
        seeds=per_seed,
        environment=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                         files={os.path.abspath(p): sha256(p) for p in
                                (__file__, U.__file__, V.__file__, V.C.__file__, PID_FILE, SCORES)}),
    )
    U.dump(SELECTION, out)
    print(f"제약: {args.constraint} — {c['text']}")
    print(f"PID 의 검증 J = {out['pid_reference']['J_val']:.4f}")
    print(" 시드  선택 스텝  제약만족  만족 ckpt 수   성공/직립(600)   RMSE    Ts      E      J      (이전 선택: 설계 집합)")
    for r in per_seed:
        v = r["validation"]
        print(f"  {r['seed']}   {r['selected_step']:>8d}   {'예' if r['constraint_met'] else '아니오':<4s}   {r['n_qualified_ckpts']:>3d}/{r['n_ckpts']:<3d}"
              f"   {v['n_success']:>3d}/{v['n_upright']:>3d}   {v['rmse_deg']:.3f}  {v[c['ts']] or float('nan'):.3f}  {v['effort']:6.1f}  "
              f"{(v[c['J']] if v[c['J']] is not None else float('nan')):.4f}   ({r['old_selected_step_design']})")
    print(f"\n고정: {SELECTION}\n모델: {MODELS}/seed*_val.zip   ← 이후 테스트 평가는 이 파일만 사용")


# ------------------------------------------------------------------ curve
def cmd_curve(args):
    need_runs()
    plt = V.plt_setup()
    plt.rcParams.update({"axes.grid": True, "grid.color": "#e6e6e6", "grid.alpha": 1.0, "grid.linewidth": 0.8,
                         "axes.edgecolor": "#9c9c9c", "xtick.color": "#666666", "ytick.color": "#666666",
                         "legend.frameon": False, "lines.linewidth": 2.0})
    df = pd.read_csv(SCORES) if os.path.exists(SCORES) else None
    sel = U.load(SELECTION) if os.path.exists(SELECTION) else None
    cname = sel["constraint"] if sel else args.constraint
    c = CONSTRAINTS[cname]
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.2), sharex=True)
    panels = [(ax[0, 0], "(a) 에피소드 보상 합 — 설계 집합 148개, 학습 중 기록", "보상 합 (평균)"),
              (ax[0, 1], "(b) 누적 직립시간 — 설계 집합 148개, 학습 중 기록", "직립시간 [s] (10 s 중)"),
              (ax[1, 0], f"(c) 선택 함수 J — 검증 집합 600개 (낮을수록 좋음)", "J (PID 와 같은 척도)"),
              (ax[1, 1], f"(d) 조건 만족 시행 수 — 검증 집합 600개 ({cname})", "시행 수 / 600")]
    for seed, col in zip(SEEDS, SEED_COLORS):
        H = history(seed)
        st = np.array([r["step"] for r in H]) / 1e6
        ax[0, 0].plot(st, [r["mean_return"] for r in H], color=col, label=f"seed {seed}")
        ax[0, 1].plot(st, [r["upright_time_s"] for r in H], color=col)
        if df is not None and (df.seed == seed).any():
            d = df[df.seed == seed].sort_values("step")
            ax[1, 0].plot(d.step / 1e6, d[c["J"]], color=col)
            ax[1, 1].plot(d.step / 1e6, d[c["count"]], color=col)
        if sel:
            r = next(x for x in sel["seeds"] if x["seed"] == seed)
            s_ = r["selected_step"]
            h = next((x for x in H if x["step"] == s_), None)
            kw = dict(marker="o", ms=8, mfc=col, mec="white", mew=2, zorder=5, ls="none")
            if h:
                ax[0, 0].plot(s_ / 1e6, h["mean_return"], **kw)
                ax[0, 1].plot(s_ / 1e6, h["upright_time_s"], **kw)
            if df is not None:
                dd = df[(df.seed == seed) & (df.step == s_)]
                if len(dd):
                    ax[1, 0].plot(s_ / 1e6, dd[c["J"]].iloc[0], **kw)
                    ax[1, 1].plot(s_ / 1e6, dd[c["count"]].iloc[0], **kw)
    if sel:
        ax[1, 0].axhline(sel["pid_reference"]["J_val"], color="#666666", lw=1.2, ls="--")
        ax[1, 0].annotate("PID (검증)", xy=(1.0, sel["pid_reference"]["J_val"]), xycoords=("axes fraction", "data"),
                          xytext=(-4, 4), textcoords="offset points", ha="right", va="bottom", fontsize=8.5, color="#666666")
    ax[1, 1].axhline(600, color="#9c9c9c", lw=1.0, ls="--")
    for a_, title, yl in panels:
        a_.set_title(title, loc="left", fontsize=10)
        a_.set_ylabel(yl)
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
    for a_ in ax[1]:
        a_.set_xlabel("학습 스텝 [백만]")
    if df is None:
        for a_ in ax[1]:
            a_.text(0.5, 0.5, "score 실행 후 표시", transform=a_.transAxes, ha="center", color="#666666")
    handles, labels = ax[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    note = "● = 시드별 선택 체크포인트 (검증 집합 기준)" if sel else "선택 전 (select 실행 후 선택 지점 표시)"
    fig.text(0.99, 0.005, note + "  |  체크포인트 간격 50,000 스텝", ha="right", va="bottom", fontsize=8, color="#666666")
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "learning_curves.png")
    fig.savefig(path, dpi=200)
    # 그림의 원자료 (표 보기용)
    rows = []
    for seed in SEEDS:
        for r in history(seed):
            rows.append(dict(seed=seed, step=r["step"], design_mean_return=r["mean_return"],
                             design_upright_time_s=r["upright_time_s"]))
    cur = pd.DataFrame(rows)
    if df is not None:
        cur = cur.merge(df[["seed", "step", c["J"], c["count"], "n_success", "n_upright", "rmse_deg", c["ts"], "effort"]]
                        .rename(columns=lambda k: k if k in ("seed", "step") else "val_" + k), on=["seed", "step"], how="left")
    cur.to_csv(os.path.join(OUT, "learning_curves.csv"), index=False, encoding="utf-8-sig")
    print(f"저장: {path}\n      {os.path.join(OUT, 'learning_curves.csv')}")


# ------------------------------------------------------------------ pid-check
def cmd_pid_check(args):
    """PID 검증 선택을 보고서 3.1절 성공 정의(upright, 카트 정지 제외)로 다시 해 본다.
    pid_select_validate_v4.py 가 남긴 validation_all.csv(검증 후보 전체 + 극점 판정)를 다시 평가한다. 테스트 집합은 쓰지 않는다."""
    show_paths()
    pid, a, w = anchors_and_weights()
    keys = list(U.KEYS)
    df = pd.read_csv(args.val_csv, encoding="utf-8-sig")
    need = keys + ["pole_status", "rmse_deg", "effort", "n_success"]
    if [k for k in need if k not in df.columns]:
        sys.exit(f"{args.val_csv} 에 열이 없습니다: {[k for k in need if k not in df.columns]}")
    Sv, _ = V.eval_states("val")
    rows, mismatch = [], 0
    for i, r in enumerate(df.itertuples(index=False), 1):
        r = r._asdict()
        g = {k: float(r[k]) for k in keys}
        res = V.batch_run(V.BatchPID(g), Sv, record=True)
        s = V.summarize(res)
        if not all(np.isclose(s[k], r[k], rtol=1e-6, atol=1e-9) for k in ("rmse_deg", "effort", "n_success")):
            mismatch += 1
        ts_up = upright_settling(res)
        n_up = int(res["upright"].sum())
        su = dict(rmse_deg=s["rmse_deg"], ts_success=float(np.nanmean(ts_up)) if n_up else np.nan, effort=s["effort"])
        fin = all(U.finite(su[k]) for k in OBJ)
        rows.append(dict(**g, pole_status=r["pole_status"], n=s["n"], n_success=s["n_success"], n_upright=n_up,
                         fail_rail=s["fail_rail"], rmse_deg=s["rmse_deg"], ts_success=s["ts_success"],
                         ts_upright=su["ts_success"], effort=s["effort"],
                         feasible_pid_exact=bool(U.successful(s)),
                         feasible_upright=bool(n_up == s["n"] and s["fail_rail"] == 0 and fin),
                         J_pid_exact=U.score(s, a, w) if all(U.finite(s[k]) for k in OBJ) else np.nan,
                         J_upright=U.score(su, a, w) if fin else np.nan))
        if i % 25 == 0:
            print(f"  {i}/{len(df)}", flush=True)
    out = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    out.to_csv(os.path.join(OUT, "pid_check_upright.csv"), index=False, encoding="utf-8-sig")
    if mismatch:
        print(f"[주의] {mismatch}개 후보의 재평가 값이 validation_all.csv 와 다릅니다 (common_v4 버전 확인).")
    frozen = np.array([pid["gains"][k] for k in keys])

    def winner(feas_col, J_col, ts_col, allowed):
        q = out[out[feas_col] & out.pole_status.isin(allowed)]
        if q.empty:
            return None
        c = [dict(summary=dict(rmse_deg=x["rmse_deg"], ts_success=x[ts_col], effort=x["effort"]), row=x) for _, x in q.iterrows()]
        return min(U.pareto(c), key=lambda d: d["row"][J_col])["row"]

    print(f"\n후보 {len(out)}개 (검증 600개). 보고서 성공 정의를 만족하는 후보 {int(out.feasible_upright.sum())}개, "
          f"카트 정지까지 만족하는 후보 {int(out.feasible_pid_exact.sum())}개")
    result = {}
    for label, feas, J, ts in (("기존 규칙 재현 (pid_exact)", "feasible_pid_exact", "J_pid_exact", "ts_success"),
                               ("보고서 정의 (upright)", "feasible_upright", "J_upright", "ts_upright")):
        for mode, allowed in (("strict", {"strict"}), ("verified-neutral", {"strict", "verified_neutral"})):
            b = winner(feas, J, ts, allowed)
            if b is None:
                print(f"- {label}, 극점 {mode}: 조건을 만족하는 후보 없음")
                continue
            gb = np.array([b[k] for k in keys])
            same = bool(np.allclose(gb, frozen, rtol=1e-9, atol=1e-12))
            result[f"{feas}_{mode}"] = dict(gains={k: float(b[k]) for k in keys}, same_as_frozen=same, J=float(b[J]),
                                            rmse_deg=float(b["rmse_deg"]), ts=float(b[ts]), effort=float(b["effort"]))
            print(f"- {label}, 극점 {mode}: {'현재 PID 와 같음' if same else '현재 PID 와 다름'}  J={b[J]:.4f}  "
                  f"RMSE {b['rmse_deg']:.3f}  Ts {b[ts]:.3f}  E {b['effort']:.1f}\n    "
                  + ", ".join(f"{k}={b[k]:.4g}" for k in keys))
    U.dump(os.path.join(OUT, "pid_check_upright.json"),
           dict(note="PID validation re-selection under report success definition (upright); no test used",
                created=dt.datetime.now().isoformat(timespec="seconds"), source=os.path.abspath(args.val_csv),
                frozen_gains=pid["gains"], results=result))
    r0 = result.get("feasible_pid_exact_strict")
    if r0 is not None and not r0["same_as_frozen"]:
        print("\n[주의] 기존 규칙으로도 현재 PID 가 재현되지 않습니다. validation_all.csv 가 그 실행의 파일인지 확인하세요.")
    r1 = result.get("feasible_upright_strict")
    if r1 is not None:
        print("\n결론: " + ("보고서 정의로 골라도 PID 선택은 바뀌지 않습니다." if r1["same_as_frozen"] else
                           "보고서 정의로 고르면 PID 선택이 바뀝니다. PROTOCOL.md 규칙대로 새 게인을 PID 최종으로 쓰려면 "
                           "results_followup/ppo_reselect/pid_check_upright.json 의 게인으로 PID 파일을 만들고 eval_config.json 을 바꾸세요."))
    print(f"저장: {os.path.join(OUT, 'pid_check_upright.csv')}, pid_check_upright.json")


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="PPO 체크포인트 검증 재선택 (PID 선택 함수)")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--v4-dir", help="common_v4.py 와 pid_followup_utils_v4.py 가 있는 optimal_v4 폴더")
    common.add_argument("--runs-dir", help="PPO seed0~4 폴더가 있는 ppo_v5_upright_runs 폴더")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check", parents=[common]); p.add_argument("--sb3", action="store_true", help="SB3 predict 와 행동 비교 (torch 필요)")
    sub.add_parser("score", parents=[common])
    p = sub.add_parser("select", parents=[common]); p.add_argument("--constraint", required=True, choices=list(CONSTRAINTS))
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("curve", parents=[common]); p.add_argument("--constraint", default="upright", choices=list(CONSTRAINTS),
                                                help="select 전에 그릴 때만 사용")
    p = sub.add_parser("pid-check", parents=[common]); p.add_argument("--val-csv", required=True,
                                                    help="pid_select_validate_v4.py 출력 폴더의 validation_all.csv")
    a = ap.parse_args()
    {"check": cmd_check, "score": cmd_score, "select": cmd_select, "curve": cmd_curve,
     "pid-check": cmd_pid_check}[a.cmd](a)
