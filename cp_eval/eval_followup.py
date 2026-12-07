"""
최종 테스트 평가 — PID · LQR · PPO(시드 5개 모두)를 새 테스트 집합에서 한 번만 평가
================================================================================
리뷰 반영 (① 시드별 결과 평균 ± 표준편차, ③ 테스트 집합은 마지막에 한 번).
모든 설계·선택을 고정한 뒤에만 실행한다:
  PID  = eval_config.json 의 PID 파일 (검증 선택, 고정)
  LQR  = eval_config.json 의 LQR 파일 (Bryson; ⑦ 튜닝판을 추가했다면 eval_config 에 항목을 더하면 같이 평가됨)
  PPO  = models/ppo_val/selection_val.json 이 가리키는 시드별 모델 5개 (검증 선택, 고정)

실행 (cp_eval 폴더에서)
  python eval_followup.py make-test --seed 20261206          # 새 테스트 집합 생성 (v4 생성 규칙, 시드만 변경)
  python eval_followup.py run --test test_states_s20261206.csv [--include-old]
    --include-old : eval_config 의 기존 PPO(설계 집합으로 고른 seed3)도 'PPO_old' 로 함께 평가 (부록 비교용)

출력: cp_eval/results_followup/<테스트 파일 이름>/
  per_run.csv, summary.csv, summary_by_angle.csv, max_angle_*.csv   (evaluate.py 와 같은 형식)
  ppo_seeds.csv      시드별 행 + mean / std(ddof=1) / min / max 행
  comparison.csv/md  보고서용 비교표 (PPO 는 평균 ± 표준편차, n=5)
  TEST_USED.json     테스트 사용 기록 (같은 테스트 집합으로 다시 실행하면 거부)
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import evaluate as E                                   # noqa: E402  cp_eval 평가 함수 그대로
from controllers import load_controller                # noqa: E402
from sim import CartPole, rollout                      # noqa: E402

SELECTION = os.path.join(HERE, "models", "ppo_val", "selection_val.json")
OUT_ROOT = os.path.join(HERE, "results_followup")
USED_SEEDS = {2026: "설계 집합", 0: "검증 집합", 20261124: "초판 테스트 (이미 사용)", 20261126: "기존 테스트 (이미 사용)"}
TABLE = [("settle_rate_pct", "정착 달성률 [%]", 1), ("settling_mean_s", "정착시간 평균 [s]", 3),
         ("rmse_mean_deg", "각도 RMSE 평균 [°]", 3), ("effort_mean_N2s", "입력 사용량 E 평균 [N²·s]", 1),
         ("peak_max_deg", "최대 각도 [°]", 2), ("overshoot_mean_deg", "오버슈트 평균 [°]", 2),
         ("rail_exits", "레일 이탈 [회]", 0), ("A_pp_mean_deg", "잔류진동 p-p 평균 [°]", 4),
         ("random_theta_max_deg", "최대 복원 초기각 (무작위) [°]", 0),
         ("baseline_theta_max_deg", "최대 복원 초기각 (기준) [°]", 0)]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_json(path):
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)


def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))


# ------------------------------------------------------------------ make-test
def cmd_make_test(args):
    if not os.path.exists(SELECTION) and not args.force:
        sys.exit("PPO 선택이 아직 고정되지 않았습니다 (ppo_reselect.py select). 모든 선택을 고정한 뒤 만드세요.")
    if args.seed in USED_SEEDS:
        sys.exit(f"시드 {args.seed} 는 {USED_SEEDS[args.seed]} 시드입니다. 새 값을 쓰세요.")
    # common_v4 위치: --v4-dir → CP_V4_DIR → 레포 안 optimal_v4 → 레포 옆 optimal_v4 (PID 파일이 함께 있는 곳 우선)
    cands = []
    for c in (args.v4_dir, os.environ.get("CP_V4_DIR"), os.path.join(ROOT, "optimal_v4"),
              os.path.join(os.path.dirname(ROOT), "optimal_v4")):
        if c and os.path.abspath(c) not in cands:
            cands.append(os.path.abspath(c))
    has = [c for c in cands if os.path.exists(os.path.join(c, "common_v4.py"))]
    both = [c for c in has if os.path.exists(os.path.join(c, "pid_followup_utils_v4.py"))]
    if not has:
        sys.exit("common_v4.py 를 찾지 못했습니다. 찾아본 곳:\n  " + "\n  ".join(cands) + '\n→ --v4-dir "경로" 로 지정하세요.')
    v4 = (both or has)[0]
    sys.path.insert(0, v4)
    import common_v4 as V
    print(f"common_v4: {V.__file__}")
    # 생성 규칙 확인: 기존 시드로 만들면 test_states.csv 와 같아야 한다
    S_old, _ = V.eval_states("test")
    S_csv = E.load_eval_set({"file": "test_states.csv"}, HERE)
    if V.TEST_SEED != 20261126 or not np.allclose(S_old, S_csv, rtol=0, atol=1e-12):
        sys.exit("common_v4.eval_states('test') 가 기존 test_states.csv 를 재현하지 못했습니다.")
    orig = V.TEST_SEED
    try:
        V.TEST_SEED = args.seed
        S, meta = V.eval_states("test")
    finally:
        V.TEST_SEED = orig
    name = f"test_states_s{args.seed}.csv"
    path = os.path.join(HERE, name)
    if os.path.exists(path) and not args.force:
        sys.exit(f"{name} 가 이미 있습니다.")
    pd.DataFrame({"x": S[:, 0], "x_dot": S[:, 1], "theta_deg": [m["theta0_deg"] for m in meta],
                  "theta_dot": S[:, 3]}).to_csv(path, index=False)
    back = E.load_eval_set({"file": name}, HERE)
    if not np.allclose(back, S, rtol=0, atol=1e-12):
        sys.exit("저장한 CSV 를 다시 읽은 값이 생성값과 다릅니다.")
    save_json(os.path.join(HERE, f"test_states_s{args.seed}.json"),
              dict(seed=args.seed, n=len(S), rule="common_v4.eval_states('test') 와 같은 규칙, TEST_SEED 만 변경",
                   created=dt.datetime.now().isoformat(timespec="seconds"), sha256=sha256(path),
                   ppo_selection_sha256=sha256(SELECTION) if os.path.exists(SELECTION) else None))
    print(f"저장: {path}  ({len(S)}개, 시드 {args.seed})\n이 파일은 run 에서 한 번만 사용합니다.")


# ------------------------------------------------------------------ run
def fmt(v, nd):
    return "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{nd}f}"


def cmd_run(args):
    test_path = os.path.abspath(os.path.join(HERE, args.test)) if not os.path.isabs(args.test) else args.test
    if not os.path.exists(test_path):
        sys.exit(f"테스트 파일이 없습니다: {test_path}")
    if os.path.basename(test_path) == "test_states.csv" and not args.force:
        sys.exit("test_states.csv(시드 20261126)는 이미 사용한 테스트 집합입니다. make-test 로 만든 새 파일을 쓰세요.")
    out = os.path.join(OUT_ROOT, os.path.splitext(os.path.basename(test_path))[0])
    lock = os.path.join(out, "TEST_USED.json")
    if os.path.exists(lock) and not args.force:
        sys.exit(f"이 테스트 집합은 이미 사용했습니다: {lock}\n다시 실행하려면 --force --reason \"이유\" (보고서에 기록).")
    if args.force and os.path.exists(lock) and not args.reason:
        sys.exit("--force 에는 --reason 이 필요합니다.")
    sel = load_json(SELECTION)

    with open(os.path.join(HERE, "eval_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    sim = cfg["sim"]
    plant = CartPole(**cfg["plant"], dt=sim["dt"])
    specs = {}
    for name, spec in cfg["controllers"].items():
        if spec.get("enabled", True) is False:
            continue
        if spec["type"].lower() == "ppo":
            if args.include_old:
                specs["PPO_old"] = spec
            continue
        specs[name] = spec
    for r in sel["seeds"]:
        path = os.path.join(ROOT, r["model"])
        if sha256(path) != r["sha256"]:
            sys.exit(f"{path} 가 선택 고정 이후 바뀌었습니다.")
        specs[f"PPO_s{r['seed']}"] = {"type": "ppo", "file": path, "backend": "numpy"}

    prev = load_json(lock) if os.path.exists(lock) else None
    save_json(lock, dict(test_file=os.path.basename(test_path), test_sha256=sha256(test_path),
                         started=dt.datetime.now().isoformat(timespec="seconds"), controllers=list(specs),
                         ppo_selection_sha256=sha256(SELECTION), ppo_constraint=sel["constraint"],
                         rerun_reason=args.reason, previous=prev))

    ctrls = {}
    for name, spec in specs.items():
        ctrls[name] = load_controller(name, spec, cfg, plant, HERE)
        print(f"  {name:8s} ← {ctrls[name].describe()}")
    S = E.load_eval_set({"file": test_path}, HERE)
    print(f"테스트 집합: {os.path.basename(test_path)}  ({len(S)}개)")

    per_run, summ, by_angle, max_rows, max_summ = [], [], [], [], []
    for name, ctrl in ctrls.items():
        r = rollout(plant, ctrl, S, sim["t_end"], sim["f_max"], sim["x_max"])
        df = E.evaluate_runs(name, r, cfg)
        per_run.append(df)
        summ.append({"controller": name, **E.summarize(df, cfg)})
        for a, d in df.groupby(df["theta0_deg"].round(1)):
            by_angle.append({"controller": name, "theta0_deg": a, **E.summarize(d, cfg)})
        if cfg["metrics"].get("max_initial_angle"):
            d, s = E.max_initial_angle(name, ctrl, plant, cfg)
            max_rows.append(d)
            max_summ.append(s)
        print(f"  {name} 완료", flush=True)

    os.makedirs(out, exist_ok=True)
    pd.concat(per_run).to_csv(os.path.join(out, "per_run.csv"), index=False, encoding="utf-8-sig")
    summary = pd.DataFrame(summ)
    if max_summ:
        pd.concat(max_rows).to_csv(os.path.join(out, "max_angle_detail.csv"), index=False, encoding="utf-8-sig")
        pd.DataFrame(max_summ).to_csv(os.path.join(out, "max_angle_summary.csv"), index=False, encoding="utf-8-sig")
        summary = summary.merge(pd.DataFrame(max_summ), on="controller")
    summary.to_csv(os.path.join(out, "summary.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(by_angle).to_csv(os.path.join(out, "summary_by_angle.csv"), index=False, encoding="utf-8-sig")

    # PPO 시드 집계: 시드별 요약값의 평균 / 표준편차(ddof=1) / 최소 / 최대
    ppo = summary[summary.controller.str.startswith("PPO_s")].set_index("controller")
    num = ppo.select_dtypes(include=[np.number, bool]).astype(float)
    stats = pd.DataFrame({"mean": num.mean(), "std": num.std(ddof=1), "min": num.min(), "max": num.max()}).T
    pd.concat([num, stats]).to_csv(os.path.join(out, "ppo_seeds.csv"), encoding="utf-8-sig")

    # 보고서용 비교표
    others = [c for c in summary.controller if not c.startswith("PPO_s") and c != "PPO_old"]
    cols = others + [f"PPO (평균 ± 표준편차, n={len(ppo)})"] + (["PPO_old"] if "PPO_old" in set(summary.controller) else [])
    s_idx = summary.set_index("controller")
    rows_csv, lines = [], ["| 지표 | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for key, label, nd in TABLE:
        if key not in s_idx.columns:
            continue
        cells, rec = [], {"metric": key, "label": label}
        for c in others:
            v = float(s_idx.loc[c, key]); cells.append(fmt(v, nd)); rec[c] = v
        m, sd = float(stats.loc["mean", key]), float(stats.loc["std", key])
        cells.append(f"{fmt(m, nd)} ± {fmt(sd, nd)}"); rec["PPO_mean"], rec["PPO_std"] = m, sd
        rec["PPO_min"], rec["PPO_max"] = float(stats.loc["min", key]), float(stats.loc["max", key])
        if "PPO_old" in s_idx.index:
            v = float(s_idx.loc["PPO_old", key]); cells.append(fmt(v, nd)); rec["PPO_old"] = v
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
        rows_csv.append(rec)
    pd.DataFrame(rows_csv).to_csv(os.path.join(out, "comparison.csv"), index=False, encoding="utf-8-sig")
    note = (f"\n테스트 집합 {os.path.basename(test_path)} ({len(S)}개). PPO 는 시드 {len(ppo)}개의 검증 선택 모델"
            f"(제약 {sel['constraint']})을 각각 평가한 값의 평균 ± 표준편차(ddof=1). 시드별 값은 ppo_seeds.csv.\n")
    with open(os.path.join(out, "comparison.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n" + note)
    print("\n" + "\n".join(lines) + note)
    rec = load_json(lock); rec["finished"] = dt.datetime.now().isoformat(timespec="seconds"); save_json(lock, rec)
    print(f"결과: {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="최종 테스트 평가 (한 번만)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("make-test"); p.add_argument("--seed", type=int, required=True); p.add_argument("--force", action="store_true")
    p.add_argument("--v4-dir", help="common_v4.py 가 있는 optimal_v4 폴더 (자동으로 못 찾을 때만)")
    p = sub.add_parser("run"); p.add_argument("--test", required=True); p.add_argument("--include-old", action="store_true")
    p.add_argument("--force", action="store_true"); p.add_argument("--reason", default=None)
    a = ap.parse_args()
    {"make-test": cmd_make_test, "run": cmd_run}[a.cmd](a)
