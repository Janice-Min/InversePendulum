"""cp_eval 전용 민감도 분석. 이 파일 하나를 cp_eval/에 넣어 실행합니다.

기존 sim.py / metrics.py / controllers.py / evaluate.py / eval_config.json을
그대로 읽습니다. common_v4.py, cartpole_common.py, NPZ/별도 PPO 로더는 필요 없습니다.

  python sensitivity_cp_eval.py check
  python sensitivity_cp_eval.py all --protocol v4
  python sensitivity_cp_eval.py pid --protocol v4
  python sensitivity_cp_eval.py lqr --protocol v4
  python sensitivity_cp_eval.py ppo --protocol v4

--protocol v4 (기본): 앞서 선택한 v4 검증/테스트 생성 규칙 및 보고서 5.1·4.2절의 성공 조건
  (레일 이탈 없음 + 마지막 2초 |θ|<=3°, |θ̇|<=0.2 rad/s). 카트 정지 조건은 쓰지 않는다
  (보고서: 카트 위치·속도는 보조 확인). 물리 모델/적분기는 cp_eval의 것을 사용.
--protocol cp-eval: eval_config.json의 초기조건과 evaluate.py의 지표를 그대로 사용.
  두 모드는 초기조건과 Ts 유효 시행 집합이 다르므로 결과를 섞지 않습니다.

PPO 보상 민감도: 현재 models/ppo_best.zip와 동일한 원본인
../optimal_v5/models/ppo_v5_upright.zip 및 같은 계열 4개 변형 모델/JSON을
자동 연결합니다. 모두 같은 프로젝트에 있으면 파일을 옮기거나 재학습할 필요가 없습니다.
한 폴더로 모으려면 ppo_v5_upright*.zip, ppo_v5_upright*.json을 cp_eval/models/에 복사.
기준 ppo_best.zip는 덮어쓰지 않습니다. --ppo-model-dir로 위치 지정도 가능합니다.

출력: cp_eval/results/sensitivity_v4/{val,test,design}/ 또는
      cp_eval/results/sensitivity_cp_eval/ (자동 생성)
PID는 실제 config의 최종 게인, LQR은 config의 K/Bryson, PPO는 현재 PPO 모델을 사용.
기존 평가/모델/설정 파일은 수정하지 않습니다. PPO 재학습/재선정도 하지 않습니다.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
try:
    import controllers as C
    import metrics as M
    import sim as SIM
    from evaluate import evaluate_runs, summarize, load_eval_set
except ModuleNotFoundError as error:
    raise SystemExit("이 파일을 sim.py / metrics.py / controllers.py / evaluate.py가 있는 cp_eval 폴더에 넣으세요. 누락 모듈: " + str(error.name))

# 보고서 4.3절의 기준값 (절반·두 배) + PPO reward_xdot_100과 비교하기 위한 xdot_ref_100
LQR_CHANGES = [("F_ref_12.5", {"F":12.5}), ("F_ref_50", {"F":50.0}),
    ("theta_ref_15deg", {"theta_deg":15.0}), ("theta_ref_60deg", {"theta_deg":60.0}),
    ("thetadot_ref_1", {"theta_dot":1.0}), ("thetadot_ref_4", {"theta_dot":4.0}),
    ("xdot_ref_0.5", {"x_dot":0.5}), ("xdot_ref_2", {"x_dot":2.0}),
    ("xdot_ref_100", {"x_dot":100.0}), ("x_ref_1.2", {"x":1.2}), ("x_ref_4.8", {"x":4.8})]
PPO_CHANGES = [("reward_F_12.5", "_fmax12.5", "f_max",12.5),
    ("reward_F_50", "_fmax50", "f_max",50.0),
    ("reward_theta_15deg", "_thmax15", "theta_max_deg",15.0),
    ("reward_xdot_100", "_xdmax100", "x_dot_max",100.0)]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def clean(x):
    if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple,np.ndarray)): return [clean(v) for v in x]
    if isinstance(x,np.generic): return clean(x.item())
    if isinstance(x,float) and not np.isfinite(x): return None
    return x


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def absolute(base, path):
    p=Path(path).expanduser()
    return (p if p.is_absolute() else base/p).resolve()


def csv_save(path, rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader();writer.writerows(clean(rows))


def states_v4(split):
    """common_v4의 초기조건 생성 순서와 난수 호출 순서를 유지합니다."""
    rows=[]; rng=np.random.default_rng(2026 if split=="design" else 20261126)
    counts={5:4,10:4,15:4,20:8,25:16,30:32}
    for mag in [5,10,15,20,25,30]:
        for sign in [1,-1]:
            if split=="design": rows.append([0,0,np.deg2rad(sign*mag),0])
            n=counts[mag] if split=="design" else 50
            for i in range(n):
                source=np.random.default_rng([0,i]) if split=="val" else rng
                x,xd,thd=[source.uniform(-.6,.6) for _ in range(3)]
                if split=="val" and sign<0: x,xd,thd=-x,-xd,-thd
                rows.append([x,xd,np.deg2rad(sign*mag),thd])
    return np.asarray(rows,dtype=np.float64)


def protocol_config(cfg, args, base):
    cfg=copy.deepcopy(cfg)
    required=["settling_time","angle_rmse","control_effort"]
    if any(not cfg["metrics"].get(k) for k in required):
        raise ValueError("eval_config.json의 metrics에서 settling_time/angle_rmse/control_effort를 true로 설정하세요")
    if args.protocol=="cp-eval":
        if args.split!="val":
            raise ValueError("cp-eval 모드는 config의 eval_set을 그대로 사용하므로 --split은 val로 두세요")
        states=load_eval_set(cfg["eval_set"],str(base))
    else:
        s=cfg["sim"];c=cfg["criteria"]
        actual=[s["dt"],s["t_end"],s["f_max"],s["x_max"],c["upright_theta_deg"],c["upright_theta_dot"],c["settle_min_observe_s"]]
        if not np.allclose(actual,[.02,10,25,2.4,3,.2,2]):
            raise ValueError("현재 config가 앞서 사용한 v4 시간/한계/정착 기준과 다릅니다. config 자체를 평가하려면 --protocol cp-eval을 사용하세요")
        states=states_v4(args.split)
    return cfg,states


def evaluate_one(ctrl,plant,S,cfg,protocol):
    s=cfg["sim"];r=SIM.rollout(plant,ctrl,S,s["t_end"],s["f_max"],s["x_max"])
    df=evaluate_runs("sensitivity",r,cfg)
    # cp_eval의 RMSE/E를 그대로 사용. 성공 = 레일 이탈 없음 + 마지막 2초 직립(|θ|<=3°, |θ̇|<=0.2).
    # 보고서 5.1·4.2절과 같다. 카트 정지(|x_dot|<=0.05)는 성공 조건에 넣지 않는다.
    success=np.isfinite(df["settling_time_s"].to_numpy())
    if protocol=="v4":
        tail=r["t"]>=s["t_end"]-2-1e-9
        up=M.upright_mask(r["X"],3,.2)
        success=(r["fail_step"]<0)&np.all(up[:,tail],axis=1)
        df.loc[~success,"settling_time_s"]=np.nan
    summary=summarize(df,cfg)
    ts=df["settling_time_s"].to_numpy()
    n=len(df)
    out=dict(n=n,n_success=int(success.sum()),success_rate=float(success.mean()),
        fail_rail=int(df["rail_exit"].sum()),
        rmse_deg=float(summary["rmse_mean_deg"]),ts_success=float(summary["settling_mean_s"]),
        effort=float(summary["effort_mean_N2s"]),
        ts_fail_horizon=float(np.mean(np.where(success,ts,s["t_end"]))),
        saturation_pct=float(summary["sat_ratio_mean_pct"]),
        max_abs_x_max=float(np.nanmax(np.abs(r["X"][:,:,0]))))
    out["fail_not_upright"]=int((~success&(r["fail_step"]<0)).sum())
    # 카트 상태는 판정이 아닌 보조 지표로만 보고 (보고서 5.1절)
    tail=r["t"]>=s["t_end"]-2-1e-9
    with np.errstate(invalid="ignore"):
        out["cart_speed_last2s_max"]=float(np.nanmax(np.abs(r["X"][:,tail,1])))
        out["x_end_abs_mean"]=float(np.nanmean(np.abs(r["X"][:,-1,0])))
        out["x_end_abs_max"]=float(np.nanmax(np.abs(r["X"][:,-1,0])))
    return out,df,success


def load_spec(cfg, name, base, args):
    if name not in cfg["controllers"] or not cfg["controllers"][name].get("enabled",True):
        raise ValueError(f"config에 활성화된 {name} 제어기가 없습니다")
    spec=copy.deepcopy(cfg["controllers"][name])
    override={"PID":args.pid_json,"LQR":args.lqr_json}.get(name)
    if override: spec["file"]=str(absolute(base,override))
    if not spec.get("file") or not absolute(base,spec["file"]).is_file():
        raise FileNotFoundError(f"{name} 모델 파일을 찾지 못했습니다: {spec.get('file')}")
    print(f"{name}: {absolute(base,spec['file'])}",flush=True)
    return spec


def prepare_pid(cfg,plant,base,args):
    spec=load_spec(cfg,"PID",base,args)
    gains=C.parse_pid_gains(read_json(absolute(base,spec["file"])))
    if gains is None: raise ValueError("PID 파일에서 게인 6개를 찾지 못했습니다")
    gains={k:float(gains[k]) for k in C.GAIN_ORDER}
    combos=[("baseline",gains.copy())]
    if args.pid_profile in ("local","both"):
        for key,value in gains.items():
            if value:
                for factor in [.9,1.1]: combos.append((f"{key} x{factor:g}",dict(gains,**{key:value*factor})))
    if args.pid_profile in ("legacy","both"):
        for key,factors in [("Kp_theta",[.7,1.3]),("Kd_theta",[.5,2]),("Kd_x",[.5,2])]:
            for factor in factors: combos.append((f"{key} x{factor:g}",dict(gains,**{key:gains[key]*factor})))
        if gains["Ki_theta"]: combos.append(("Ki_theta = 0",dict(gains,Ki_theta=0.0)))
        combos.append(("remove_cart_feedback",dict(gains,Kp_x=0.0,Ki_x=0.0,Kd_x=0.0)))
    seen=set();cases=[]
    for name,g in combos:
        key=tuple(g[k] for k in C.GAIN_ORDER)
        if key in seen: continue
        seen.add(key)
        ctrl=C.PIDController(g,cfg["sim"]["dt"],spec.get("i_lim_theta",.5),spec.get("i_lim_x",1))
        cases.append((name,ctrl,{**g,"structure":"PD" if g["Ki_theta"]==g["Ki_x"]==0 else "PID"}))
    return cases,{"pid_file":str(absolute(base,spec["file"])),"sha256":sha(absolute(base,spec["file"]))}


def prepare_lqr(cfg,plant,base,args):
    spec=load_spec(cfg,"LQR",base,args);path=absolute(base,spec["file"]);data=read_json(path)
    ref=data.get("bryson_ref") or data.get("bryson") or spec.get("bryson_ref")
    if not ref: raise ValueError("LQR 설계 민감도에는 bryson_ref 또는 bryson 메타데이터가 필요합니다")
    ref=ref.copy()
    if "u" in ref: ref["F"]=ref.pop("u")
    baseline=C.load_controller("LQR",spec,cfg,plant,str(base))
    K,_,_=C.lqr_from_bryson(plant,ref,cfg["sim"]["dt"])
    if not np.allclose(baseline.K,K,rtol=2e-5,atol=1e-6):
        raise ValueError("현재 플랜트와 Bryson 설정으로 저장된 LQR K가 재현되지 않습니다")
    cases=[("baseline",baseline,{"bryson":json.dumps(ref),"K":json.dumps(baseline.K.tolist())})]
    for label,change in LQR_CHANGES:
        z=dict(ref,**change);K,_,_=C.lqr_from_bryson(plant,z,cfg["sim"]["dt"])
        cases.append((label,C.StateFeedback(K,spec.get("sign",-1)),{"bryson":json.dumps(z),"K":json.dumps(K.tolist())}))
    return cases,{"lqr_file":str(path),"sha256":sha(path)}


def prepare_ppo(cfg,plant,base,args):
    spec=load_spec(cfg,"PPO",base,args);baseline_path=absolute(base,spec["file"])
    stem="ppo_v5_upright"
    locations=[absolute(base,args.ppo_model_dir)] if args.ppo_model_dir else [base/"models",base.parent/"optimal_v5/models"]
    directory=None
    for folder in locations:
        required=[folder/(stem+tag+ext) for tag in [""]+[c[1] for c in PPO_CHANGES] for ext in [".zip",".json"]]
        if all(p.is_file() for p in required): directory=folder.resolve();break
    if directory is None:
        raise FileNotFoundError("PPO 보상 모델 5개와 JSON이 필요합니다. optimal_v5/models/ppo_v5_upright*.zip 및 *.json을 유지하거나 cp_eval/models로 복사하세요. 확인한 폴더: "+", ".join(map(str,locations)))
    original=directory/(stem+".zip")
    if sha(original)!=sha(baseline_path):
        raise ValueError("현재 cp_eval 기준 PPO와 보상 민감도 계열의 기준 PPO가 다릅니다. 다른 모델을 자동 대체하지 않습니다")
    base_meta=read_json(directory/(stem+".json"));base_reward=base_meta["reward"]
    cases=[];sources=[]
    for label,tag,parameter,value in [("baseline","",None,None)]+PPO_CHANGES:
        path=baseline_path if not tag else directory/(stem+tag+".zip")
        metadata_path=directory/(stem+tag+".json");metadata=read_json(metadata_path)
        expected=dict(base_reward,**({parameter:value} if parameter else {}))
        if metadata.get("reward")!=expected:
            raise ValueError(f"보상 조건과 모델 메타데이터가 일치하지 않습니다: {metadata_path}")
        for key in ["ppo_kw","train_theta_deg","hard_theta_deg","hard_frac","n_envs","evaluation_schema"]:
            if metadata.get(key)!=base_meta.get(key): raise ValueError(f"PPO 조건별 학습 설정이 다릅니다: {key}, {path}")
        backend=args.ppo_backend or spec.get("backend","numpy")
        controller=C.PPOPolicy(str(path),cfg["sim"]["f_max"],backend)
        details={"model_path":str(path),"reward":json.dumps(expected),"backend":backend,
                 "training_seed":metadata.get("best",{}).get("run"),
                 "selected_step":metadata.get("best",{}).get("selected_step"),
                 "training_selection_schema":metadata.get("evaluation_schema")}
        cases.append((label,controller,details))
        sources.append({"path":str(path),"sha256":sha(path),"metadata":str(metadata_path)})
        print(f"PPO reward case: {label} -> {path}",flush=True)
    return cases,sources


def plot(rows,path,title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,4,figsize=(16,max(4.5,.4*len(rows)+2)),sharey=True)
    for ax,key,label,scale in zip(axs,["rmse_deg","ts_success","effort","success_rate"],
        ["Angle RMSE [deg]","Ts [s], valid trials","Control effort [N^2 s]","Success / settled [%]"],[1,1,1,100]):
        vals=np.array([r[key]*scale for r in rows]);good=np.isfinite(vals);y=np.arange(len(rows))
        ax.barh(y[good],vals[good],color=["#777777" if i==0 else "#00798c" for i in y[good]])
        for yy in y[~good]: ax.text(.02,yy,"N/A",transform=ax.get_yaxis_transform(),va="center")
        if np.isfinite(vals[0]): ax.axvline(vals[0],ls="--",color="#999999",lw=1)
        ax.set_xlabel(label)
    axs[0].set_yticks(np.arange(len(rows)));axs[0].set_yticklabels([r["condition"] for r in rows],fontsize=9);axs[0].invert_yaxis()
    axs[-1].set_xlim(0,105);fig.suptitle(title)
    fig.text(.5,.015,"Ts is undefined for failed/unsettled trials. Interpret RMSE/E with the success rate.",ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.045,1,.96));fig.savefig(path,dpi=160,bbox_inches="tight");plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode",choices=["check","pid","lqr","ppo","all"])
    p.add_argument("--config",type=Path,default=Path("eval_config.json"))
    p.add_argument("--protocol",choices=["v4","cp-eval"],default="v4")
    p.add_argument("--split",choices=["val","test","design"],default="val")
    p.add_argument("--pid-json",type=Path);p.add_argument("--lqr-json",type=Path)
    p.add_argument("--pid-profile",choices=["local","legacy","both"],default="local")
    p.add_argument("--ppo-model-dir",type=Path);p.add_argument("--ppo-backend",choices=["numpy","sb3"])
    p.add_argument("--out-dir",type=Path);p.add_argument("--save-trials",action="store_true")
    args=p.parse_args();config_path=absolute(HERE,args.config);base=config_path.parent
    cfg,S=protocol_config(read_json(config_path),args,base)
    plant=SIM.CartPole(**cfg["plant"],dt=cfg["sim"]["dt"])
    modes=["pid","lqr","ppo"] if args.mode in ("all","check") else [args.mode]
    print(f"Config: {config_path}\nProtocol: {args.protocol}, {args.split}, N={len(S)}",flush=True)
    prepared={m:{"pid":prepare_pid,"lqr":prepare_lqr,"ppo":prepare_ppo}[m](cfg,plant,base,args) for m in modes}
    if args.mode=="check": print("All files loaded. No simulation or training was run.");return 0
    default_out=Path("results")/("sensitivity_v4" if args.protocol=="v4" else "sensitivity_cp_eval")
    if args.protocol=="v4": default_out=default_out/args.split
    out=absolute(base,args.out_dir or default_out)
    out.mkdir(parents=True,exist_ok=True)
    for mode in modes:
        cases,sources=prepared[mode];rows=[];angle_rows=[];trial_rows=[];first=None;reference=None
        for name,ctrl,detail in cases:
            summ,df,success=evaluate_one(ctrl,plant,S,cfg,args.protocol)
            if first is None: first=(df.copy(),success.copy());reference=summ
            common=first[1]&success
            row=dict(condition=name,protocol=args.protocol,**detail,**summ,
                common_success_n=int(common.sum()),
                ts_delta_common_success_s=float(np.mean(df.loc[common,"settling_time_s"].to_numpy()-first[0].loc[common,"settling_time_s"].to_numpy())) if common.any() else None)
            for key in ["rmse_deg","ts_success","effort"]:
                value=reference[key];row["delta_"+key+"_pct"]=100*(summ[key]/value-1) if np.isfinite(value) and value!=0 and np.isfinite(summ[key]) else None
            rows.append(row)
            for angle in sorted(set(abs(df["theta0_deg"]))):
                selected=df[np.isclose(abs(df["theta0_deg"]),angle)];stats=summarize(selected,cfg)
                angle_rows.append(dict(condition=name,theta0_abs_deg=float(angle),**stats))
            if args.save_trials:
                df=df.copy();df["condition"]=name;df["success"]=success;trial_rows+=df.to_dict("records")
            print(f"[{mode}] {name}: {summ['n_success']}/{summ['n']} RMSE={summ['rmse_deg']:.6f} Ts={summ['ts_success']:.6f} E={summ['effort']:.6f}",flush=True)
        csv_save(out/(mode+".csv"),rows);csv_save(out/(mode+"_by_angle.csv"),angle_rows)
        if trial_rows: csv_save(out/(mode+"_trials.csv"),trial_rows)
        plot(rows,out/(mode+".png"),f"{mode.upper()} sensitivity / {args.protocol}")
        meta=dict(protocol=args.protocol,split=args.split,n=len(S),
            initial_states_sha256=hashlib.sha256(S.astype("<f8").tobytes()).hexdigest(),
            config_path=str(config_path),config=cfg,inputs=sources,
            success_rule="no rail exit and last 2 s |theta|<=3 deg, |theta_dot|<=0.2 rad/s (no cart-stop condition)" if args.protocol=="v4" else "finite settling time (evaluate.py)",
            source_hashes={str(Path(m.__file__).resolve()):sha(m.__file__) for m in [C,M,SIM,sys.modules["evaluate"]]},
            sensitivity_script_sha256=sha(__file__),
            note="Saved selected PPO reward models, one model per condition. Differences include training seed and checkpoint selection effects; these are not seed means or newly trained models.")
        (out/(mode+"_metadata.json")).write_text(json.dumps(clean(meta),ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("Saved:",out,flush=True);return 0


if __name__=="__main__":
    try: raise SystemExit(main())
    except (FileNotFoundError,ValueError,KeyError,RuntimeError) as error:
        print("ERROR:",error,file=sys.stderr);raise SystemExit(2)
