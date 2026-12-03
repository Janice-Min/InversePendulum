"""제어기를 파일에서 불러오는 로더.

지원 형식 (eval_config.json 의 controllers 항목)
  type = "pid"    : PID 게인 JSON 파일
  type = "lqr"    : K 가 저장된 JSON 파일 (K 가 없으면 Bryson 기준값으로 계산)
  type = "ppo"    : Stable-Baselines3 PPO 모델 zip (torch 없이 numpy 로도 실행 가능)
  type = "python" : 레포의 제어기 파이썬 파일을 import 해서 build_controller() 등으로 생성
모든 제어기는 reset(N) 과 act(S, alive) -> F (N,) 를 제공한다. S 는 (N,4) 배치 상태.
"""
import copy
import importlib.util
import io
import json
import os
import pickle
import re
import sys
import zipfile
from collections import OrderedDict

import numpy as np
from scipy.linalg import expm, solve_discrete_are


# ------------------------------------------------------------------ PID
GAIN_ORDER = ["Kp_theta", "Ki_theta", "Kd_theta", "Kp_x", "Ki_x", "Kd_x"]   # 보고서의 g 벡터 순서


class PIDController:
    """F = Kp_th*th + Ki_th*I_th + Kd_th*th_dot + Kp_x*x + Ki_x*I_x + Kd_x*x_dot
    I_th,k = clip(I_th,k-1 + th_k*dt, ±i_lim_theta),  I_x,k = clip(I_x,k-1 + x_k*dt, ±i_lim_x)"""

    def __init__(self, gains, dt, i_lim_theta=0.5, i_lim_x=1.0):
        self.g = {k: float(gains[k]) for k in GAIN_ORDER}
        self.dt, self.li_th, self.li_x = dt, i_lim_theta, i_lim_x

    def reset(self, N):
        self.I_th = np.zeros(N)
        self.I_x = np.zeros(N)

    def act(self, S, alive=None):
        x, xd, th, thd = S.T
        g = self.g
        self.I_th = np.clip(self.I_th + th * self.dt, -self.li_th, self.li_th)
        self.I_x = np.clip(self.I_x + x * self.dt, -self.li_x, self.li_x)
        return (g["Kp_theta"] * th + g["Ki_theta"] * self.I_th + g["Kd_theta"] * thd
                + g["Kp_x"] * x + g["Ki_x"] * self.I_x + g["Kd_x"] * xd)

    def describe(self):
        return ", ".join(f"{k}={v:g}" for k, v in self.g.items())


def _norm(key):
    return re.sub(r"[^a-z0-9θ]", "", str(key).lower())


_TH = ["theta", "th", "angle", "ang", "t", "θ", "pendulum", "pole"]
_X = ["x", "pos", "position", "cart"]


def _gain_from_flat(d, term, sides):
    keys = {_norm(k): v for k, v in d.items()}
    for s in sides:
        for cand in (f"k{term}{s}", f"{s}k{term}", f"{term}{s}", f"k{term}_{s}"):
            if _norm(cand) in keys:
                return keys[_norm(cand)]
    return None


def _gains_from_nested(d, sides):
    for k, v in d.items():
        if isinstance(v, dict) and _norm(k) in {_norm(s) for s in sides} | {_norm("pid_" + s) for s in sides}:
            sub = {_norm(kk): vv for kk, vv in v.items()}
            out = {}
            for term in "pid":
                for cand in (f"k{term}", term):
                    if cand in sub:
                        out[term] = sub[cand]
                        break
            if len(out) == 3:
                return out
    return None


def parse_pid_gains(obj):
    """여러 저장 형식을 허용한다.
    1) {"Kp_theta":..,"Ki_theta":..,"Kd_theta":..,"Kp_x":..,"Ki_x":..,"Kd_x":..}  (kp_th, theta_kp 등 표기 허용)
    2) {"theta": {"kp","ki","kd"}, "x": {"kp","ki","kd"}}  (pid_theta / PID_X 등 허용)
    3) {"g": [Kp_th, Ki_th, Kd_th, Kp_x, Ki_x, Kd_x]}  또는 6개 숫자 리스트
    위 형식이 "gains", "best", "params" 같은 하위 키 안에 있어도 찾는다."""
    if isinstance(obj, (list, tuple)) and len(obj) == 6 and all(isinstance(v, (int, float)) for v in obj):
        return dict(zip(GAIN_ORDER, obj))
    if not isinstance(obj, dict):
        return None
    for k in ("g", "gains_vector", "gain_vector"):
        if k in obj and isinstance(obj[k], (list, tuple)) and len(obj[k]) == 6:
            return dict(zip(GAIN_ORDER, obj[k]))
    th = _gains_from_nested(obj, _TH)
    xx = _gains_from_nested(obj, _X)
    if th and xx:
        return {"Kp_theta": th["p"], "Ki_theta": th["i"], "Kd_theta": th["d"],
                "Kp_x": xx["p"], "Ki_x": xx["i"], "Kd_x": xx["d"]}
    flat = {}
    for name in GAIN_ORDER:
        term = name[1]                       # p / i / d
        sides = _TH if name.endswith("theta") else _X
        v = _gain_from_flat(obj, term, sides)
        if v is None:
            break
        flat[name] = v
    if len(flat) == 6:
        return flat
    for v in obj.values():                  # 하위 dict/list 재귀 탐색
        if isinstance(v, (dict, list)):
            r = parse_pid_gains(v)
            if r:
                return r
    return None


def load_pid(spec, cfg):
    with open(spec["file"], encoding="utf-8") as f:
        raw = json.load(f)
    gains = parse_pid_gains(raw)
    if gains is None:
        raise ValueError(f"{spec['file']} 에서 PID 게인 6개를 찾지 못했습니다. 최상위 키: {list(raw)[:20]}\n"
                         "형식 예: {\"Kp_theta\":..,\"Ki_theta\":..,\"Kd_theta\":..,\"Kp_x\":..,\"Ki_x\":..,\"Kd_x\":..}")
    return PIDController(gains, cfg["sim"]["dt"],
                         spec.get("i_lim_theta", 0.5), spec.get("i_lim_x", 1.0))


# ------------------------------------------------------------------ LQR
class StateFeedback:
    """F = sign * K s  (기본 sign = -1, 즉 F = -K s)"""

    def __init__(self, K, sign=-1.0):
        self.K = np.asarray(K, dtype=float).reshape(4)
        self.sign = float(sign)

    def reset(self, N):
        pass

    def act(self, S, alive=None):
        return self.sign * (S @ self.K)

    def describe(self):
        return "K=[" + ", ".join(f"{k:.4g}" for k in self.K) + "]"


def lqr_from_bryson(plant, ref, dt):
    """Bryson 규칙: Q_ii = 1/ref_i^2, R = 1/F_ref^2. ZOH 이산화 후 DARE 로 K 계산."""
    A, B = plant.linearize()
    Mx = np.zeros((5, 5)); Mx[:4, :4] = A; Mx[:4, 4:] = B
    E = expm(Mx * dt)
    Ad, Bd = E[:4, :4], E[:4, 4:]
    q = [ref["x"], ref["x_dot"], np.deg2rad(ref["theta_deg"]), ref["theta_dot"]]
    Q = np.diag([1.0 / v ** 2 for v in q])
    R = np.array([[1.0 / ref["F"] ** 2]])
    P = solve_discrete_are(Ad, Bd, Q, R)
    K = np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad)
    return K.reshape(4), Ad, Bd


def _find_K(obj):
    if isinstance(obj, dict):
        for k in ("K", "k", "K_lqr", "lqr_K", "gain", "K_d"):
            if k in obj:
                arr = np.asarray(obj[k], dtype=float).reshape(-1)
                if arr.size == 4:
                    return arr
        for v in obj.values():
            r = _find_K(v)
            if r is not None:
                return r
    return None


def load_lqr(spec, cfg, plant):
    K, raw = None, {}
    if spec.get("file"):
        with open(spec["file"], encoding="utf-8") as f:
            raw = json.load(f)
        K = _find_K(raw)
        order = raw.get("state_order") if isinstance(raw, dict) else None
        if K is not None and order:                  # 저장 순서가 다르면 [x, x_dot, theta, theta_dot] 로 맞춤
            idx = {"x": 0, "x_dot": 1, "theta": 2, "theta_dot": 3}
            K2 = np.zeros(4)
            for i, name in enumerate(order):
                K2[idx[name]] = K[i]
            K = K2
    if K is None:
        ref = (raw.get("bryson_ref") if isinstance(raw, dict) else None) or spec.get("bryson_ref")
        if ref is None:
            raise ValueError("LQR: 파일에 K 가 없고 bryson_ref 도 없습니다.")
        K, _, _ = lqr_from_bryson(plant, ref, cfg["sim"]["dt"])
    ctrl = StateFeedback(K, spec.get("sign", -1.0))
    _check_linear_stability(ctrl, plant, cfg["sim"]["dt"])
    return ctrl


def _check_linear_stability(ctrl, plant, dt):
    """부호 규약 실수를 잡기 위한 점검: 선형화 모델에서 폐루프가 불안정하면 경고"""
    A, B = plant.linearize()
    Mx = np.zeros((5, 5)); Mx[:4, :4] = A; Mx[:4, 4:] = B
    E = expm(Mx * dt)
    Ad, Bd = E[:4, :4], E[:4, 4:]
    rho = max(abs(np.linalg.eigvals(Ad + ctrl.sign * Bd @ ctrl.K.reshape(1, 4))))
    if rho >= 1.0:
        rho_flip = max(abs(np.linalg.eigvals(Ad - ctrl.sign * Bd @ ctrl.K.reshape(1, 4))))
        print(f"  [경고] 선형화 폐루프가 불안정합니다(최대 |고유값|={rho:.3f}). "
              f"부호를 반대로 하면 {rho_flip:.3f} 입니다. controllers.LQR.sign 을 확인하세요.")


# ------------------------------------------------------------------ PPO
class _TorchFreeUnpickler(pickle.Unpickler):
    """torch.save 로 저장된 state_dict 를 torch 없이 읽기 위한 최소 구현"""
    _DT = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16,
           "LongStorage": np.int64, "IntStorage": np.int32, "ShortStorage": np.int16,
           "CharStorage": np.int8, "ByteStorage": np.uint8, "BoolStorage": np.bool_}

    def __init__(self, f, zf, prefix):
        super().__init__(f)
        self.zf, self.prefix = zf, prefix

    def find_class(self, module, name):
        if module == "collections" and name == "OrderedDict":
            return OrderedDict
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return self._rebuild_tensor
        if module == "torch._utils" and name == "_rebuild_parameter":
            return lambda data, requires_grad, hooks, *a: data
        if module == "torch" and name in self._DT:
            return self._DT[name]
        if module == "torch" and name == "Size":
            return tuple
        raise pickle.UnpicklingError(f"지원하지 않는 객체: {module}.{name}")

    def persistent_load(self, pid):
        _, dtype, key, _loc, numel = pid
        buf = self.zf.read(f"{self.prefix}/data/{key}")
        return np.frombuffer(buf, dtype=dtype, count=numel)

    @staticmethod
    def _rebuild_tensor(storage, offset, size, stride, *args):
        if len(size) == 0:
            return np.array(storage[offset])
        it = storage.itemsize
        return np.lib.stride_tricks.as_strided(storage[offset:], shape=tuple(size),
                                               strides=tuple(s * it for s in stride)).copy()


def _read_sb3_zip(path):
    with zipfile.ZipFile(path) as outer:
        data = json.loads(outer.read("data").decode("utf-8"))
        inner = zipfile.ZipFile(io.BytesIO(outer.read("policy.pth")))
    pkl = [n for n in inner.namelist() if n.endswith("data.pkl")][0]
    prefix = pkl[: -len("/data.pkl")]
    sd = _TorchFreeUnpickler(io.BytesIO(inner.read(pkl)), inner, prefix).load()
    return data, sd


_ACTS = {"tanh": np.tanh, "relu": lambda z: np.maximum(z, 0.0),
         "elu": lambda z: np.where(z > 0, z, np.expm1(z)),
         "leakyrelu": lambda z: np.where(z > 0, z, 0.01 * z)}


class PPOPolicy:
    """SB3 PPO(MlpPolicy) 의 결정적 행동: a = action_net(policy_net(obs)), F = f_max*clip(a,-1,1)"""

    def __init__(self, path, f_max, backend="numpy"):
        self.f_max, self.backend, self.path = f_max, backend, path
        if backend == "sb3":
            from stable_baselines3 import PPO
            self.model = PPO.load(path, device="cpu")
            return
        data, sd = _read_sb3_zip(path)
        pk = json.dumps(data.get("policy_kwargs", {})).lower()
        act = "tanh"
        for name in ("leakyrelu", "relu", "elu", "tanh"):
            if f"activation.{name}" in pk or f"'{name}'" in pk:
                act = name
                break
        self.act_fn = _ACTS[act]
        idx = sorted({int(m.group(1)) for k in sd
                      for m in [re.match(r"mlp_extractor\.policy_net\.(\d+)\.weight", k)] if m})
        self.layers = [(sd[f"mlp_extractor.policy_net.{i}.weight"].astype(np.float64),
                        sd[f"mlp_extractor.policy_net.{i}.bias"].astype(np.float64)) for i in idx]
        self.W_out = sd["action_net.weight"].astype(np.float64)
        self.b_out = sd["action_net.bias"].astype(np.float64)
        self.arch = f"{self.layers[0][0].shape[1]}→" + "→".join(str(W.shape[0]) for W, _ in self.layers) \
                    + f"→{self.W_out.shape[0]} ({act})"

    @staticmethod
    def obs(S):
        x, xd, th, thd = S.T
        return np.stack([x, xd, np.sin(th), np.cos(th), thd], axis=1).astype(np.float32)

    def reset(self, N):
        pass

    def act(self, S, alive=None):
        o = self.obs(S)
        if self.backend == "sb3":
            a, _ = self.model.predict(o, deterministic=True)
        else:
            h = o.astype(np.float64)
            for W, b in self.layers:
                h = self.act_fn(h @ W.T + b)
            a = h @ self.W_out.T + self.b_out
        return self.f_max * np.clip(np.asarray(a).reshape(-1), -1.0, 1.0)

    def describe(self):
        return f"{os.path.basename(self.path)} [{self.backend}]" + \
               (f" {self.arch}" if self.backend != "sb3" else "")


# ------------------------------------------------------------------ 사용자 파이썬 파일
class PythonController:
    """레포의 제어기 파일을 그대로 사용한다. 객체는 reset() 과 act(state)->F 를 가져야 한다.
    state 는 np.array([x, x_dot, theta(rad), theta_dot]). 상태 N개마다 객체를 하나씩 복제한다."""

    def __init__(self, spec, base_dir):
        path = os.path.abspath(os.path.join(base_dir, spec["file"]))
        for p in spec.get("sys_path", []) + [os.path.dirname(path)]:
            p = os.path.abspath(os.path.join(base_dir, p))
            if p not in sys.path:
                sys.path.insert(0, p)
        mod_name = os.path.splitext(os.path.basename(path))[0]
        s = importlib.util.spec_from_file_location(mod_name, path)
        mod = importlib.util.module_from_spec(s)
        sys.modules[mod_name] = mod
        s.loader.exec_module(mod)
        factory = getattr(mod, spec.get("factory", "build_controller"))
        self.proto = factory(*spec.get("args", []), **spec.get("kwargs", {}))
        self.name = f"{os.path.basename(path)}:{spec.get('factory', 'build_controller')}"

    def reset(self, N):
        self.objs = [copy.deepcopy(self.proto) for _ in range(N)]
        for o in self.objs:
            if hasattr(o, "reset"):
                o.reset()

    def act(self, S, alive=None):
        F = np.zeros(len(S))
        for i, o in enumerate(self.objs):
            if alive is None or alive[i]:
                F[i] = float(np.asarray(o.act(S[i].copy())).reshape(-1)[0])
        return F

    def describe(self):
        return self.name


# ------------------------------------------------------------------ 진입점
def load_controller(name, spec, cfg, plant, base_dir):
    spec = dict(spec)
    if spec.get("file") and spec["type"] != "python":
        spec["file"] = os.path.join(base_dir, spec["file"])
    t = spec["type"].lower()
    f_max = cfg["sim"]["f_max"]
    if t == "pid":
        return load_pid(spec, cfg)
    if t == "lqr":
        return load_lqr(spec, cfg, plant)
    if t == "ppo":
        return PPOPolicy(spec["file"], f_max, spec.get("backend", "numpy"))
    if t == "python":
        return PythonController(spec, base_dir)
    raise ValueError(f"{name}: 알 수 없는 type '{spec['type']}'")
