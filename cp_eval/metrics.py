"""보고서 3장의 성능 평가 지표.

입력은 sim.rollout() 결과(배치)이며, 각도 지표의 단위는 deg 이다.
레일 이탈 시행은 이탈 시점까지의 데이터만 사용한다(이후 값은 NaN).
"""
import numpy as np

DEG = 180.0 / np.pi


def upright_mask(X, th_tol_deg, thd_tol):
    """직립 상태: |theta| <= th_tol 그리고 |theta_dot| <= thd_tol"""
    th, thd = X[..., 2], X[..., 3]
    with np.errstate(invalid="ignore"):
        return (np.abs(th) * DEG <= th_tol_deg) & (np.abs(thd) <= thd_tol)


def settling_time(r, c):
    """3.2 정착 시간: 직립 상태가 종료까지 끊김 없이 유지되기 시작하는 가장 이른 시각.
    T - T_s >= min_observe 이고 레일 이탈이 없을 때만 유효, 아니면 NaN(미관측)."""
    t, X, fail = r["t"], r["X"], r["fail_step"]
    up = upright_mask(X, c["upright_theta_deg"], c["upright_theta_dot"])
    T = t[-1]
    out = np.full(len(X), np.nan)
    for i in range(len(X)):
        if fail[i] >= 0 or not up[i, -1]:
            continue
        bad = np.where(~up[i])[0]
        k0 = 0 if bad.size == 0 else bad[-1] + 1
        if T - t[k0] >= c["settle_min_observe_s"] - 1e-9:
            out[i] = t[k0]
    return out


def angle_rmse(r):
    """3.3 각도 RMSE [deg]: 초기 상태를 제외한 관측 스텝(이탈 시 이탈 시점까지)"""
    th = r["X"][:, 1:, 2] * DEG
    return np.sqrt(np.nanmean(th ** 2, axis=1))


def transient(r):
    """3.4 Peak Angle, 추가 증가량, Overshoot [deg]"""
    th = r["X"][:, :, 2] * DEG
    th0 = th[:, 0]
    peak = np.nanmax(np.abs(th), axis=1)
    d_peak = np.maximum(0.0, peak - np.abs(th0))
    with np.errstate(invalid="ignore"):
        os_ = np.nanmax(np.maximum(0.0, -np.sign(th0)[:, None] * th), axis=1)
    os_[th0 == 0] = np.nan
    return peak, d_peak, os_


def control_effort(r, f_max, sat_ratio=0.99):
    """3.5 E = ∫F² dt [N²·s] (ZOH 이므로 ΣF_k² Δt), 포화 비율 R_sat [%]"""
    F = r["F"]
    dt = r["t"][1] - r["t"][0]
    E = np.nansum(F ** 2, axis=1) * dt
    n_obs = np.sum(~np.isnan(F), axis=1)
    with np.errstate(invalid="ignore"):
        n_sat = np.nansum(np.abs(F) >= sat_ratio * f_max, axis=1)
    return E, 100.0 * n_sat / np.maximum(n_obs, 1)


def _zero_crossings(y, eps):
    """데드밴드 eps 를 둔 영점 교차 횟수"""
    s = np.sign(np.where(np.abs(y) > eps, y, 0.0))
    s = s[s != 0]
    return int(np.sum(s[1:] != s[:-1])) if s.size > 1 else 0


def residual_oscillation(r, c):
    """3.6 잔류진동: 마지막 window_s 초 동안 직립 조건을 모두 만족하고 이탈이 없는 시행만 평가."""
    t, X, fail = r["t"], r["X"], r["fail_step"]
    T = t[-1]
    w = t >= T - c["residual_window_s"] - 1e-9
    half = t >= T - c["residual_window_s"] / 2.0 - 1e-9
    w1, w2 = w & ~half, half
    up = upright_mask(X, c["upright_theta_deg"], c["upright_theta_dot"])
    TW = c["residual_window_s"]
    N = len(X)
    res = {k: np.full(N, np.nan) for k in
           ("A_pp_deg", "e_ss_deg", "osc_rms_deg", "D_osc", "f_osc_hz")}
    res["osc_class"] = np.array(["미평가"] * N, dtype=object)
    for i in range(N):
        if fail[i] >= 0 or not np.all(up[i, w]):
            continue
        th = X[i, w, 2] * DEG
        res["A_pp_deg"][i] = th.max() - th.min()
        res["e_ss_deg"][i] = abs(th.mean())
        res["osc_rms_deg"][i] = th.std()
        y = th - th.mean()
        eps = c["osc_deadband_deg"]
        nzc = _zero_crossings(y, eps)
        res["f_osc_hz"][i] = nzc / (2.0 * TW)
        th1, th2 = X[i, w1, 2] * DEG, X[i, w2, 2] * DEG
        A1, A2 = th1.max() - th1.min(), th2.max() - th2.min()
        m = th.mean()
        if (A1 > eps and _zero_crossings(th1 - m, eps) >= c["osc_min_crossings"]
                and _zero_crossings(th2 - m, eps) >= c["osc_min_crossings"]):
            res["D_osc"][i] = A2 / A1
        a_thr = c["osc_amp_threshold_deg"]
        if res["A_pp_deg"][i] <= a_thr:
            res["osc_class"][i] = "허용 범위"
        elif np.isnan(res["D_osc"][i]):
            res["osc_class"][i] = "분류 유보"
        elif res["D_osc"][i] < c["osc_decay_ratio"]:
            res["osc_class"][i] = "감쇠 진동"
        elif res["D_osc"][i] <= c["osc_grow_ratio"]:
            res["osc_class"][i] = "지속 진동"
        else:
            res["osc_class"][i] = "증가 진동"
    return res


def recovered(r, c):
    """3.7 복원 성공: 레일 이탈 없음 + 마지막 window_s 초 동안 직립 상태 유지"""
    t = r["t"]
    w = t >= t[-1] - c["recover_window_s"] - 1e-9
    up = upright_mask(r["X"], c["upright_theta_deg"], c["upright_theta_dot"])
    return (r["fail_step"] < 0) & np.all(up[:, w], axis=1)


def wilson_ci(k, n, z=1.96):
    """이항비율의 Wilson 95% 신뢰구간"""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z ** 2 / n
    mid = (p + z ** 2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return mid - half, mid + half


def continuous_max(angles, ok):
    """작은 각도부터 연속으로 성공한 최대 각도 (첫 각도부터 실패면 0)"""
    best = 0.0
    for a, s in zip(angles, ok):
        if not s:
            break
        best = a
    return best
