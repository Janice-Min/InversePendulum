"""비선형 Cart-Pole 시뮬레이터 (배치 RK4) 와 공통 롤아웃.

상태 s = [x, x_dot, theta, theta_dot]   (theta = 0 이 직립, 단위 rad)
운동방정식은 레포의 cartpole_common.CartPoleSim 과 같은 라그랑주 형태이며,
여러 초기 상태(N개)를 한 번에 적분한다.
"""
import numpy as np


def wrap_angle(th):
    return (th + np.pi) % (2.0 * np.pi) - np.pi


class CartPole:
    def __init__(self, M, m, l, g=9.81, pole_model="point",
                 b_cart=0.0, b_pivot=0.0, dt=0.02, substeps=1, **_ignored):
        self.M, self.m, self.g = float(M), float(m), float(g)
        self.b_cart, self.b_pivot = float(b_cart), float(b_pivot)
        self.dt, self.substeps = float(dt), int(substeps)
        if pole_model == "point":          # 끝단 질점
            self.lc, self.I = float(l), 0.0
        elif pole_model == "rod":          # 균일 막대
            self.lc, self.I = float(l) / 2.0, float(m) * float(l) ** 2 / 12.0
        else:
            raise ValueError("pole_model 은 'point' 또는 'rod'")

    def deriv(self, S, F):
        """S: (N,4), F: (N,) -> dS/dt (N,4)"""
        x, xd, th, thd = S.T
        M, m, g, lc, I = self.M, self.m, self.g, self.lc, self.I
        c, sn = np.cos(th), np.sin(th)
        a11, a12, a22 = M + m, m * lc * c, I + m * lc ** 2
        r1 = F - self.b_cart * xd + m * lc * thd ** 2 * sn
        r2 = m * g * lc * sn - self.b_pivot * thd
        det = a11 * a22 - a12 ** 2
        xdd = (a22 * r1 - a12 * r2) / det
        thdd = (a11 * r2 - a12 * r1) / det
        return np.stack([xd, xdd, thd, thdd], axis=1)

    def step(self, S, F):
        """제어주기 dt 동안 F 를 유지(ZOH)하며 RK4 적분"""
        h = self.dt / self.substeps
        S = S.copy()
        for _ in range(self.substeps):
            k1 = self.deriv(S, F)
            k2 = self.deriv(S + 0.5 * h * k1, F)
            k3 = self.deriv(S + 0.5 * h * k2, F)
            k4 = self.deriv(S + h * k3, F)
            S = S + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        S[:, 2] = wrap_angle(S[:, 2])
        return S

    def linearize(self, eps=1e-6):
        """직립점에서 중앙차분으로 연속시간 A, B 계산"""
        A = np.zeros((4, 4))
        for j in range(4):
            d = np.zeros((1, 4)); d[0, j] = eps
            A[:, j] = (self.deriv(d, np.zeros(1)) - self.deriv(-d, np.zeros(1)))[0] / (2 * eps)
        B = ((self.deriv(np.zeros((1, 4)), np.array([eps]))
              - self.deriv(np.zeros((1, 4)), np.array([-eps])))[0] / (2 * eps)).reshape(4, 1)
        return A, B


def rollout(plant, controller, S0, t_end, f_max, x_max):
    """N개 초기 상태를 동시에 시뮬레이션한다.

    레일(|x| > x_max)을 벗어나면 그 시점까지만 기록하고 이후 값은 NaN 으로 둔다.
    반환: t (n+1,), X (N,n+1,4), F (N,n), fail_step (N,)  [-1 = 이탈 없음]
    """
    S0 = np.atleast_2d(np.asarray(S0, dtype=float))
    N = S0.shape[0]
    n = int(round(t_end / plant.dt))
    X = np.full((N, n + 1, 4), np.nan)
    Fh = np.full((N, n), np.nan)
    S = S0.copy()
    X[:, 0] = S
    alive = np.ones(N, dtype=bool)
    fail_step = np.full(N, -1, dtype=int)
    controller.reset(N)
    for k in range(n):
        F = np.asarray(controller.act(S, alive), dtype=float).reshape(N)
        F = np.clip(np.nan_to_num(F), -f_max, f_max)       # 입력 포화
        F[~alive] = 0.0
        Fh[alive, k] = F[alive]
        S_next = plant.step(S, F)
        S_next[~alive] = S[~alive]                          # 이탈한 시행은 고정
        X[alive, k + 1] = S_next[alive]
        out = alive & (np.abs(S_next[:, 0]) > x_max)
        fail_step[out] = k + 1
        alive &= ~out
        S = S_next
    t = np.arange(n + 1) * plant.dt
    return dict(t=t, X=X, F=Fh, fail_step=fail_step)
