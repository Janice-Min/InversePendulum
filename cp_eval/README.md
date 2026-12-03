# Cart-Pole 제어기 성능 평가 코드

PID · LQR · PPO 제어기를 보고서 3장의 평가 기준으로 계산하고 θ, x, F 운동 그래프를 그린다.
제어기는 코드에 적지 않고 `eval_config.json` 에 지정한 **파일에서 불러온다.**

```
python evaluate.py                 # eval_config.json 사용
python evaluate.py my_config.json  # 다른 설정 파일
```
필요 패키지: numpy, scipy, pandas, matplotlib (PPO 는 torch 없이 실행됨)

## 파일 구성
| 파일 | 내용 |
|---|---|
| `eval_config.json` | 플랜트 파라미터, 제어기 파일 경로, 켤 지표, 평가 집합, 그래프 설정 |
| `evaluate.py` | 실행 진입점: 평가 → CSV 저장 → 그래프 |
| `sim.py` | 비선형 Cart-Pole(RK4, ZOH), 여러 초기 상태 동시 적분 |
| `controllers.py` | 제어기 파일 로더 (PID JSON, LQR JSON, SB3 PPO zip, 파이썬 모듈) |
| `metrics.py` | 정착 시간, 각도 RMSE, 과도응답, 입력 사용량, 잔류진동, 복원 성공 판정 |
| `example/` | 동작 확인용 예시 PID 게인과 LQR K (실제 값 아님) |

## 제어기 파일 지정 (`controllers`)
```json
"PID": {"type": "pid", "file": "models/pid_gains.json"},
"LQR": {"type": "lqr", "file": "models/lqr_bryson.json", "sign": -1.0},
"PPO": {"type": "ppo", "file": "models/ppo_best.zip", "backend": "numpy"}
```
- **pid**: `Kp_theta … Kd_x` 평면 키, `{"pid_theta": {"kp","ki","kd"}, "pid_x": {...}}` 중첩 형식,
  `{"g": [Kp_θ, Ki_θ, Kd_θ, Kp_x, Ki_x, Kd_x]}` 모두 읽는다(하위 키 안에 있어도 탐색).
  적분 제한은 `i_lim_theta`(0.5 rad·s), `i_lim_x`(1.0 m·s).
- **lqr**: `K`(4개, 순서 [x, ẋ, θ, θ̇]) 를 읽고 F = −K s 로 적용. 순서가 다르면 파일에 `state_order` 를 넣는다.
  K 가 없고 `bryson_ref` 만 있으면 Bryson 규칙 + DARE 로 계산한다. 선형화 폐루프가 불안정하면 부호 경고를 출력한다.
- **ppo**: Stable-Baselines3 PPO zip. `backend: "numpy"` 는 torch 없이 가중치를 직접 읽어 결정적 행동을 계산한다
  (MlpPolicy, 관측 [x, ẋ, sinθ, cosθ, θ̇], F = 25·clip(a, −1, 1)). torch 가 있으면 `"sb3"` 로 바꿔 교차 확인할 수 있다.
  VecNormalize 로 학습한 모델은 지원하지 않는다.
- **python**: 레포의 제어기 파일을 그대로 쓴다. `reset()` 과 `act(state) -> F` 를 가진 객체를 돌려주는 함수를 지정한다.
  ```json
  "PID": {"type": "python", "file": "../cartpole_pid.py", "factory": "build_controller", "sys_path": [".."]}
  ```
- 파일이 없으면 그 제어기는 건너뛴다. `"enabled": false` 로 끌 수도 있다.

## 지표 켜고 끄기 (`metrics`)
`settling_time`, `angle_rmse`, `transient`, `control_effort`, `residual_oscillation`, `max_initial_angle`
중 제외할 항목을 `false` 로 바꾸면 계산·출력에서 빠진다. 임계값은 `criteria` 에서 바꾼다.

## 평가 조건
- 플랜트(`plant`): **레포 cartpole_common.py 의 PHYS 와 같은 값으로 맞춰야 한다.** 기본값은 예전 버전 값이다.
- 평가 집합(`eval_set`): `file` 에 테스트 집합(CSV: x, x_dot, theta_deg, theta_dot / NPY: N×4 rad)을 주면 그대로 쓰고,
  비워 두면 ±5°…±30° × 50개(나머지 상태 ±0.6 균일분포, seed 고정) = 600개를 생성한다.
- 레일(|x| > 2.4 m)을 벗어나면 그 시점까지만 기록한다. 각도 넘어짐으로는 종료하지 않는다.

## 출력 (`results/`)
| 파일 | 내용 |
|---|---|
| `per_run.csv` | 초기 상태별 모든 지표 (제어기 간 대응 비교용) |
| `summary.csv` | 제어기별 요약 (평균·표준편차·최댓값, 정착 달성률, 레일 이탈 수, 잔류진동 분류 수, 최대 초기각) |
| `summary_by_angle.csv` | 제어기 × 초기각별 요약 |
| `max_angle_detail.csv`, `max_angle_summary.csv` | 최대 복원 가능 초기각 (기준 초기 상태 1° 탐색, 무작위 50개 성공률·Wilson 95% CI) |
| `timeseries_<제어기>.csv` | 그래프에 쓴 θ, x, F 시계열 |
| `figures/motion_<제어기>.png` | 제어기별 θ, x, F 응답 (초기각별) |
| `figures/compare_<각도>deg.png` | 같은 초기각에서 제어기 비교 |
| `figures/max_angle_success_rate.png` | 초기각별 복원 성공률 |
