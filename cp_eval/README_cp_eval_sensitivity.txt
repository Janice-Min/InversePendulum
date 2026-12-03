cp_eval 민감도 분석 실행 안내

1. 파일 배치

sensitivity_cp_eval.py 한 파일만 현재 InversePendulum/cp_eval/에 추가합니다.
아래 파일은 GitHub 저장소의 현재 위치에 그대로 둡니다.

  cp_eval/sim.py, metrics.py, controllers.py, evaluate.py, eval_config.json
  cp_eval/example/pid_gains.json
  cp_eval/example/lqr_bryson.json
  cp_eval/models/ppo_best.zip
  optimal_v5/models/ppo_v5_upright.zip, ppo_v5_upright.json
  optimal_v5/models/ppo_v5_upright_fmax12.5.zip, 동일 이름 .json
  optimal_v5/models/ppo_v5_upright_fmax50.zip, 동일 이름 .json
  optimal_v5/models/ppo_v5_upright_thmax15.zip, 동일 이름 .json
  optimal_v5/models/ppo_v5_upright_xdmax100.zip, 동일 이름 .json

optimal_v5는 cp_eval과 같은 InversePendulum 아래에 있는 형제 폴더입니다.
위 모델/JSON은 저장소에 이미 있습니다. 추가 학습은 필요하지 않습니다.
cp_eval만 따로 갖고 있다면 위 PPO 모델 5개와 JSON 5개를 저장소에서 받아
cp_eval/models/에 복사해도 됩니다. ppo_best.zip는 그대로 유지합니다.
또는 --ppo-model-dir로 모델 10개가 모인 폴더를 지정할 수 있습니다.

이전에 제공한 controller_sensitivity_v4.zip의 common_v4.py,
cartpole_common.py, ppo_policy_io.py, NPZ를 cp_eval에 옮기지 않아도 됩니다.
이번 스크립트는 cp_eval의 기존 로더/적분기/평가 함수를 재사용합니다.
기존 소스, 설정 JSON, 모델 파일은 수정하지 않습니다.

2. 실행 (Windows PowerShell, InversePendulum 폴더에서)

  cd cp_eval
  python sensitivity_cp_eval.py check
  python sensitivity_cp_eval.py all --protocol v4 --save-trials

check는 모든 입력과 모델을 읽어 확인합니다. 학습/시뮬레이션은 실행하지 않습니다.
기존 cp_eval을 실행하던 Python 환경을 사용하면 됩니다.
필수 패키지가 없다면: python -m pip install numpy scipy pandas matplotlib
기본 numpy 백엔드는 ZIP에서 정책을 읽으므로 torch/SB3/NPZ가 필요 없습니다.

제어기 하나만 실행하려면 all을 pid, lqr, ppo 중 하나로 바꿉니다.

  python sensitivity_cp_eval.py ppo --protocol v4 --save-trials

3. 평가 기준 선택

--protocol v4 (기본값)
  앞서 선택한 v4 평가 기준을 적용합니다.
  초기조건: v4 검증(val) 600개. 모든 조건에서 같은 초기조건을 사용합니다.
  10초, dt=0.02초, 실제 입력 제한 +/-25 N, 레일 +/-2.4 m.
  마지막 2초 동안 |theta|<=3deg, |theta_dot|<=0.2rad/s,
  |x_dot|<=0.05m/s이며 레일 이탈이 없어야 성공입니다.
  Ts는 성공 시행에서 각도/각속도 기준을 만족하고 종료까지 유지한 첫 시각입니다.
  RMSE는 초기 샘플을 제외한 각도 RMSE[deg], E는 sum(F^2*dt)[N^2 s]입니다.
  물리 파라미터/적분기는 eval_config.json 및 sim.py를 사용합니다.
  v4 시간/한계/정착 기준이 config와 다르면 오류를 표시합니다.
  --split design, --split test도 지원합니다. 기본은 --split val입니다.

--protocol cp-eval
  현재 eval_config.json의 eval_set과 evaluate.py의 평가 규칙을 그대로 사용합니다.
  예: python sensitivity_cp_eval.py all --protocol cp-eval --save-trials
  이 경우 각도/각속도 정착을 판정하며 카트 정지는 성공 조건에 추가하지 않습니다.
  현재 config의 무작위 초기조건도 v4 검증/테스트 집합과 다릅니다.
  기존 python evaluate.py의 수치와 직접 대조하려면 이 옵션을 사용하세요.

두 프로토콜은 초기조건과 성공 조건이 다릅니다. 결과를 한 표에서 섞지 마세요.
두 경우 모두 RMSE/Ts/E를 평가하며 누적 직립시간으로 순위를 매기지 않습니다.

4. 민감도 조건

PID: config가 가리키는 example/pid_gains.json을 기준으로 사용합니다.
현재 파일은 동일 가중치 (1,1,1)로 선정한 최종 게인입니다.
0이 아닌 4개 게인을 하나씩 0.9배/1.1배로 바꿔 기준 포함 9조건을 평가합니다.
Ki_theta=Ki_x=0이므로 이 기준 제어기는 PD 구조이며 0의 배수 조건은 생략합니다.
다른 PID를 평가할 때:
  python sensitivity_cp_eval.py pid --pid-json models/other_pid.json --out-dir results/sensitivity_other_pid
  경로는 eval_config.json이 있는 cp_eval 폴더 기준입니다.
  --pid-profile legacy: 기존 큰 배율 조건과 카트 피드백 제거
  --pid-profile both: 국소 변화와 기존 큰 배율 조건을 함께 평가

LQR: config의 example/lqr_bryson.json을 읽습니다.
  기준 포함 9조건: 힘 척도 12.5/50, 각도 척도 15/60deg,
  카트 속도 척도 0.5/2/100m/s, 위치 척도 1.2m.
  바뀐 Bryson 척도로 K를 다시 계산합니다. 실제 힘 제한은 +/-25 N으로 고정합니다.
  저장된 기준 K가 현재 플랜트/Bryson 값에서 재현되는지도 확인합니다.

PPO: 현재 ppo_best.zip는 optimal_v5/models/ppo_v5_upright.zip와
  내용이 같은 모델임을 확인했습니다. 코드에서도 SHA-256으로 검사합니다.
  기준 포함 5조건: 기준, 보상 힘 척도 12.5/50, 각도 척도 15deg,
  카트 속도 척도 100m/s에서 학습된 모델을 비교합니다.
  실제 작동 입력 제한은 모두 +/-25 N이며 보상 척도만 다른 학습 모델입니다.
  고정된 정책에 보상 숫자만 바꾸는 방식은 사용하지 않습니다.
  현재 PPO는 예전 optimal_v4/models/ppo_v4.zip와 다른 계열입니다.
  따라서 이전 v4 PPO 비교표의 수치를 그대로 재현하는 모델 비교는 아닙니다.
  모델들은 누적 직립시간 기준으로 이미 선정되어 있으며 이번에는 그 고정 정책을
  선택한 프로토콜의 RMSE/Ts/E로 다시 평가합니다. 이번 실행에서 재선정하지 않습니다.
  조건마다 선택된 시드/체크포인트가 달라 그 영향도 결과에 포함됩니다.
  이 결과는 보상 조건별 선택 모델의 비교이며 보상만의 순수 인과효과나 시드 평균은 아닙니다.

5. 결과

기본 결과 폴더 (자동 생성):
  v4: cp_eval/results/sensitivity_v4/val/
  cp-eval: cp_eval/results/sensitivity_cp_eval/
  --split test/design은 각각 sensitivity_v4/test/, sensitivity_v4/design/에 저장합니다.
  --out-dir는 지정한 경로에 직접 저장합니다. 같은 경로에서 재실행하면 결과를 갱신합니다.

각 제어기마다 pid/lqr/ppo 이름으로 다음 파일이 생성됩니다.
  .csv: 조건별 RMSE, Ts, E, 성공률, 포화율, 기준 대비 변화량
  _by_angle.csv: 초기각 절댓값별 요약
  _metadata.json: 실제 입력 경로/해시, config, 프로토콜, 초기조건 해시
  .png: RMSE/Ts/E/성공률 비교 그래프
  _trials.csv: 시행별 결과 (--save-trials를 준 경우)

Ts는 실패/미정착 시행에서 비워 둡니다. 성공 시행만 평균한 ts_success와
실패를 10초로 둔 보조 값 ts_fail_horizon을 구분합니다.
success_rate는 0~1의 비율입니다.
common_success_n 및 ts_delta_common_success_s는 기준/변형 모두 성공한
동일 시행만 짝지어 Ts 변화를 비교합니다.
RMSE/E는 모든 시행의 관측 구간을 사용하며 레일 이탈 시 이탈 시점까지 계산합니다.
실패가 늘어난 조건은 RMSE/E 또는 성공 시행 Ts가 작아져도 개선으로 단정하지 마세요.

6. 확인한 실행 결과

현재 GitHub 파일로 v4 23조건 및 cp-eval 23조건을 각각 실행해 CSV/PNG 생성을 확인했습니다.
각 조건은 600개 초기상태를 사용합니다.
v4 PID 기준: RMSE 1.956152412847 deg, Ts 0.643266666667 s,
E 59.532228053061 N^2 s, 성공 600/600으로 저장된 최종 게인의 검증 결과를 재현합니다.
두 프로토콜의 기본 PID/LQR/PPO 수치를 각 원본 평가 함수와 대조했고,
기존 코드/설정/모델의 내용이 바뀌지 않은 것도 확인했습니다.
