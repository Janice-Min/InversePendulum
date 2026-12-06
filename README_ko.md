# InversePendulum 이전 실험 정리 패치

GitHub `Janice-Min/InversePendulum`의 최종 실험 폴더를 `cp_eval/`로 정리한 변경안입니다.
기준 커밋: `8e528037f207fef189f8b02cbf424029425f272e` (확인한 main).
원격 저장소에는 쓰기 권한·인증 문제로 반영하지 못했습니다.

## 변경 내용

| 처리 | 경로 |
|---|---|
| 최종 실험으로 유지 | `cp_eval/` 전체 |
| `old/`로 이동 | `optimal_v2/`, `optimal_v3/`, `optimal_v4/`, `optimal_v5/` |
| `old/`로 이동 | 루트 `models/`, `results/` |
| `old/`로 이동 | `cartpole_common.py`, `cartpole_pid.py`, `cartpole_lqr.py`, `cartpole_ppo.py` |
| `old/`로 이동 | `simulator.py`, `evaluate_metrics.py`, `angle_compare.py`, `angle_sweep.py` |
| `old/`로 이동 | 기존 `README.md`, `lqr_1130.pdf` |
| 루트에 유지 | `.gitignore`, 최종 실험 안내로 새로 쓴 `README.md` |
| 필요한 모델 복사 | `optimal_v5/models/ppo_v5_upright` 및 네 가지 변형의 ZIP·JSON 10개 → `cp_eval/models/` |

`optimal_v5/`를 바로 옮기면 기존 PPO 민감도 분석이 모델을 찾지 못합니다.
필요 모델을 `cp_eval/models/`에 함께 보관하고 기본 로더도 그 폴더만 읽도록 정리했습니다.
원본 모델과 학습 기록은 `old/optimal_v5/`에 그대로 남깁니다.
`cp_eval/example/`의 게인과 `cp_eval/results/sensitivity_v4/`의 결과도 최종 실험에 사용하므로 유지합니다.
기존 모델·게인·결과·초기조건의 파일 내용과 평가 계산식은 보존했습니다.

## 적용 방법 (Windows PowerShell)

1. ZIP을 풀고 `InversePendulum_archive_cleanup.patch`의 위치를 확인합니다.
2. PowerShell에서 본인의 `InversePendulum` 저장소로 이동해 `git status`로 현재 변경을 확인합니다.
3. 아래 예시의 패치 경로를 실제 다운로드 경로로 바꿉니다.

```powershell
git switch -c cleanup/archive-old
git apply --check "C:\Users\User\Downloads\InversePendulum_archive_cleanup.patch"
git apply --index "C:\Users\User\Downloads\InversePendulum_archive_cleanup.patch"
git status
```

`--check`가 성공하면 다음 줄로 적용합니다. 오류가 나면 적용을 중단하고 오류 내용을 확인합니다.
이 패치는 기준 버전의 파일을 대상으로 합니다. 로컬 파일이 달라 적용할 수 없는 경우 강제로 덮어쓰지 않습니다.
`--index`는 검토할 변경을 스테이징하며 커밋이나 업로드를 실행하지 않습니다.
이동 대상은 GitHub에 올라온 파일입니다. 로컬에만 있는 체크포인트·환경 파일은 패치 대상에 포함되지 않습니다.

입력 파일과 모델을 확인하려면 다음 명령을 사용합니다. 결과 파일은 갱신하지 않습니다.

```powershell
cd cp_eval
python sensitivity_cp_eval.py check
cd ..
```

구조를 확인한 뒤 본인의 Git 인증으로 커밋·업로드합니다.

```powershell
git commit -m "Archive legacy experiments and keep cp_eval self-contained"
git push -u origin cleanup/archive-old
```

실제 평가를 다시 실행하는 명령과 결과 경로는 패치 적용 후 루트 및 `cp_eval/`의 README에 있습니다.
`evaluate.py`와 민감도 분석을 기존 출력 경로로 다시 실행하면 해당 결과가 갱신됩니다.

## 확인한 내용

- PID·LQR·PPO 각 600개 초기상태에서 정리 전후 전체 궤적과 시행별 지표·요약이 정확히 일치했습니다.
- 민감도 26조건(PID 9, LQR 12, PPO 5), 조건별 600개 초기상태의 시행별 결과·성공 판정이 정확히 일치했습니다.
- `old/`가 없는 별도 복사본에서 모델 확인과 전체 `evaluate.py` 실행을 완료했습니다. 최대 복원 가능 초기각 평가와 CSV·그림 출력도 포함합니다.
- 보관된 기존 v5 코드의 unittest 12개가 모두 통과했습니다.
- 원본 656개 중 수정한 안내·경로 관련 파일 5개를 제외한 651개의 내용이 완전히 같습니다. 기존 결과와 모델 파일은 모두 보존했습니다.
- 패치를 기준 버전에 적용해 생성한 Git 트리가 검증한 정리본과 동일한지 확인했습니다.

검증한 최종 트리: `66c19083fd1a6d3b82d5682a0ff751d471ff57b4`.
