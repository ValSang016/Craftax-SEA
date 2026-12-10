# README_claude.md — 이어서 작업하는 Claude를 위한 인수인계

이 파일을 끝까지 읽은 뒤 작업을 시작하라. 이전 서버에서 진행한 state-abstraction probe →
hypergraph → HRL(3단계) 실험의 맥락, 결정, 결과, 남은 일을 담고 있다.
(사용자에게 시작 프롬프트 예: "README_claude.md 읽고 이어서 진행해줘. 지금 서버 GPU 확인부터.")

---

## 0. 사용자와 일하는 방식 (반드시 지킬 것)

- 대화는 한국어. 사용자는 빠른 실행을 원하고 불필요한 확인 질문/멈춤을 싫어한다.
  다만 **정말 애매한 설계 결정은 임의로 정하지 말고 질문**한다 (원래 스펙의 규칙).
- **사람이 손으로 정한 heuristic 설계를 싫어한다.** 규칙/임계값이 필요하면 데이터로 정하는 방법을
  먼저 제안하고, 손으로 정한 부분은 숨기지 말고 명시한다.
- **기존 학습 루프와 planner 코드(`craftax/sea/*`, `craftax/sea_planner/*`)는 수정하지 않는다.**
  import해서 재사용만 한다.
- 데이터 수집과 모든 학습 run은 **tmux 세션**에서 실행, 로그는 `logs/abstraction_probe/{run_name}.log`.
- **commit 전에 변경 요약을 보여준다.** `runs/`, `logs/`는 commit하지 않는다.
  (작은 체크포인트/요약은 `artifacts/abstraction_probe/`에 복사해서 commit함)
- W&B: project `craftax-sea-dynamic-planner`, entity `zaezae01`, group `abstraction_probe_ppo`.
- mortal run의 worker 체력 보상 계수는 **0.1** (0.3은 위험 회피가 심해 폐기, 옛 run은 0).
  run 비교 전 `config.json`의 `health_reward_coef`를 확인.
- 결과 보고는 정직하게: 실패/부작용/비교 불공정성(스텝 예산, combat 모드 차이 등)을 먼저 말한다.

## 1. 환경

- 새 서버/컨테이너 구성은 `setup_env/SETUP.md` (정확한 패키지 버전 `setup_env/requirements-lock.txt`).

- Python: `/root/miniconda3/envs/craftax/bin/python` (이전 서버). 새 서버에서는 경로가 다를 수 있음 →
  스크립트는 `PYTHON` 환경변수로 덮어쓸 수 있다 (`scripts/hyper_hrl_queue.sh`).
- `python -m craftax....` 형태로 repo 루트에서 실행 (스크립트 파일을 직접 실행할 땐 `PYTHONPATH=$PWD`).
- JAX/Flax/optax. 이전 서버(A100 40GB ×4)에서 GPU가 가끔 사라졌다
  (`nvidia-smi`: "Failed to initialize NVML: Unknown Error", JAX: `CUDA_ERROR_NO_DEVICE`).
  시작 전에 `nvidia-smi`와 `python -c "import jax; print(jax.devices())"`로 확인.
- `XLA_PYTHON_CLIENT_MEM_FRACTION=0.9`면 run 하나가 GPU 메모리 ~37GB를 선점(실사용은 수 GB).
  계산은 run 하나가 GPU를 ~99% 쓰므로 한 GPU에 여러 run을 올려도 총 처리량은 거의 안 늘어난다.

## 2. 브랜치/파일 구조

브랜치 `hyper-hrl` (base: `sea-ppo-rnn` 계열 커밋 5857fb6). 주요 파일:

| 경로 | 내용 |
|---|---|
| `craftax/abstraction_probe/` | flat PPO 데이터 수집(`collect.py`), 라벨(`labels.py`), VQ 모델(`model.py`, `train.py`), dual VQ(`dual.py`), 실패한 hyperedge 모델(`hyper.py`), 분석(`analysis.py`), README |
| `scripts/abstraction_probe/` | 분석 스크립트: `preconditions.py`(1단계), `context_masks.py`(2단계), `near_baselines.py`(2b), `interaction.py`, `gc_nodes.py`, `disc_stats.py`, `aggregate*.py`, `run_queue.py` |
| `craftax/hyper_hrl/` | **3단계**: `masks.py`(hypergraph 후보 mask), `vq_online.py`(VQ 로딩/코드/온라인 학습), `train.py`(고정 worker + 선택기 SMDP PPO) |
| `scripts/hyper_hrl_queue.sh` | GPU별 tmux 큐 (`bash scripts/hyper_hrl_queue.sh GPU "H4:0 H4J:1 ..."`) |
| `artifacts/abstraction_probe/vq/` | dual_ind_Kf8 VQ 체크포인트 s0–s2 (`params.msgpack`), `disc_stats.json` |
| `artifacts/abstraction_probe/policies/` | flat PPO-RNN s0 200M (`ppo_rnn_flat_s0`), 3단계 v1에 쓴 worker (`K2-woLeaf-s0`, 500M) |
| `artifacts/abstraction_probe/summary/` | 모든 분석 결과 json/md (`preconditions.json`, `context_masks.json`, `hyper_hrl.json` …) |
| `artifacts/abstraction_probe/hyper_hrl_v1/` | 3단계 v1 24 run의 `progress.jsonl`, `config.json` |

**커밋하지 않은 것 (새 서버에 없음):**
- 5M 상태 데이터셋 `/data/craftax/abstraction_probe/ppo_rnn_flat_s0_5M` (17GB) — VQ 재학습/1·2단계 재분석에만 필요.
  필요하면 rsync하거나 `python -m craftax.abstraction_probe.collect` + `labels`로 재생성
  (flat PPO 체크포인트는 artifacts에 있음).
- `craftax/sea_planner/{ppo,train}.py`, `scripts/run_planner_suite.py`, `tests/sea_planner/test_planner.py`의
  기존 미커밋 수정 (사용자 것, 건드리지 말 것). 3단계 코드는 이 수정에 의존하지 않는다.

관측(symbolic, 1345): map 7×9×21 (0–1322), inventory/10 (1323–1334: wood, stone, coal, iron, diamond,
sapling, wood/stone/iron pickaxe, wood/stone/iron sword), vitals/10 (1335–1338: health, food, drink, energy),
direction 4, light 1343, sleeping 1344.

## 3. 연구 흐름과 결과 요약

목표(사용자 표현): "agent의 state에 맞는 subgraph나 mask들이 주어지고, 그렇게 goal selection을 해서
low level policy가 행동하게끔". VQ near/far 코드가 맵/체력 문맥을 나눈다. 이걸 hypergraph로 묶을 수 있는지.

**데이터:** flat PPO-RNN(GRU 셀, seed 0, 200M, sea combat, mortal, 체력 0.1) 고정 정책으로 5M 상태 수집.
그래프와 VQ 모두 이 데이터에서 나옴 (비용: 200M 학습 + 5M 수집).

**Dual VQ (dual_ind_Kf8):** trunk → near 코드(8, 다음 사건 예측) / far 코드(8, 할인 미래 사건 γ 0.98/0.995).
near는 주변(맵), far는 체력/에너지 문맥을 잡음. near×far 상호작용은 거의 없음 (가법 모형 대비 이득 0.012–0.019 nats)
→ 조합 hyperedge 불필요. far 8개를 5개로 직접 학습하면 seed 간 불안정 → K=8로 학습 후 나중에 병합 (보류).

**hyperedge 직접 학습 모델(`hyper.py`)은 실패** (mask 크기 0–1로 퇴화) → 폐기.

**1단계 – 선행조건 hypergraph 채굴 (`preconditions.py`):** 사건 직전 상태에서 술어(inv≥k, 도구, 인접, 근처
table/furnace, 수면)의 필요성 ≥ 0.995. 실제 규칙 39개 모두 통과, 축약 후 35 정확, 6개는 PPO 습관
(예: stone_sword before zombie). 21개 중 10개가 AND 규칙. 체력은 선행조건이 아님.

**2단계 – 다음 사건 예측 (dual_ind_Kf8, 3 seed 평균):**
prior CE 2.341 → graph mask 2.106 → +near 1.457 → +near+far 1.343 (95% 후보 집합 13 → 6.85).
far가 death top-2 recall 0 → ~55%. near VQ(8)는 규칙 기반 near(13/41 클래스)보다 좋음 (1.343 vs 1.53–1.55).

**3단계 v1 – 고정 worker 위 선택기 (2026-12-09, `craftax/hyper_hrl`):**
- worker: `K2-woLeaf-s0` (500M, org combat, reselection half) 고정. 선택기: option 단위 SMDP PPO,
  보상 = 환경 보상(새 achievement + 0.1×체력 변화). timeout 300. 후보 = hypergraph mask(인벤토리·도구·수면
  조건만; wake_up은 "수면 또는 energy<9") ∩ (미완료 ∪ eat_cow/drink/eat_plant 재선택).
- 조건: H0 무작위, H1 c_t, H2 +near, H3 +far, H4 +near+far(VQ 고정), H4J(VQ를 HRL 데이터로 원래 손실만
  계속 학습, RL gradient 없음, EMA 0.999, lr 1e-4, eat_plant/diamond 표준화 std 하한 0.1), H5 +관측 전체,
  H4P H4 입력 + 기존 pairwise oracle 그래프. 모든 선택기는 c_t와 후보 mask도 입력.
- 결과 (100M, 3 seed, 마지막 10%): Score22
  H0 78.99±0.13 | H1 81.06±0.16 | H2 81.25±0.18 | H3 **81.57±0.10** | H4 81.35±0.26 |
  H4J 81.14±0.18 | H5 81.52±0.24 | H4P 78.12±0.38
- 해석: (1) hypergraph 후보가 pairwise보다 +3.2 (가장 큰 효과). (2) 학습 선택 vs 무작위 +2.
  (3) far +0.5 (H3 ≈ H5), near 효과 거의 없음. (4) VQ 같이 학습(H4J) ≈ 고정(H4), 이득 없음.
- **문제: eat_plant 우회로.** 학습된 선택기들이 결정의 46–57%에서 eat_plant(성공률 ~2%)를 골라
  300스텝 timeout 동안 worker에게 맡김 → 조건 간 차이를 흐림, 생존 선택 지표도 해석 불가.
- **비교 불공정:** worker 500M + 선택기 100M = 600M. flat PPO-RNN s0은 100M에서 48.2, 200M에서 63.2
  (sea combat). worker+planner 동시학습(K2-woLeaf-s0)은 100M 59.2, 200M 67.0, 500M 77.0.

## 4. 다음 할 일 (사용자와 합의된 방향 + 미결정)

**합의:** worker를 다시 학습해서 flat PPO-RNN과 **같은 조건**에서 비교 (그래프 구성 비용은 제외).
- env: sea combat, mortal, 체력 0.1, idle timeout 10000, 1024 env — flat PPO-RNN과 동일
  (`artifacts/abstraction_probe/policies/ppo_rnn_flat_s0/train_ppo_s0.sh` 참고: `python -m craftax.sea.train --symbolic-debug --base-only
  --mortal --health-reward-coef 0.1 --idle-timeout 10000 --base-timesteps 200000000`).
- 예산: worker + 선택기를 처음부터 **동시에** 총 200M, 100M 시점도 비교.
- flat PPO-RNN s1, s2도 200M 추가 (현재 s0만 있음).
- HRL 조건: H1, H3, H4, H4J, H5 × 3 seed (필요시 H0).
- 구현: `craftax/hyper_hrl/train.py`에 worker PPO 학습을 추가 (worker 보상은 기존 규칙: 목표 goal 성공 3,
  다른 새 achievement 1, +0.1×체력 변화; worker RNN은 option 경계에서 reset; `craftax/sea_planner/ppo.py`의
  worker 업데이트 로직을 참고하되 그 파일은 수정 금지). 예상: run당 ~35분, 전체 GPU 4개로 ~2.5–3시간.

**미결정 (사용자 답 대기):**
1. eat_plant 우회로 처리. 제안: **조건별 도달 가능성을 데이터로 재서 mask 결정** — 5M 데이터에서 각 술어가
   "현재 거짓일 때 300스텝 안에 참이 되는 비율"을 재고, 높은 조건(나무/물 인접 등)만 mask에서 제외, 낮은 조건
   (다 익은 식물 인접 등)은 유지. 하나의 기준값만 사람이 정함. ("시야에 다 익은 식물이 있을 때만"은
   사용자가 heuristic이라고 지적 → 쓰지 말 것.) 대안: 그대로 두고 결과로 보고.
2. timeout. 사용자가 timeout 단축을 제안 → 답변: 우회로 자체는 안 없어지지만(짧게 여러 번 고르면 됨)
   재결정 빈도가 늘어 near/far가 쓰일 기회가 커짐. 제안: 짧은 run으로 goal별 성공 option 길이를 재고
   p95 같은 데이터 기준으로 정하기, 또는 H4에 timeout {100, 300} 비교 추가 (+~30분).
3. far 코드 병합(K=8→5)은 사용자가 나중으로 미룸 (생존을 보존하는 기준으로 병합 선호).

## 5. 주의사항 / 배운 것

- 3단계 v1 로그 파일은 `grep -v` 버퍼링 때문에 run 종료 시 한꺼번에 기록됨 → 진행 상황은
  `runs/hyper_hrl/*/progress.jsonl`이나 W&B로 확인. 새 큐 스크립트에서는 `grep --line-buffered` 사용 권장.
- VQ 온라인 학습: flat PPO 데이터에서 거의 없는 사건(eat_plant, diamond)은 표준화 std가 ~0.015라
  이벤트 1번이 손실을 지배함 → `load_disc_stats(std_floor=0.1)`로 해결 (far mse 2.6→0.46).
- flat PPO(sea combat)와 v1 worker(org combat)는 combat이 다름 → 고정 VQ에 분포 차이 추가.
- Score22는 학습 rollout(확률적 선택)에서 집계한 값 (별도 eval 없음). `crafter_score22`,
  `achievements/*`(에피소드 달성률 %), `goal_success/*`, `goal_chosen/*`, `survival/*`, `codes/*`, `vq/*`가 W&B에 기록됨.
- 집계: `python scripts/abstraction_probe/aggregate_hrl.py` → `runs/abstraction_probe/summary/hyper_hrl.json`.
- 이전에 만든 설명 페이지(claude.ai artifact, 사용자 계정): 3단계 설계안
  https://claude.ai/artifact/19jmDB1G93MsLAaEkPDGfS , 선행조건 hypergraph
  https://claude.ai/artifact/Gz1YN9AJ9WuBrFaHe1hJia , Dual VQ 구조 https://claude.ai/artifact/PzbrTRFTcjvmrz3WbLNRcs
