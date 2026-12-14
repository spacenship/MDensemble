# scale-free 피처 + noise smoothing 재시도 A/B (2026-08-14)

README 19절 "What to try next" 2번 항목의 실행 결과입니다.

> **Make `||s_j - s_i||` scale-free** (e.g. `/ (||s_i|| + ||s_j||)`) and retry
> `noise_smoothing_rounds`. Correlated noise was rejected for starving that
> feature, and the residual under-collectivity is exactly what it was meant to fix.

## 결론 먼저

**scale-free 피처 변경은 null result입니다.** smoothing을 되살리지 못했고, 백색 노이즈에서도
중립입니다. 사전에 config에 등록해둔 두 갈래 중 두 번째("smoothing이 이 모델에 그냥 맞지 않는
prior라면 D는 B 근처에 떨어지고 피처 변경은 null result")에 해당합니다.

부수적으로 **더 중요한 발견**이 있었습니다: smoothing arm의 물리 항 우위는 학습된 것이 아니라
base 분포에서 그대로 물려받은 것입니다. 이 사실은 이전에 기록된 smoothing 기각 판단과 이번
결과가 왜 달라 보이는지를 설명합니다.

## 1. 무엇을 바꿨나

flow state가 네트워크에 닿는 세 번째 불변 엣지 스칼라를 무차원화했습니다:

```
||s_j - s_i||   ->   ||s_j - s_i|| / (||s_i|| + ||s_j||)
```

`flow.scale_free_state_edge` 플래그로 켜고 끄며, 기본값은 off라 기존 런 재현성은 유지됩니다.
`||s_i|| == ||s_j||`일 때 정확히 `sin(theta/2)`이므로 [0, 1]에 갇히고 두 벡터 사이의 각도에만
의존합니다.

변경 파일: `protein_flow/config.py`, `protein_flow/models/geometric_encoder.py`,
`protein_flow/models/vector_field.py`, `protein_flow/models/dual_graph_flow.py`.
테스트 5개 추가 (`tests/test_displacement_flow.py`) — 진폭 불변성, [0,1] 경계 + 비상수,
SE(3) 등변성 유지, 인코더/디코더 양쪽 배선 확인, config 검증.

### 진단: README의 예측은 절반만 맞았다

`scripts/diagnostics/flow_state_features.py`:

| rounds | ‖s_j−s_i‖ | raw std | scale-free | **sf std** |
|---|---|---|---|---|
| 0 | 5.999 | 2.600 | 0.709 | **0.208** |
| 4 | 2.645 | 1.341 | 0.369 | **0.224** |
| 8 | 1.426 | 1.118 | 0.220 | **0.190** |
| 12 | 1.153 | 0.990 | 0.182 | **0.174** |

raw 피처의 붕괴(6.00 → 1.43)는 README 기록 그대로 재현됩니다. 하지만 **scale-free의 평균도
0.709 → 0.220으로 같이 떨어집니다** — "ratio는 유지된다"는 예측은 평균 기준으로는 틀렸습니다.
유지되는 건 **분산**입니다: sf std는 -9%인 반면 raw std는 -57%로 붕괴합니다. 즉 엣지 간
구별력은 살아남습니다.

새로 확인된 부작용: scale-free 피처의 절대 분산(~0.20)이 형제 스칼라 두 개(~2.64)보다
**약 13배 작습니다.** 같은 MLP 입력에 concat되므로 초기 학습에서 기여가 약합니다.

## 2. 실험 설계

norigid 설정 위에 쌓은 2x2 완전 요인설계. 4개 arm을 GPU 4·5·6·7에 하나씩 병렬 실행.

| arm | scale_free | smoothing | 역할 |
|---|---|---|---|
| A | off | 0 | control (현재 default) |
| B | off | 8 | 이미 기각된 조합, 같은 베이스에서 재측정 |
| C | on | 0 | 피처 변경 단독 효과 |
| D | on | 8 | 실제 가설 |

- 1,500 step, chunk 0(200 shards / 138 GB), 동일 seed — 원래 smoothing head-to-head 프로토콜과 동일
- 평가는 `last.pt` (전 arm 정확히 1,500 step). `best.pt`는 arm마다 다른 step을 골라 비교를 오염시킴
- `evaluate_ensemble.py`, 5 도메인 x 5 온도, unit당 100 draw, 50-step Heun
- 4장을 DDP로 묶지 않은 이유: arm이 순차가 되고 effective batch가 32→128로 바뀌어 기존 런과
  다른 실험이 됨

## 3. 결과

### 분포 지표 (전체)

| | moved | spread | profile r | JS | contact J | bond | angle |
|---|---|---|---|---|---|---|---|
| init (백색, 0 step) | 1.212 | 1.694 | +0.002 | 0.203 | 0.281 | 29.674 | 1.047 |
| init (8 rounds, 0 step) | 1.212 | 1.690 | +0.136 | 0.195 | 0.609 | **0.210** | 0.105 |
| **A** (raw, 0) | 0.569 | 0.801 | +0.450 | 0.143 | 0.781 | 0.262 | 0.229 |
| **B** (raw, 8) | **0.762** | **0.959** | **+0.834** | 0.074 | 0.806 | 0.215 | 0.137 |
| **C** (sf, 0) | 0.629 | 0.851 | +0.473 | 0.118 | 0.709 | 0.359 | 0.340 |
| **D** (sf, 8) | 0.700 | 0.910 | +0.818 | **0.068** | 0.798 | **0.187** | **0.121** |
| 목표 | 1.0 | 1.414 | >0.5 | 0 | 0.602 (MD) | — | — |

### 학습 시점 지표 (마지막 validation, step 1125)

| arm | val_loss | fm_improve | v_ratio | v_cos |
|---|---|---|---|---|
| A | **14.52** | **72.60%** | 0.829 | **0.793** |
| C | 15.50 | 70.62% | **0.832** | 0.783 |
| B | 28.36 | 45.61% | 0.671 | 0.627 |
| D | 28.79 | 44.77% | 0.606 | 0.623 |

## 4. 해석

### scale-free는 null result

- **D vs B** (가설): `moved` 0.700 vs 0.762, `profile r` +0.818 vs +0.834로 D가 오히려 근소하게
  아래. "starvation이 원인이었다면 D가 B를 크게 이긴다"는 갈래는 성립하지 않았습니다.
- **C vs A** (피처 단독): `moved`/`spread`/`JS`는 C가 낫고 `contact J`와 물리 항은 A가 나음.
  실질 무승부이며, config에 미리 적어둔 "0 rounds에서는 raw 피처가 이미 건강하므로 C는 A와
  같거나 약간 아래" 예측과 일치합니다.
- 학습 시점 지표에서도 D는 B에 세 번의 validation 연속 뒤졌습니다. step 375에서 D가 `v_ratio`
  0.623 vs 0.504로 앞섰던 것은 B가 따라잡으면서 사라진 일시적 차이였습니다.
- 유일하게 일관된 이득: **D의 물리 항이 4개 arm 중 최고**입니다 (bond 0.187, angle 0.121).
  그리고 D는 학습 안 한 smoothed 기준선(0.210)을 개선한 **유일한** smoothing arm입니다.

### 겉보기 역전과 그 정체

표만 보면 smoothing arm(B/D)이 분포 지표를 압도합니다 — `profile r` +0.83 vs +0.45. 그런데
같은 arm이 `fm_improvement`는 45% vs 73%로 필드를 훨씬 못 배웠습니다. 0 step 기준선을 찍어
가른 결과:

**물려받은 것 (학습 아님)**

- **물리 항.** 학습 안 한 smoothed 모델의 bond가 이미 **0.210**입니다. B의 학습 후 값 0.215는
  그보다 오히려 나쁩니다. 반면 A는 29.674 → 0.262로 끌어내렸습니다. 즉 smoothing arm의 물리
  우위는 전부 base 분포가 준 것이고, 백색 노이즈 arm은 그 일을 실제로 해냈습니다.
- **contact J.** 학습 안 한 smoothed가 0.609로 이미 MD(0.602)에 붙어 있습니다. 백색은 0.281.

**실제로 학습된 것**

- **profile r.** smoothed init은 +0.136에 불과하고 학습 후 +0.834입니다. 백색은 +0.002 →
  +0.450. smoothing arm이 더 많이 배운 것이 맞습니다.
- **JS.** init 0.195/0.203에서 D 0.068, B 0.074, C 0.118, A 0.143.

**`moved`의 방향이 뒤집혀 있다**

init이 이미 1.212로 **목표 1.0을 초과**합니다 (`noise_scale`이 데이터에 맞춰져 있으므로 당연).
따라서 1,500 step 학습은 전 arm에서 이 값을 **끌어내리는** 방향으로 작동했고, B/D가 높은 것은
"init에서 덜 멀어졌다"는 뜻이지 더 잘 움직인다는 뜻이 아닙니다. 전 arm의 `contact J`가 MD보다
위에 있는 것도 같은 이야기입니다 — 1,500 step 시점에서 넷 다 "MD보다 덜 움직이는" 구간에
있습니다.

이것이 README의 경고("`moved`와 `spread`는 초기화 시점에 거의 공짜다. 필요조건이지 충분조건이
아니다")의 더 날카로운 버전이며, 이전 head-to-head가 어떤 지표에 무게를 두느냐에 따라 다른
결론에 닿을 수 있었던 이유입니다.

## 5. 권고

1. **`flow.scale_free_state_edge`는 기본값 off 유지.** 가설이 지지되지 않았습니다. 코드는
   플래그 뒤에 남겨두되 default 변경은 하지 않습니다.
2. **smoothing도 기본값 0 유지.** 이번 표가 유리해 보이는 부분은 대부분 base에서 물려받은
   것이고, 실제로 필드를 배우는 능력(`fm_improvement`, `v_cos`)은 백색 노이즈가 확연히 낫습니다.
3. **1,500 step은 이 질문에 답하기에 짧습니다.** 전 arm이 init 대비 `moved`가 떨어지는 구간에
   있어 순위가 "얼마나 덜 망가졌나"로 결정됩니다. 이 A/B를 근거로 smoothing을 되살리려면
   최소 수만 step의 런이 필요하며, 그 비용은 README 3번 항목(디코더 도달 범위 확대)과 같습니다.
4. 따라서 남은 under-collectivity에 대한 다음 공격은 **README 3번 항목**입니다 — `knn_k` 증가,
   geometric layer 추가, 또는 collective-mode 항. 2번은 여기서 닫힙니다.

## 6. 재현

```bash
# 진단
CUDA_VISIBLE_DEVICES=4 python scripts/diagnostics/flow_state_features.py

# chunk 0 선다운로드 (arm들이 같은 138 GB를 동시에 받는 것 방지)
python scripts/prefetch_chunk.py \
  --config configs/mdcath_backbone_rotate_displacement_norigid.yaml --chunk 0

# 4개 arm 병렬 학습 + 평가
scripts/run_scale_free_ab.sh
scripts/eval_scale_free_ab.sh

# 0 step 기준선
python scripts/diagnostics/untrained_checkpoint.py \
  --config checkpoints_ab_scale_free/b_raw8/config.yaml \
  --output checkpoints_ab_scale_free/init_raw8/last.pt
ARMS="init_raw0 init_raw8" GPUS=4,5 scripts/eval_scale_free_ab.sh
```

로그: `logs/ab_scale_free/`. 체크포인트: `checkpoints_ab_scale_free/`.
