# norigid 런 추론 결과 (2026-08-14)

가장 최근에 학습된 모델(`mdcath_backbone_rotate_displacement_norigid`)에 대한
앙상블 추론 및 평가 결과입니다.

## 1. 대상 모델

| 항목 | 값 |
|---|---|
| 런 이름 | `mdcath_backbone_rotate_displacement_norigid` |
| 학습 종료 | 2026-08-14 10:37 (exit 0, 총 81,665초) |
| 최종 스텝 | 41,850 step / 1,080 epoch |
| 사용 체크포인트 | `checkpoints_mdcath_displacement_norigid/best.pt` |
| 체크포인트 스텝 | 36,500 (val_loss **6.0262**, 전 구간 최솟값) |
| flow 설정 | `path_type: displacement`, `noise_scale: 2.667`, `remove_rigid_motion: true` |

`last.pt`(step 41,850)도 있지만 val_loss 6.0358로 `best.pt`와 거의 동일해서
관례대로 `best.pt`를 사용했습니다.

### 스크립트 선택 이유

- `sample.py` — 합성(synthetic) 데이터로 데모 배치를 만들기 때문에 실제 평가에 부적합
- `scripts/evaluate_checkpoint.py` — "improve %" 지표는 README에서 지적한 대로
  확률적(stochastic) 모델에서는 **조건부 평균(= 가만히 있기)이 항상 이기는 함정**
- `scripts/evaluate_ensemble.py` — 생성된 **분포**를 MD 분포와 비교. 이번 모델에 맞는 도구

### 실행 명령

```bash
cd /data1/miplab/wjyang/MDensemble
CUDA_VISIBLE_DEVICES=0 /home/ubuntu/miniforge3/envs/af3/bin/python scripts/evaluate_ensemble.py \
  --config checkpoints_mdcath_displacement_norigid/config.yaml \
  --checkpoint checkpoints_mdcath_displacement_norigid/best.pt \
  --num-samples 100 --max-domains 5 --device cuda:0
```

- 조건: 5개 도메인 × 5개 온도 = 25 units, unit당 100 draw, 50-step Heun
- 비교 대상: unit당 500개의 MD displacement pair (replica 전체에서 pooling)
- 홀드아웃 도메인 25개가 모두 로컬(`/data1/miplab/wjyang/mdCATH_rotating/data`)에 남아 있어
  추가 다운로드 없이 실행됨
- 로그: `logs/eval_ensemble_norigid_best.log`

## 2. 결과

| 지표 | 320 K | 348 K | 379 K | 413 K | 450 K | **전체** | 이전 런(전체) |
|---|---|---|---|---|---|---|---|
| moved | 0.879 | 0.709 | 0.802 | 0.842 | 0.926 | **0.832** | 0.738 |
| spread | 1.121 | 0.924 | 1.020 | 1.068 | 1.146 | **1.056** | 0.951 |
| profile r | +0.929 | +0.896 | +0.921 | +0.859 | +0.800 | **+0.881** | +0.838 |
| JS | 0.029 | 0.031 | 0.068 | 0.018 | 0.017 | **0.033** | 0.044 |
| contact J | 0.895 | 0.880 | 0.808 | 0.563 | 0.360 | **0.701** | 0.732 |
| contact MD (기준) | 0.765 | 0.735 | 0.665 | 0.481 | 0.363 | 0.602 | 0.602 |

변위 크기 절대값 (Å):

| | 320 K | 348 K | 379 K | 413 K | 450 K | 전체 |
|---|---|---|---|---|---|---|
| \|d\| 생성 | 2.012 | 2.405 | 3.519 | 5.961 | 8.785 | 4.536 |
| \|d\| MD | 2.494 | 3.404 | 4.819 | 7.061 | 9.664 | 5.488 |

물리적 타당성 (0 = source 토폴로지와 일치):

| | bond | angle | clash |
|---|---|---|---|
| 이번 런 | **0.0083** | **0.0143** | **0.0045** |
| 이전 런 | 0.0088 | 0.0167 | 0.0051 |

## 3. 해석

### rigid-motion projection이 실제로 효과가 있었음

이전 displacement 런 대비 **모든 주요 지표가 올바른 방향으로 이동**했습니다.

- `moved` 0.738 → **0.832** (목표 1.0)
- `spread` 0.951 → **1.056** (목표 √2 ≈ 1.414)
- `profile r` +0.838 → **+0.881**
- `JS` 0.044 → **0.033**
- bond / angle / clash 세 항목 모두 개선

README 19절에서 예측한 "모델이 만들어내던 전역 회전(생성 에너지의 17.0%)을
제거하면 flow-matching 오차가 감소한다"는 예측이 end-to-end 지표에서 확인된 셈입니다.

특히 중요한 점은 이것이 README가 경고한 실패 모드(**velocity gain으로 `moved`를
쫓다가 단백질을 망가뜨리는 것**)가 **아니라는** 것입니다. `moved`가 올라가는 동시에
bond/angle/clash가 **모두 낮아졌기** 때문입니다. 지표만 좋아진 것이 아니라
구조 자체가 더 건강해졌습니다.

### 온도 응답은 계속 정상

MD 실제 변위가 2.49 Å(320 K) → 9.66 Å(450 K)로 3.9배 변하는 동안
`moved`는 0.71~0.93 범위에서 평평합니다. 온도 조건부(conditioning)가
스케일을 스스로 공급하고 있다는 뜻이며, 이전 런에서 확인된 성질이 유지되고 있습니다.

### 주의할 점 2가지

**(1) 450 K contact Jaccard가 MD 기준선에 딱 붙었음**

450 K에서 0.360 vs MD 0.363입니다. 이전 런은 0.373 vs 0.363으로 기준선 **위**에
있었으므로 방향은 올바르지만, "MD보다 덜 움직인다" 쪽의 여유가 최고 온도에서는
사라졌습니다. 여기서 더 밀면 반대쪽(구조 붕괴)으로 넘어갑니다.

전체 `contact J`가 0.732 → 0.701로 내려간 것은 추세가 아니라 **단일 이상치** 때문입니다:

```
1sxjE02  450 K  moved=0.988  spread=1.138  profile_r=+0.914  js=0.006  cj=0.036 (MD 0.271)
```

25개 unit 중 이 하나만 MD 기준선 아래로 크게 내려갔습니다(0.036 vs 0.271).
최고 온도에서 특정 도메인 하나가 찢어지고 있는 것으로, 이 결과를 "완전히 깨끗하다"고
읽기 전에 확인이 필요합니다. 나머지 24개 unit은 MD 기준선 근처 또는 위에 있습니다.

**(2) spread는 여전히 목표에 미달**

1.056 vs 목표 1.414. 열적 요동(thermal fluctuation) 자체가 아직 작다는 뜻이고,
README 19절의 "6~16 Å 대역에서 MD 대비 약 -0.10의 지속적인 under-correlation"
분석과 일치합니다.

## 4. 다음 단계

README 19절의 "What to try next" 목록 기준:

1. ~~`flow.remove_rigid_motion`~~ — **완료**. 이번 런에서 수치로 확인됨
2. **`||s_j - s_i||`를 scale-free로 변경**(예: `/ (||s_i|| + ||s_j||)`) 후
   `noise_smoothing_rounds` 재시도 — 남아 있는 under-collectivity에 대한 가장 저렴한 공격.
   현재 열려 있는 항목
3. 디코더 도달 범위 확대(`knn_k` 증가, geometric layer 추가, collective-mode 항) — 재학습 필요

추가로 확인해볼 것:

- `1sxjE02` 450 K 단일 이상치 원인 규명
- `last.pt`(step 41,850)에 대한 동일 평가 — `best.pt`와 val_loss는 거의 같지만
  5,350 스텝 더 진행된 모델
