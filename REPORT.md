# REPORT — mini GPT LLM 구현

- NSMC 리뷰 기반 GPT 학습
- Smoke·Light·Basic에서 text generation과 sentiment classification 실행
- Basic pretraining 연장 후 validation loss 감소
- Classification train data 확대 후 accuracy 소폭 상승
- 실행 근거 [노트북](gpt-lab.ipynb) · 전체 출력과 구현 상세 `04 GPT — 진행 상황과 작업 기록.md`

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| | | | |

## 1. 전체 흐름

```text
NSMC 리뷰 → Byte-level BPE → Next-token Dataset
         → Embedding → Causal attention + FeedForward → GPT logits
           ├─ Pretraining → 전체 위치의 next-token loss
           ├─ Text generation → 마지막 위치에서 예측한 token 추가
           └─ Sentiment classification → head를 교체해 긍정·부정 예측
```

- Generation과 classification에 동일한 pretrained checkpoint 사용

## 2. 핵심 구현

- Byte-level BPE에서 가장 자주 나오는 token pair를 merge하고, `encode`에서 같은 merge 순서 적용
- `GPTDatasetV1`에서 input보다 한 token 뒤로 target을 설정해 각 위치의 next-token prediction에 사용
- Token embedding과 position embedding을 더해 model input 구성
- Causal mask로 현재·이전 token만 참조하도록 제한
- Multi-head attention에서 `view → transpose` 순서로 head 분리
- Transformer block의 attention과 FeedForward에 pre-LayerNorm과 residual connection 적용
- `calc_loss_batch`에서 batch와 sequence axis를 펼친 뒤 logits와 target을 `F.cross_entropy`에 전달
- Classification fine-tuning에서 새 head, 마지막 Transformer block, `final_norm`을 제외한 parameter freeze
- Classification 예측에 마지막 non-pad 위치의 logits 사용

## 3. 검증 결과

| 검증 | 결과 | 확인한 점 |
|---|---|---|
| 전체 test | **84 passed** | [`python tools/selfcheck.py --all`](tools/selfcheck.py) |
| Initial loss | 6.012 · 기준 `ln(300) ≈ 5.704` | 균등 예측 기준에 가까운 initial loss 확인 |
| Causal mask | 미래 위치 weights = 0 | 미래 token 변경 후 이전 위치의 출력 일치 확인 |
| Tiny-batch overfit | 5.674 → 0.0030 · 200 steps | 한 batch로 forward부터 optimizer까지 동작 확인 |
| Greedy generation | Prompt 4 tokens → 전체 44 tokens | Context length 안에서 다음 token을 계속 추가 |

## 4. 규모별 실행

### 4.1 Pretraining

- Smoke·Light·Basic 모두 CUDA에서 설정한 epoch 완료. [설정](src/configs.py) · [실행 로그](gpt-lab.ipynb)

| Run | Vocabulary | Context length | Parameters | Epoch | Optimizer steps |
|---|---:|---:|---:|---:|---:|
| Smoke | 300 | 32 | 140,160 | 1 | 67 |
| Light | 1,000 | 64 | 660,224 | 5 | 800 |
| Basic | 3,000 | 128 | 2,954,112 | 2 | 784 |

| Run | Train / validation text 길이(자) | Train loss 처음 → 마지막 | Validation loss 처음 → 마지막 |
|---|---:|---:|---:|
| Smoke | 5,000 / 1,000 | 5.750 → 4.556 | 5.802 → 4.434 |
| Light | 100,000 / 10,000 | 7.094 → 5.459 | 7.063 → 5.632 |
| Basic | 1,378,687 / 121,314 | 8.161 → 6.740 | 8.162 → 6.805 |

- Loss 기록 범위는 첫 update 직후부터 마지막 정기 evaluation까지
- Vocabulary size 차이를 고려해 각 run 내 loss 추세 비교

![Basic pretraining loss. 로그 step 0부터 600까지 validation loss가 8.162에서 6.805로 하락](images/loss_basic.png)

[Smoke loss 그래프](images/loss_smoke.png) · [Light loss 그래프](images/loss_light.png)

### 4.2 Text generation

- 동일 prompt `이 영화는`에 대한 greedy generation 비교

| Run | 저장된 출력의 특징 |
|---|---|
| Smoke | 생성 구간에 UTF-8 대체 문자 `�` 다수 출현 |
| Light | `정말` 같은 리뷰 표현 등장과 단어 반복 |
| Basic | `내가 본거라` 같은 리뷰 표현 등장. 문장 연결에는 어색함이 남음 |

### 4.3 Sentiment classification

- 마지막 epoch에서 validation 리뷰 앞부분을 사용해 accuracy 계산
- 평가한 리뷰 수는 표의 분모에 표시

| Backbone | Train / validation 리뷰 | Max tokens | Epoch | Validation loss 처음 → 마지막 | Validation accuracy |
|---|---:|---:|---:|---:|---:|
| Smoke | 2,000 / 500 | 32 | 2 | 0.698 → 0.695 | 49.06% (157/320) |
| Light | 4,000 / 800 | 64 | 3 | 0.782 → 0.703 | 56.56% (181/320) |
| Basic | 4,000 / 800 | 128 | 3 | 0.735 → 0.674 | 59.69% (191/320) |

### 4.4 Basic 후속 실험

| 실험 | Evaluation 범위 | 결과 |
|---|---|---|
| Classification baseline | Validation 리뷰 800개 | Accuracy **59.50% (476/800)** · Loss 0.6905 |
| Pretraining 2 → 4 epoch | 동일 LM validation samples 557개 · target tokens 71,296개 | Validation loss **6.3793 → 5.7354** |
| Classification train 리뷰 4,000 → 8,000개 | 동일 validation 리뷰 800개 · Basic 2 epoch checkpoint | Accuracy **59.50% → 59.75%** (476 → 478개 정답) · Loss 0.6905 → 0.6938 |

- Pretraining 연장 후 prompt에 따른 generation 반복의 증가·감소 확인
- Classification train 리뷰 수 증가에 따른 optimizer steps 증가. [후속 실험 로그](gpt-lab.ipynb)

## 5. 오류와 해결

| 증상 | 재현 조건 | 원인과 확인 |
|---|---|---|
| Smoke 생성에 `�` 출력 | `이 영화는`으로 greedy 40 tokens | UTF-8로 decode할 수 없는 byte sequence 생성. Tokenizer round-trip과 prompt 복원 확인 |
| Light 셀 간 greedy 출력 불일치 | 같은 prompt·길이, `drop_rate=0.1` | Training mode의 dropout 적용이 원인. `eval()` 추가 후 두 셀의 greedy 출력 일치 확인 |

## 6. 참고와 AI 사용

| 출처 | 참고한 내용 | 먼저 실행한 것 | 검증 근거 |
|---|---|---|---|
| 교재 2.6절 | Sliding-window Dataset | 교재 구조로 구현 | Dataset test와 input·target shift 확인 |
| AI | `�` 원인, initial loss 해석 | Generation과 initial loss 점검 셀 실행 | Tokenizer round-trip, loss test, causal mask 실험 확인 |
| AI | REPORT 정리, 그래프, Basic 후속 실험 | 기본 노트북 실행 결과와 checkpoint 확보 | 저장 출력과 표·그래프 수치 대조, validation 범위 확인 |

## 7. 회고

- 미래 token 교체 실험으로 causal mask 검증
- Tiny-batch overfit으로 학습 경로 확인
- Pretraining loss 감소 후에도 prompt에 따라 다른 generation 반복 양상
- 후속 검증 과제는 동일한 fine-tuning 설정에서 pretraining 연장에 따른 validation accuracy 변화 확인
