# REPORT — mini GPT LLM 구현

- NSMC 리뷰로 GPT를 학습하고 Smoke·Light·Basic에서 text generation과 sentiment classification을 실행했다.
- Basic은 pretraining을 늘렸을 때 validation loss가 내려갔다.
- Classification train data를 늘렸을 때 accuracy 변화는 작았다.
- 실행 근거는 [노트북](gpt-lab.ipynb), 전체 출력과 구현 상세는 `04 GPT — 진행 상황과 작업 기록.md`에 있다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| | | | |

## 1. 전체 흐름

```text
NSMC 리뷰 → Byte-level BPE → Next-token Dataset
         → Embedding → Causal attention + FeedForward → GPT logits
           ├─ Pretraining → 전체 위치의 next-token loss
           ├─ Text generation → 마지막 위치의 token을 이어 붙임
           └─ Sentiment classification → head를 교체해 긍정·부정 예측
```

- Generation과 classification은 같은 pretrained checkpoint에서 각각 시작한다.

## 2. 핵심 구현

- Byte-level BPE는 가장 자주 나오는 token pair를 합치고, `encode`에서 같은 순서로 merge를 적용한다.
- `GPTDatasetV1`은 input보다 한 token 뒤에서 target을 잘라 각 위치의 next-token prediction을 학습한다.
- Embedding은 token과 position 정보를 더해 만든다.
- Causal mask는 attention이 이전 위치와 현재 위치만 참고하게 한다.
- Multi-head에서는 `view` 다음에 `transpose`를 써서 head를 분리한다.
- Transformer block은 attention과 FeedForward 앞에 LayerNorm을 두고 각각 residual connection을 더한다.
- `calc_loss_batch`는 batch와 sequence axis를 펼쳐 logits와 target을 `F.cross_entropy`에 전달한다.
- Classification에서는 새 head, 마지막 Transformer block, `final_norm`을 제외한 parameter를 freeze한다.
- Classification 예측에는 마지막 non-pad 위치의 logits를 쓴다.

## 3. 검증 결과

| 검증 | 결과 | 확인한 점 |
|---|---|---|
| 전체 test | **84 passed** | [`python tools/selfcheck.py --all`](tools/selfcheck.py) |
| Initial loss | 6.012 · 기준 `ln(300) ≈ 5.704` | 균등 예측 기준과 같은 범위에서 시작 |
| Causal mask | 미래 위치 weights = 0 | 미래 token을 바꿔도 이전 위치의 출력은 같음 |
| Tiny-batch overfit | 5.674 → 0.0030 · 200 steps | 한 batch에서 forward부터 optimizer까지 동작 |
| Greedy generation | Prompt 4 tokens → 전체 44 tokens | Context length 안에서 다음 token을 계속 추가 |

## 4. 규모별 실행

### 4.1 Pretraining

- 세 규모 모두 CUDA에서 계획한 epoch를 마쳤다. [설정](src/configs.py) · [실행 로그](gpt-lab.ipynb)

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

- Loss 범위는 첫 update 직후부터 마지막 정기 evaluation까지다.
- Vocabulary size가 달라 loss는 각 run 안에서의 추세를 비교했다.

![Basic pretraining loss. 로그 step 0부터 600까지 validation loss가 8.162에서 6.805로 하락](images/loss_basic.png)

[Smoke loss 그래프](images/loss_smoke.png) · [Light loss 그래프](images/loss_light.png)

### 4.2 Text generation

- 같은 prompt `이 영화는`에서 greedy generation을 비교했다.

| Run | 저장된 출력의 특징 |
|---|---|
| Smoke | 생성 구간에 UTF-8 대체 문자 `�`가 많이 나왔다. |
| Light | `정말` 같은 리뷰 표현이 나오기 시작했고 같은 단어를 반복했다. |
| Basic | `내가 본거라`처럼 리뷰다운 표현이 나왔고 문장 연결은 여전히 어색했다. |

### 4.3 Sentiment classification

- Validation accuracy는 마지막 epoch의 validation 리뷰 앞부분에서 계산했다. 평가한 리뷰 수는 분모에 표시했다.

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

- Pretraining을 늘린 뒤 generation 반복은 prompt에 따라 줄거나 늘었다.
- Classification에서는 train 리뷰 수와 함께 optimizer steps도 늘었다. [후속 실험 로그](gpt-lab.ipynb)

## 5. 오류와 해결

| 증상 | 재현 조건 | 원인과 확인 |
|---|---|---|
| Smoke 생성에 `�` 출력 | `이 영화는`으로 greedy 40 tokens | 생성 byte sequence의 일부를 UTF-8로 decode할 수 없었다. Tokenizer round-trip과 prompt 복원을 확인했다. |
| Light greedy 출력이 셀마다 다름 | 같은 prompt·길이, `drop_rate=0.1` | Training mode에서 dropout이 켜져 있었다. `eval()`을 추가한 뒤 두 셀의 greedy 출력이 일치했다. |

## 6. 참고와 AI 사용

| 출처 | 참고한 내용 | 먼저 실행한 것 | 검증 근거 |
|---|---|---|---|
| 교재 2.6절 | Sliding-window Dataset | 교재 구조로 구현 | Dataset test와 input·target shift 확인 |
| AI | `�` 원인, initial loss 해석 | Generation과 initial loss 점검 셀 실행 | Tokenizer round-trip, loss test, causal mask 실험 확인 |
| AI | REPORT 정리, 그래프, Basic 후속 실험 | 기본 노트북 실행 결과와 checkpoint 확보 | 저장 출력과 표·그래프 수치 대조, validation 범위 확인 |

## 7. 회고

- 미래 token 교체와 tiny-batch overfit은 각각 causal mask와 학습 경로를 확인하는 데 쓰였다.
- Pretraining loss가 내려가도 generation의 반복은 prompt마다 다르게 바뀌었다.
- 같은 fine-tuning 설정에서 더 긴 pretraining이 validation accuracy를 높이는지가 남은 질문이다.
