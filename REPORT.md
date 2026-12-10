# REPORT — mini GPT LLM 구현

NSMC 영화 리뷰 기반 byte-level BPE, GPT 사전 학습, 텍스트 생성 및 감성 분류 구현·검증

- 전체 테스트 **84 passed** · Tiny-batch overfit loss **5.674 → 0.0030**
- Smoke · Light · Basic 전체 실행 완료
- Basic 분류 개선 실험: validation accuracy **59.46% → 67.17%** (seed 3개 평균)

실행 근거: [gpt-lab.ipynb](gpt-lab.ipynb) · [설정](src/configs.py)

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| 302 | 2팀 | 안다빈, 정승영, 정승수 | LMS 일정에 맞춰 Day별 구현, 코어타임에 대면 코드 리뷰 |

---

## 1. 전체 흐름 ⭐

<img src="images/model_flow.png" alt="mini GPT 전체 흐름. Raw Text → BPE Tokenizer → Dataset & Embedding → GPT Backbone 이후 Language Model Head(text generation)와 Classification Head(sentiment classification)로 분기" width="100%">

### 상세 구성: [mini GPT 모델 구성 (HTML)](https://raw.githack.com/DavinAn6/jungle-w14w15-llm/DA/images/mini%20GPT%20%EB%AA%A8%EB%8D%B8%20%EA%B5%AC%EC%84%B1.html)

Basic: Vocabulary 3,000 · Context 128 · Embedding 192 · 6 Heads · 4 Blocks

<details>
<summary>Smoke tensor trace 및 학습 경로</summary>

| 지점 | Tensor shape | 역할 |
|---|---|---|
| Input / Target | `(2, 8)` / `(2, 8)` | 다음 token을 정답으로 구성 |
| Token / Position Embedding | `(2, 8, 64)` / `(8, 64)` | token 및 위치를 벡터로 표현 |
| Embedding 합산<br>→ Block 0 → Block 1<br>→ Final LayerNorm | 각 `(2, 8, 64)` | 문맥 정보 반영 및 token별 변환 |
| LM Head | `(2, 8, 300)` | 각 위치의 vocabulary logits |
| Cross Entropy | scalar | target과 비교하여 parameter 업데이트 |
| Classification Head | `(2, 8, 2)` → `(2, 2)` | 마지막 non-pad 위치에서 분류 logits 선택 |

Pretraining checkpoint를 text generation에 활용하거나 classification head 교체 후 fine-tuning. Trace: `python tools/selfcheck.py --day 7 --trace`.

</details>

---

## 2. 핵심 구현

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)

- 인접한 token pair의 빈도 계산 후 최빈 pair를 새 token으로 병합. 매 병합 이후 갱신된 token sequence를 기준으로 빈도 재계산
- 왼쪽부터 순차적으로 병합하며 동일 token의 중복 병합 방지 (예: `[5, 5, 5]`에서 `(5, 5)`를 `99`로 병합 → `[99, 5]`)
- 학습한 병합 순서를 저장하고 encoding 시 동일한 순서 적용. Decoding 시 token을 bytes로 복원한 후 UTF-8 문자열로 변환
- 주의: 병합 후 index를 한 칸만 이동하면 이미 병합한 token이 다음 pair에 다시 쓰임. Encoding의 병합 순서가 학습 순서와 다르면 같은 문장도 다른 token ID로 변환

### 2.2 Dataset (`GPTDatasetV1`) · Embedding

- 동일한 길이의 input·target을 한 token씩 어긋나도록 sliding window 구성. 마지막 target을 확보할 수 있는 범위까지만 window 생성
- `max_length`: sequence 길이, `stride`: window 이동 간격. Stride 감소 시 sample 간 중복 증가
- Token embedding `(B, T, C)`과 position embedding `(T, C)`을 합산하여 동일 token의 위치별 표현 구분. Position index는 input과 동일한 device에서 생성
- 주의: Window 시작 위치의 범위를 잘못 잡으면 마지막 sample의 target이 `max_length`보다 짧아짐

### 2.3 Attention (single-head, causal multi-head)

- Single-head와 multi-head에서 `scaled_dot_product_attention` 공통 사용. 마지막 두 축을 대상으로 연산하여 별도의 head 반복문 없이 처리
- Attention score를 `sqrt(head_dim)`으로 scaling한 후 key 방향(마지막 축)에 softmax 적용
- Softmax 전 대각선 위의 attention score를 `-inf`로 masking하여 미래 token 참조 차단. 현재 및 이전 위치는 참조 허용
- Head 분리: `(B, T, H, D)`로 `view` 후 `transpose`하여 `(B, H, T, D)`로 변환. Head 결합 시 역순 변환 후 `contiguous()`를 거쳐 `view`
- 주의: `(B, T, C)`를 곧바로 `(B, H, T, D)`로 `view`하면 shape는 맞지만 token과 head가 섞임. `transpose` 직후 `view`는 memory layout 문제로 RuntimeError. Mask는 실제 입력 길이에 맞게 `[:T, :T]`로 잘라 사용

### 2.4 Block · GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)

- 각 token의 마지막 feature 축을 기준으로 LayerNorm 적용. `keepdim=True`로 연산 축 유지, `unbiased=False`로 `nn.LayerNorm`과 동일한 분산 계산
- FeedForward는 `Linear(C → 4C) → GELU → Linear(4C → C)` 순서로 token별 독립 변환. Residual connection을 위해 최종 feature 크기를 C로 복원
- Attention과 FeedForward 각각에 pre-LayerNorm 및 residual connection 적용. 두 번째 residual connection의 입력은 attention sublayer를 통과한 결과
- `GPTModel.forward`에서 embedding → TransformerBlock → `final_norm` → LM head 순서로 연결. LM head에서 각 위치의 feature를 vocabulary logits로 변환
- `calc_loss_batch`에서 logits `(B, T, V)`와 target `(B, T)`을 각각 `(B×T, V)`, `(B×T,)`로 변환. `cross_entropy`에는 softmax 이전 logits 전달
- Greedy generation: 매 step 최근 context window만 모델에 입력하고 마지막 위치에서 선택한 token을 전체 sequence에 추가
- 주의: `cross_entropy`에 softmax 결과를 넣으면 softmax가 두 번 적용됨. Generation 전 `model.eval()`을 호출하지 않으면 dropout 때문에 같은 prompt의 greedy 출력이 매번 달라짐 (5절)

### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

- LM head를 2-class classification head로 교체. 기존 parameter를 freeze한 후 마지막 TransformerBlock, `final_norm`, 새 head만 학습
- 리뷰별 실제 token 길이가 다르므로 `[:, -1, :]` 대신 마지막 non-pad 위치의 logits 선택. Padding 길이와 무관하게 동일 문장의 동일 token 위치에서 분류
- 주의: `[:, -1, :]`를 쓰면 padding token 위치의 logits를 읽어, 같은 문장도 padding 길이에 따라 분류 결과가 달라짐 (3.1절 Day 8 검증)

---

## 3. 검증 결과 ⭐


### 3.1 Unit Test 및 구조적 검증

Day별 구현 직후 Unit Test 및 [노트북](gpt-lab.ipynb) 기반 구조적 검증 진행

전체 테스트 결과: **84 passed (4.03초)**

| 구현 단계 | Unit Test | 핵심 검증 |
|---|---:|---|
| Day 2 · BPE | 17 passed | Pair merge, 원문 복원 |
| Day 3 · Dataset / Embedding | 6 passed | Next-token shift, 위치 구분 |
| Day 4 · Single-head Attention | 10 passed | Scaling, softmax 행 합 |
| Day 5 · Multi-head Attention | 12 passed | **Causal Mask — 미래 정보 차단** |
| Day 6 · TransformerBlock | 13 passed | LayerNorm, gradient flow |
| Day 7 · GPT / Loss / Generation | 28 passed | **Initial Loss — 6.012 ≈ ln(300)** |
| Day 8 · Classification | 11 passed | Padding 길이에 따른 출력 불변성 |

※ Day 7 테스트에 Day 6의 13개 테스트 포함. 전체 84개는 중복 제외 기준.

#### 상세 검증 근거

<details>
<summary>Day 2 · BPE</summary>

- 중복 없는 pair merge 확인: `[5, 5, 5] → [99, 5]`
- Smoke vocabulary 300개, merge 40개 학습
- Encode → Decode round-trip을 통한 원문 복원 확인
- 문자열 `한글`의 UTF-8 6 bytes → BPE 4 tokens 변환 확인

</details>

<details>
<summary>Day 3 · Dataset / Embedding</summary>

- Input과 target의 한 token 차이 확인
  - `input[1:] == target[:-1]` → True
- Token embedding과 position embedding 합산
  - `(2, 4, 8) + (4, 8) → (2, 4, 8)`
- 동일 token이라도 위치가 다르면 서로 다른 벡터로 표현됨을 확인

</details>

<details>
<summary>Day 4 · Single-head Attention</summary>

- Softmax 이후 attention weights의 각 행 합이 1임을 확인
- Scaling 적용 전·후 attention 분포 비교 (`D=64`)

| 구분 | 최대 Attention Weight |
|---|---:|
| Scaling 미적용 | 0.873 |
| Scaling 적용 | 0.365 |

- 미래 token(위치 3\~4) 변경 후 과거 위치(0\~2)의 출력 불변 확인

</details>

<details>
<summary><b>Day 5 · Multi-head Attention — Causal Mask</b></summary>

동일 입력에 대한 causal mask 적용 전·후 attention matrix 비교

Attention weight shape: `(1, 2, 5, 5)` (head 0 출력)

**Mask OFF**

```text
0.195  0.249  0.189  0.214  0.155
0.174  0.228  0.224  0.211  0.164
0.218  0.138  0.131  0.161  0.352
0.181  0.184  0.220  0.208  0.206
0.151  0.234  0.270  0.231  0.114
```

**Mask ON**

```text
1.000  0.000  0.000  0.000  0.000
0.432  0.568  0.000  0.000  0.000
0.448  0.283  0.269  0.000  0.000
0.228  0.232  0.277  0.263  0.000
0.151  0.234  0.270  0.231  0.114
```

- Mask 적용 후 대각선 위쪽의 attention weight가 모두 0으로 변경
- 미래 token(위치 5\~7) 변경 후 과거 위치(0\~4)의 출력 일치 확인
- `torch.allclose(..., atol=1e-5)` → True
- `transpose` 이후 `view` 오류 재현 및 `contiguous()` 처리 후 정상 변환 확인

</details>

<details>
<summary>Day 6 · TransformerBlock</summary>

- LayerNorm 적용 후 각 token의 feature 평균 ≈ 0, 표준편차 ≈ 1
- PyTorch `nn.LayerNorm`과 출력 일치 확인
- 한 token 변경 시 다른 위치에 미치는 영향 비교

| 구성 요소 | 다른 위치의 출력 |
|---|---|
| FeedForward | 유지 |
| Multi-head Attention | 변화 |

- TransformerBlock 통과 전·후 tensor shape 유지 및 값 변화 확인
- Backpropagation 이후 gradient 전달 확인

| Parameter | Gradient Norm |
|---|---:|
| Attention `W_query` | 1.3542 |
| FeedForward 첫 Linear | 5.7125 |

</details>

<details>
<summary><b>Day 7 · GPT / Loss / Generation — Initial Loss</b></summary>

학습 전 vocabulary의 모든 token을 균등한 확률로 예측한다고 가정한 Cross Entropy Loss와 실제 초기 Loss 비교

| 구분 | Loss |
|---|---:|
| 이론적 기준값 `ln(300)` | 5.704 |
| 실제 초기 Loss | 6.012 |

- 실제 초기 Loss가 이론적 기준값과 유사한 범위에 있음을 확인
- 초기 가중치에 따라 균등분포와 차이 발생 가능
- 초기 Loss 비교는 기본적인 sanity check로, 전체 계산의 정확성을 보장하지는 않음
- Logits shape: `(4, 16, 300)`
- Greedy generation: prompt 4 tokens → 전체 44 tokens
- 매 생성 step에서 최근 최대 32 tokens만 모델에 입력

</details>

<details>
<summary>Day 8 · Classification</summary>

동일 문장에 padding을 각각 2개, 8개 추가한 후 분류 logits 비교

| Logits 선택 방식 | 출력 일치 여부 |
|---|---|
| 마지막 non-pad 위치 | True |
| 마지막 위치 `[:, -1, :]` | False |

- Padding 길이와 무관하게 동일한 문장의 분류 결과 유지 확인

</details>




### 3.2 Tiny-batch Overfit

개별 구현 검증 이후 전체 모델의 학습 경로(forward → loss → backward → optimizer update) 확인

| 설정 | 결과 |
|---|---|
| Smoke 모델 · 고정된 무작위 input/target 1 batch (`B=2, T=8`) | 200회 반복 학습 |
| AdamW · learning rate `3e-3` · seed 0 | Loss **5.6743 → 0.0030** (약 99.95% 감소) |

<img src="images/loss_tiny_batch.png" alt="Tiny-batch overfit의 저장된 5개 loss 측정점" width="650">

고정된 작은 batch에 대한 암기를 통해 전체 모델의 학습 가능 여부 확인. 실제 데이터에서의 일반화 성능은 별도 실험 필요

---

## 4. 규모별 실행 및 결과 분석 ⭐

### 4.1 Smoke · Light · Basic 실행 조건 및 결과

- 실행 환경: CUDA · NVIDIA GeForce RTX 5070 Ti Laptop GPU · Python 3.12.16 · PyTorch 2.14.1+cu130
- NSMC 리뷰 기반 세 규모 모두 설정한 pretraining epoch 및 텍스트 생성·감성 분류 실행 완료

| Pretraining 설정 | Smoke | Light | Basic |
|---|---:|---:|---:|
| Train text (자) | 5,000 | 100,000 | 1,378,687 |
| Validation text (자) | 1,000 | 10,000 | 121,314 |
| Vocabulary / Context | 300 / 32 | 1,000 / 64 | 3,000 / 128 |
| Embedding / Heads / Blocks | 64 / 4 / 2 | 128 / 4 / 2 | 192 / 6 / 4 |
| Parameters | 140,160 | 660,224 | 2,954,112 |
| Batch size | 4 | 8 | 16 |
| Epoch / Steps | 1 / 67 | 5 / 800 | 2 / 784 |
| Train / validation samples | 270 / 55 | 1,282 / 128 | 6,281 / 557 |
| 전체 학습 input tokens | 8,576 | 409,600 | 1,605,632 |

<details>
<summary>실행 시간 및 평가 조건</summary>

| Run | 정기 evaluation<br>step | 마지막 평가까지<br>input tokens | 기록된 소요 시간 |
|---|---|---:|---|
| Smoke | 0, 20, 40, 60 | 7,808 | BPE 학습 0.08초 |
| Light | 0~700 (100 간격) | 358,912 | Encoding 10.8초 · 학습 5초 |
| Basic | 0, 200, 400, 600 | 1,230,848 | BPE training 847초<br>Encoding 432초 |

Loss 기록 범위: 첫 update 직후부터 마지막 정기 evaluation까지 (최종 checkpoint 전체 평가와 구분)

</details>

### 4.2 Loss Curve 및 학습 결과 분석

| Loss 변화 | Smoke | Light | Basic |
|---|---:|---:|---:|
| Train | 5.750 → 4.556 | 7.094 → 5.459 | 8.161 → 6.740 |
| Validation | 5.802 → 4.434 | 7.063 → 5.632 | 8.162 → 6.805 |

<img src="images/loss_all_runs.png" alt="Smoke, Light, Basic pretraining의 train·validation loss curve. 규모별 Y축 범위가 다름" width="100%">

- 세 규모 모두 Train·Validation Loss 감소. 실제 리뷰 데이터에 대한 next-token 학습 진행 확인
- Vocabulary 크기와 token 단위가 달라 절대 loss의 직접 비교는 어려움. 균등 예측 기준 `ln(V)`: Smoke 5.70 / Light 6.91 / Basic 8.01. 그래프의 Y축 범위도 규모별로 다름
- 모델 크기, 데이터, vocabulary, 학습량이 동시에 변경되어 개별 요소의 효과는 분리하지 못함

### 4.3 Text Generation 및 Sentiment Classification

#### Text Generation

동일 prompt `이 영화는`에 대한 각 규모의 마지막 pretraining greedy generation 출력 (노트북 저장 결과).

| Run | 생성 결과 | 관찰 |
|---|---|---|
| Smoke | 이 영화는� �������� ��� ������ ������������������������������� | Prompt 복원은 가능하나 생성 구간의 대부분이 UTF-8 대체 문자. 유효한 한글 단어 생성에 어려움 |
| Light | 이 영화는건가 있는건다...<br>이 있는건지이 있는 99. 90년<br>정말 정말 정말 정말 정말 정말 정말� 정말 ㅋㅋ 정말 업이 없는 | `있는`, `정말`, `ㅋㅋ` 등 리뷰에서 자주 쓰이는 표현 등장. 동일 단어 반복 및 문맥 연결 부족 |
| Basic | 이 영화는 나서 이러운영화.. 이러운건이 가는 드라마이 가는 드라마<br>내가 본거라. 이러운영화..정말 이러가는 드라마.. 이러운가... 이러운건이 가는 드라마 | `영화`, `드라마`, `내가 본` 등 리뷰와 관련된 단어 및 구절 생성. UTF-8 대체 문자 미출현. 다만 비문과 유사 구절 반복으로 완결된 문장 생성에는 한계 |

- `�`: 생성된 byte sequence의 UTF-8 decoding 실패를 나타내는 대체 문자
- Smoke는 vocabulary 대부분이 단일 byte token으로, 올바른 한글 byte sequence 생성에 어려움. Light·Basic에서는 더 긴 merge token을 사용할 수 있어 단어와 구절 형태가 나타남
- 세 규모의 모델 크기, 학습 데이터 및 vocabulary가 함께 달라지므로 생성 결과 차이를 특정 요인 하나의 효과로 해석하기는 어려움

<details>
<summary>Basic: Generation 방식별 출력 (동일 prompt·checkpoint, 새 token 40개)</summary>

| 방식 | 저장된 출력 |
|---|---|
| Greedy | 이 영화는 나서 이러운영화.. 이러운건이 가는 드라마이 가는 드라마 내가 본거라. 이러운영화..정말 이러가는 드라마.. 이러운 |
| `T=0.8` | 이 영화는 다르�기에 마지막 살필요없다. 모두해라.형영화있다.는 좋고요. 느껴켜도 최고^^ 없다이게 자기 생당은 어울는 모든 백감 |
| `T=0.8, top-k=20` | 이 영화는... 그영화라고, 한다 너무 좋네요.. 개기서 나고 그때도 한 사람인도.. 그냥 봤지만.. 어른다 그냥 한마디로도 자꾸 한나의 |

`model.eval()` 상태에서 생성 방식만 변경

</details>

#### Sentiment Classification

| 결과 | Smoke | Light | Basic |
|---|---:|---:|---:|
| Train accuracy (80개) | 45.00% | 68.75% | 71.25% |
| Validation accuracy (320개) | **49.06%** (157/320) | **56.56%** (181/320) | **59.69%** (191/320) |
| Train loss | 0.710 → 0.693 | 0.797 → 0.534 | 0.730 → 0.570 |
| Validation loss | 0.698 → 0.695 | 0.782 → 0.703 | 0.735 → 0.674 |

- Smoke는 이진 분류의 무작위 예측 수준에 근접. Light·Basic에서 정확도 개선 관찰
- Basic 역시 validation accuracy 약 60% 수준으로, 추가 개선 실험 진행

<details>
<summary>Fine-tuning 설정 및 예측 예시</summary>

| Backbone | Train / validation<br>리뷰 수 | Max<br>tokens | Epoch | Trainable / total<br>parameters |
|---|---:|---:|---:|---:|
| Smoke | 2,000 / 500 | 32 | 2 | 50,050 / 121,090 |
| Light | 4,000 / 800 | 64 | 3 | 198,402 / 532,482 |
| Basic | 4,000 / 800 | 128 | 3 | 445,058 / 2,378,498 |

공통 설정: AdamW, lr `5e-4`, weight decay `0.1`, train batch 16, validation batch 64. Loss는 50 steps 간격으로 각각 5 batches 평가. Accuracy는 마지막 epoch의 train 80개와 validation 앞 320개 기준.

| 리뷰 | 정답 | Light | Basic |
|---|---|---|---|
| 개재미없다. 감독의 연출력의 한계 | 부정 | 긍정 | 긍정 |
| 이제서야 보게된 대 명작 연출미가 정말 훌륭하다!!!!!!!! | 긍정 | 긍정 | 부정 |
| 소주미라클을 만들어라 | 부정 | 긍정 | 부정 |
| 귀여운 캐릭터들도 많이 나와서 보러 가야 겠어요.. | 긍정 | 긍정 | 부정 |
| 블랙 코미디가 싫어요. | 부정 | 긍정 | 긍정 |

</details>

### 4.4 추가 개선 실험 및 한계 ⭐

#### 문제: Basic 감성 분류 정확도가 낮은 이유는 무엇인가?

기존 Basic 모델(사전 학습 2 epoch, 일부 층만 fine-tuning)의 감성 분류 정확도는 약 60%. 개선 실험에 앞서 동일한 validation 리뷰 800개 전체에서 Baseline 재평가 (4.3절의 320개 평가와 구분).

| 비교 기준 | Accuracy | Validation loss |
|---|---:|---:|
| 모든 리뷰를 부정으로 예측 (다수 클래스 기준) | 51.75% (414/800) | — |
| 기존 Basic 모델 | 59.50% (476/800) | 0.6905 |

낮은 분류 정확도의 원인을 확인하기 위해 분류 학습 데이터, Backbone의 사전 학습량, fine-tuning 범위를 각각 변경. 동일한 validation 리뷰 800개 및 seed 42 기준 비교.

| 변경한 조건 | Validation accuracy | 관찰 |
|---|---:|---|
| 기존 Basic (Baseline)<br>사전 학습 2 epoch · 일부 층만 학습 | 59.50% | 비교 기준 |
| 분류 학습 데이터 확대<br>리뷰 4,000 → 8,000개 | 59.75% (+0.25%p) | 정답 2개 증가에 그쳐 확대 효과 확인 어려움 |
| Backbone 사전 학습 연장<br>2 → 4 epoch | 63.00% (+3.50%p) | 사전 학습량 증가에 따른 정확도 개선 |
| Fine-tuning 범위 확대<br>일부 층 → 전체 층 (lr `5e-4`) | 65.25% (+5.75%p) | 동결된 parameter까지 학습했을 때 정확도 개선 |

Pretraining 연장 및 전체 fine-tuning에서 각각 개선 확인. 두 변경을 함께 적용하여 seed 3개(42, 0, 1)로 재검증

<img src="images/%EC%82%AC%EC%A0%84%ED%95%99%EC%8A%B5%20%EC%86%90%EC%8B%A4%EA%B3%BC%20%EA%B0%90%EC%84%B1%20%EB%B6%84%EB%A5%98%20%EC%84%B1%EB%8A%A5%20%EB%B9%84%EA%B5%90.png" alt="Basic 후속 실험: Pretraining epoch별 LM validation loss와 3개 seed 분류 accuracy" width="900">

| 설정 | Validation accuracy (평균) | Classification validation loss (평균) |
|---|---:|---:|
| Baseline (2 epoch, 부분 FT) | 59.46% | 0.6898 |
| 4 epoch + 전체 FT | 65.04% | 0.6544 |
| 8 epoch + 전체 FT | **67.17%** | 0.6621 |
| 12 epoch + 전체 FT | 64.92% | 0.6852 |
| 16 epoch + 전체 FT | 66.42% | 0.7154 |

최고 validation accuracy는 **59.46% → 67.17% (+7.71%p)**. 
- 8 epoch 이후에도 train loss는 감소했으나 LM validation loss는 거의 정체, 분류 정확도도 64.92~67.17% 범위에서 추가 개선 없음
- 8·12·16 epoch 간 차이는 seed별 편차와 비슷한 수준으로, 특정 epoch의 우위로 해석하지 않음
- 동일 데이터의 반복 학습만으로는 일반화 성능 개선에 한계가 있는 것으로 관찰
- 더 다양한 pretraining 데이터 확보를 개선 후보로 판단 (데이터 양과 모델 크기의 개별 효과는 미검증)

<details>
<summary>상세 ① Pretraining 2 → 4 epoch</summary>

기존 checkpoint의 model 및 AdamW 상태 복원 후 784 steps 추가 학습. Train data, vocabulary, batch size, lr 동일, seed 42로 재설정.

<img src="images/loss_basic_4epochs.png" alt="Basic pretraining 2에서 4 epoch까지의 loss" width="700">

| Pretraining | 누적 optimizer<br>steps | 전체 LM<br>validation loss |
|---|---:|---:|
| 2 epoch | 784 | 6.3793 |
| 4 epoch | 1,568 | 5.7354 |

동일 validation 557 samples / 71,296 target tokens 기준으로 0.6439 감소. 정기 evaluation(10 batches)과 최종 checkpoint 전체 평가 구분.

| Prompt | `�` 개수<br>(2 → 4 epoch) | 3-gram 반복<br>(2 → 4 epoch) |
|---|---:|---:|
| 이 영화는 | 0 → 0 | 8 → 13 |
| 배우들의 연기가 | 0 → 0 | 10 → 3 |
| 다시 보고 싶은 | 0 → 0 | 8 → 1 |

Greedy 40 tokens 기준 prompt 3개 중 2개에서 반복 감소.

</details>

<details>
<summary>상세 ② Classification train 리뷰 확대</summary>

동일 Basic 2 epoch checkpoint, seed, lr, batch size, 3 epoch, validation 800개로 비교. Train 리뷰 8,000개는 기존 4,000개 포함. 데이터 증가에 따라 optimizer steps도 증가.

| Train 리뷰 | Steps | 정답 수 | Accuracy | Validation loss |
|---|---:|---:|---:|---:|
| 4,000 | 750 | 476/800 | 59.50% | 0.6905 |
| 8,000 | 1,500 | 478/800 | 59.75% | 0.6938 |

오답 → 정답 102개, 정답 → 오답 100개. 이번 조건에서는 데이터 확대 효과 확인 어려움. Validation 800개는 부정 414개·긍정 386개.

</details>

<details>
<summary>상세 ③ 분류 원인 진단 및 seed별 결과</summary>

| 가설 | 검증 방법 |
|---|---|
| Backbone 표현 품질 부족 | 더 오래 pretraining한 checkpoint 적용 |
| 학습 가능 범위 제한 | 전체 parameter의 freeze 해제 |

공통 조건: train 리뷰 4,000개, classification 3 epoch, validation 800개. 전체 fine-tuning: 실험 셀에서 `prepare_for_classification` 호출 후 모든 parameter를 학습 가능하게 설정 (과제 함수 변경 없음).

| Seed 42 설정 | Trainable<br>parameters | Accuracy | Validation<br>loss |
|---|---:|---:|---:|
| Baseline | 445,058 | 59.50% | 0.6905 |
| 4 epoch, 부분 FT | 445,058 | 63.00% | 0.6705 |
| 2 epoch, 전체 FT<br>lr `5e-4` | 2,378,498 | 65.25% | 0.6336 |
| 2 epoch, 전체 FT<br>lr `1e-4` | 2,378,498 | 63.13% (요약 출력 기준) | 0.6673 |

동일 validation 리뷰에서 Baseline 대비 예측 변화:

| 설정 | 오답 → 정답 | 정답 → 오답 | McNemar p<br>(연속성 보정) |
|---|---:|---:|---:|
| 4 epoch, 부분 FT | 103 | 75 | ≈ 0.04 |
| 2 epoch, 전체 FT<br>lr `5e-4` | 145 | 99 | ≈ 0.004 |
| 2 epoch, 전체 FT<br>lr `1e-4` | 96 | 67 | ≈ 0.03 |

Validation 800개, accuracy 60% 근처에서 단순 표준오차는 약 1.7%p. 단일 seed 비교의 변동성을 고려하여 동일 리뷰의 예측 변화 수에 대한 McNemar 검정(연속성 보정) 수행. p 값은 노트북 출력 기반 별도 계산. 최종 비교에는 seed 3개 평균 사용.

| 설정 | Seed 42 | Seed 0 | Seed 1 | 평균 |
|---|---:|---:|---:|---:|
| Baseline | 59.50% | 59.87% | 59.00% | 59.46% |
| 4 epoch + 전체 FT | 64.75% | 63.63% | 66.75% | 65.04% |
| 8 epoch + 전체 FT | 66.75% | 67.12% | 67.62% | 67.17% |
| 12 epoch + 전체 FT | 63.50% | 64.63% | 66.62% | 64.92% |
| 16 epoch + 전체 FT | 66.62% | 66.12% | 66.50% | 66.42% |

Seed별 값은 노트북 요약 출력 기준. Seed 42에서 4 epoch + 전체 FT(64.75%)의 정확도는 2 epoch + 전체 FT(65.25%)보다 낮음. 두 변경을 결합하더라도 항상 추가 개선이 나타나는 것은 아님.

</details>

<details>
<summary>상세 ④ Pretraining 연장과 한계</summary>

| Pretraining | 누적<br>steps | Train loss<br>(10 batches) | Validation loss<br>(10 batches) | 전체 LM<br>validation loss |
|---|---:|---:|---:|---:|
| 2 epoch | 784 | — | — | 6.3793 |
| 4 epoch | 1,568 | — | — | 5.7354 |
| 8 epoch | 3,136 | 5.182 | 5.537 | 5.4984 |
| 12 epoch | 4,704 | 4.931 | 5.482 | 5.4598 |
| 16 epoch | 6,272 | 4.725 | 5.472 | 5.4522 |

같은 train data, batch size, lr, seed 42 조건에서 4 epoch씩 이어서 학습. Train·validation loss(10 batches)는 각 구간 마지막 정기 평가, 전체 validation loss는 71,296 target tokens 기준.

- Pretraining 데이터 확대 및 block 수 변경 실험은 미수행
- 마지막 non-pad 위치만 읽는 분류 방식은 과제 요구사항에 따라 유지 (대안 미검증)
- Basic의 기존 150만 자 내외 encoding 소요 시간 약 7분

실행 근거: [노트북](gpt-lab.ipynb)의 선택 실험 시나리오 1~7-2. Checkpoint: `data/basic_ckpt_{8,12,16}epochs.pth`.

</details>

---

## 5. 오류와 해결

### 안다빈

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| Smoke 생성 결과에 `�` 다수 출력 (오류 메시지 없음) | Smoke checkpoint, prompt `이 영화는`, greedy 40 tokens | 생성된 token을 bytes로 이으면 UTF-8로 완결되지 않는 byte sequence. 한글 한 글자(3 bytes) 중 일부만 생성 | Vocabulary 300개 대부분이 단일 byte token이라 모델이 올바른 byte 순서를 학습하지 못함. 구현 오류가 아닌 학습 규모의 한계 | Tokenizer round-trip으로 원문 복원, 생성 결과의 prompt 부분 정상 복원 확인 |
| Light 셀 간 greedy 출력 불일치 (오류 메시지 없음) | 같은 checkpoint, 같은 prompt·길이로 greedy 2회, `drop_rate=0.1` | Greedy 생성은 같은 입력에 같은 출력이어야 하는데 두 셀의 결과가 다름 | Training mode에서 dropout이 적용된 상태로 생성 | `model.eval()` 추가 후 두 셀의 greedy 출력 일치 확인 |

### 정승영

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| Day 4 전치 연산에서 `AttributeError` | 작은 Q·K 텐서로 점수 계산 | 점수 행렬을 만들기 전에 실패 | 메서드 이름을 `transport`로 잘못 입력 | `transpose`로 고친 뒤 어텐션 테스트 10개 통과 |
| Day 6 FFN에 정규화 전 입력 전달 | 배치 1개, 토큰 2개, 토큰당 성분 4개 | FFN 입력은 norm2 출력이어야 함 | self.ff(shortcut)으로 보관한 잔차를 넘김 | self.ff(x)로 수정. AI가 작은 입력에서 norm2 출력과 실제 FFN 입력이 같은지 비교했고, selfcheck 13개가 통과했다. |
| Day 7 `NameError: name 'F' is not defined` | `TestCalcLossBatch`에서 손실 계산 | 점수와 정답을 펼친 뒤 cross entropy 호출에서 중단 | `F` 별칭이 정의되지 않음 | `torch.nn.functional.cross_entropy`로 수정해 손실 테스트 3개 통과 |
| Day 8 Basic 백본의 입력 길이 한도 초과 | Basic 한도 128, 250토큰 입력, `max_length=200` | 모델에 전달하는 길이 ≤ 128 | 잘라낼 때만 백본 한도를 적용하고 패딩에는 요청 길이를 사용 | 자르기와 패딩에 같은 상한을 적용. 긴 입력과 짧은 입력의 회귀 테스트 통과 |

### 정승수

Day별 트러블슈팅 로그(`d2`~`d6_trouble_shot_log.md`, `dev/suu` 브랜치)를 기준으로 정리.

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| Day 2 `AssertionError: merge 순서가 다릅니다: [262, 104, 262, 101, 103]` | `TestTrain::test_merges_match_hand_calculation` | `self.merges`에는 병합한 pair 목록(`[(101, 101), (101, 102), (260, 261)]`)이 있어야 하는데 병합 후 token ID 목록이 저장됨 | `merge_pair`의 반환값(병합 후 ids)을 `self.merges`에 대입 | `self.merges.append(tok_pair)`로 수정하고 `ids`는 새 목록으로 교체. 동률 처리 수정 후 병합 순서 테스트 통과 |
| Day 2 `AssertionError: merge 순서가 다릅니다: [(101, 101), (260, 101), (261, 102)]` | 같은 테스트, 첫 병합 이후 | `(260, 101)`과 `(101, 102)`의 빈도가 같으면 첫 ID가 작은 `(101, 102)`를 골라야 함 | `max(counts, key=counts.get)`에 동률 규칙이 없음 | 정렬 기준을 (빈도 내림차순, 첫 ID, 두 번째 ID)로 변경. `test_merges_match_hand_calculation` 통과 |
| Day 2 `AssertionError: assert [202, 203, 521] == [b'aa', b'ab', b'aaab']` | `TestTrain::test_new_token_bytes_and_ids` | 새 token에 bytes가 아닌 정수가 등록됨 | 두 token ID를 더함 (`101 + 101 = 202`) | `id_to_token`으로 각 ID의 bytes를 조회해 연결. 수정 후 테스트 재실행 결과는 로그에 기록 없음 |
| Day 3 `test_target_is_input_shifted_by_one` 실패 (`_ds(100, 8, 8)[0]`에서 중단) | token 100개, `max_length=8`, `stride=8` | `self.input_ids`가 샘플 리스트가 아니라 마지막 tensor 하나로 교체됨 | 반복마다 tensor를 대입해 이전 샘플을 덮어씀 | `append`로 샘플을 누적. 제공 Dataset 테스트 통과 |
| Day 3 target 시작 위치 오류 (오류 메시지 없음) | `max_length=8`, `stride=4` | target은 input보다 항상 한 칸 뒤에서 시작해야 함 | target 이동량에 `stride`를 사용 | target 시작을 `st + 1`로 바꾸고 `stride`는 다음 샘플 시작점 이동에만 사용. 제공 Dataset 테스트 통과 |
| Day 3 테스트 통과 후 짧은 target 생성 (오류 메시지 없음) | token 10개, `max_length=8`, `stride=2` | `st=2`에서 input 8개, target 7개 | 종료 조건에 샘플 길이가 아닌 `stride`를 사용 | 조건을 `st + max_length < len(token_ids)`로 변경. 수정 후 테스트 재실행 결과는 로그에 기록 없음 |
| Day 5 wrapper에서 `torch.cat`에 tensor가 아닌 값 전달 | `return_attention_weights=True`로 head 호출 | 목록 원소가 tensor가 아닌 `(context, weight)` 튜플 | 반환 옵션에 따라 반환값이 튜플로 바뀜 | context와 weight를 별도 목록에 모아 각각 `cat`, `stack`. Attention 테스트 46 passed, 1 skipped (Mac 환경 CUDA 테스트 skip) |
| Day 6 FFN이 attention 결과를 받지 못함 (오류 메시지 없음) | `TransformerBlock.forward` 코드 검토 | 두 번째 경로의 입력은 첫 번째 경로의 결과여야 함 | `norm2`에 원래 입력 `x`를 전달 | `norm2(t_reslt)`로 수정한 코드 확인. 이 확인 과정에서는 테스트 미실행 |

## 6. 참고와 AI 사용

### 안다빈

| 출처 | 참고한 내용 | 먼저 실행한 것 | 검증 근거 |
|---|---|---|---|
| 교재 2.6절 | Sliding-window Dataset | 교재 구조로 구현 | Dataset test와 input·target shift 확인 |
| AI | `�` 원인, initial loss 해석 | Generation과 initial loss 점검 셀 실행 | Tokenizer round-trip, loss test, causal mask 실험 확인 |
| AI | REPORT 정리, 그래프, Basic 후속 실험 | 기본 노트북 실행 결과와 checkpoint 확보 | 저장 출력과 표·그래프 수치 대조, validation 범위 확인 |

### 정승영

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| ChatGPT · Day 4 | Q·K의 행과 열, 마스크와 스케일링의 역할을 문답으로 학습하고 실험 코드와 보고서 정리를 도움받았다. | 단일 헤드 어텐션 함수를 작성하고 단위 테스트를 실행했다. | WSL에서 마스크 전후 가중치, 미래 입력 변경 전후 출력, 스케일링 전후 가중치를 직접 비교했다. |
| ChatGPT · Day 5 | 축의 의미와 순서, Day 4 함수 호출, 출력 투영층, `reshape`와 `view`의 차이를 그림과 문답으로 확인하고 코드 주석 정리를 도움받았다. | 객관식 힌트를 바탕으로 `forward`를 직접 작성했다. 반환값에 밑줄이 표시된 뒤 빠진 Day 4 함수 호출을 추가했다. | WSL의 `mini-gpt` 환경에서 Day 5 Unit 테스트와 selfcheck를 직접 실행했다. |
| ChatGPT · Day 6 | shape와 keepdim, 두 잔차 경로, 변수 x의 갱신을 문답으로 확인하고 주석과 기록 정리를 도움받았다. | LayerNorm, FeedForward, TransformerBlock을 직접 작성했다. 코드 검토 후 FFN에 넘길 값을 직접 수정했다. | Windows와 WSL에서 LayerNorm 테스트를 실행했고, WSL에서 FeedForward와 TransformerBlock 단위 테스트를 직접 실행했다. |
| ChatGPT · Day 7 | logits 축, 위치 번호의 장치, 생성에서 마지막 위치를 고르는 이유, cross entropy와 tiny-batch 결과를 문답으로 학습했다. 실행 로그 해석과 주석 정리를 도움받았다. | 세 함수를 작성했고 `F` 오류를 직접 수정했다. | WSL에서 Day 7 selfcheck를 실행하고 VS Code에서 tiny-batch, CUDA Smoke 학습과 greedy 생성을 실행했다. |
| ChatGPT · Day 8 | 개념 문답 후 사용자 요청에 따라 분류 TODO 두 개와 한국어 주석을 작성했다. 길이 상한 수정, 회귀 테스트, 실습 실행 및 보고서를 맡았다. | 사용자는 분류 출력 크기와 파라미터 동결을 문답으로 확인했다. | AI가 전체 테스트와 실제 학습 결과를 확인했다. 검증 손실·정확도, 패딩 불변성, 생성 길이를 기록했다. |

### 정승수

| 출처 | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| AI · Day 2 | `get_pair_counts`를 한 번 순회로 바꾸는 방법, `ids`와 `merges`의 역할, 동률 처리 정렬식, token ID와 bytes의 차이. `merges.append`와 정렬식 변경은 요청에 따라 AI가 직접 반영 | 인접 pair를 두 번 순회해 세는 방식을 구상하고 `train`을 작성 | 실패 로그와 작은 예시로 확인, 병합 순서 단일 테스트 실행 |
| AI · Day 3 | 정답 대신 질문으로 디버깅 요청. 대입과 누적의 차이, 슬라이싱 동작, target 이동량과 stride의 차이. 종료 조건은 AI 코드 제안을 반영 | `GPTDatasetV1`을 직접 작성하고 수정 | 제공 Dataset 테스트 실행, token 10개·`max_length=8`·`stride=2` 반례로 종료 조건 오류 확인 |
| AI · Day 4 | Q·K·V와 `(B, H, T, D)` 축의 의미, dropout 적용 방식, scaling과 반환값 오류 | `scaled_dot_product_attention` 작성 | Attention 테스트 실행 (결과는 로그에 기록 없음) |
| AI · Day 5 | 두 클래스의 생성자·학습용 TODO·wrapper 전용 테스트를 AI가 제공. `src/attention.py`의 `forward`는 직접 적은 단계별 주석을 기준으로 AI에 구현 요청 | Wrapper의 `forward`를 직접 작성하고 반환값·축·head의 의미를 질문하며 수정 | Attention 테스트와 wrapper 테스트 함께 실행, 46 passed, 1 skipped |
| AI · Day 6 | 완성된 설명 대신 한 질문씩 구현의 논리 근거를 묻도록 요청. 평균 shape, `scale`·`shift` parameter 수, GELU와 residual의 역할 | `LayerNorm`, `FeedForward`, `TransformerBlock`을 직접 작성 | FFN 입력 수정을 코드에서 확인 (테스트 미실행) |

## 7. 회고

### 안다빈

- 이해한 개념:
  - Causal mask는 attention matrix의 대각선 위가 0인지에 더해, 미래 token을 바꿔도 과거 위치의 출력이 그대로인지로 검증 가능
  - Tiny-batch overfit은 일반화 성능이 아니라 forward → loss → backward → optimizer update 경로가 연결되어 있는지 확인하는 검증
  - Validation 800개 규모에서는 단일 seed 비교의 변동성이 커서, seed 여러 개의 평균과 같은 리뷰의 예측 변화 수로 함께 판단해야 함
- 남은 질문:
  - 8 epoch 이후 분류 성능 정체의 원인이 pretraining data 양인지 모델 크기인지 (미검증)
  - 마지막 non-pad 위치 대신 전체 token 표현을 활용하면 분류 성능이 달라지는지 (미검증)
  - Pretraining loss가 감소한 뒤에도 prompt에 따라 generation 반복 양상이 다른 이유
- 다시 구현할 때 확인할 것:
  - Head 결합 시 `transpose` 후 `contiguous()` 적용
  - Generation과 평가 전 `model.eval()` 호출
  - 분류 logits는 마지막 non-pad 위치에서 선택
  - 설정 비교 실험은 처음부터 seed 여러 개로 실행

### 정승영

- 사전 학습과 감성 분류는 GPT 백본을 재사용하며, 각 작업에 필요한 위치와 정답을 골라 손실을 계산한다.
- 작은 배치 반복은 학습 경로를 확인하고, 분류 성능은 따로 둔 검증 리뷰에서 측정했다.
- 재구현할 때 어휘 크기, 위치 인덱스 장치, 유효 입력 길이, 점수와 라벨의 축을 먼저 점검한다.

### 정승수

- 이해한 개념:
  - target의 한 칸 이동은 다음 token 예측이라는 학습 목표이고, stride는 다음 샘플의 시작점까지 이동하는 거리로 서로 다른 개념
  - Multi-head attention은 입력 token을 나누는 것이 아니라 전체 입력을 서로 다른 Q·K·V 가중치로 투영하는 구조. Head로 나눠도 주요 산술 연산량은 wrapper 방식과 같고, 차이는 반복 호출을 큰 행렬 연산으로 묶는 데 있음
  - LayerNorm은 token 하나의 feature 축에서만 정규화하며, `scale`·`shift`는 원래 벡터를 복원하는 값이 아니라 필요한 크기와 위치를 feature별로 다시 학습하는 값
- 남은 질문:
  - Wrapper와 head 배치 처리 구현에 같은 가중치를 넣었을 때 출력과 gradient가 같은지, 실제 실행 속도는 몇 개의 head부터 차이가 나는지 (후속 실험 미진행)
- 다시 구현할 때 확인할 것:
  - 제공 테스트를 통과해도 `stride`와 `max_length`가 다른 작은 반례로 경계 조건 확인
  - 초기화 한 줄만 보지 말고 그 뒤에 실행되는 코드까지 따라가기
  - 축을 줄였을 때의 shape와 학습 parameter 개수를 직접 세보기
  - 두 번째 residual 경로의 입력이 첫 번째 경로의 결과인지 확인
