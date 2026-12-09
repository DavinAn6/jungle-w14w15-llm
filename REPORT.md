# REPORT — mini GPT LLM 구현

- NSMC 리뷰 기반 GPT 학습
- Smoke·Light·Basic에서 text generation과 sentiment classification 실행
- Basic pretraining 연장 후 validation loss 감소
- Classification train data 2배 확대 후 accuracy 차이는 리뷰 2개로, 확대 효과는 확인되지 않음
- Basic classification 원인 진단: 전체 fine-tuning과 pretraining 8 epoch 적용 후 validation accuracy 59.46% → 67.17% (seed 3개 평균)
- Pretraining 8 epoch 이후 validation loss 정체. 현재 backbone의 한계는 pretraining data 양으로 판단
- 실행 근거 [노트북](gpt-lab.ipynb) · 전체 출력과 구현 상세 `04 GPT — 진행 상황과 작업 기록.md`

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| 302 | 2팀 | 안다빈, 정승영, 정승수 | LMS 기준 Day별 구현, 대면 코어타임으로 리뷰 |

## 1. 전체 흐름

```text
Pretraining
  NSMC 리뷰 → Byte-level BPE → Next-token Dataset (input, target)
  input → Token + position embedding → Causal Transformer blocks → LM head → logits
  logits + target → Next-token loss → Parameter update → Checkpoint

Pretrained checkpoint
  ├─ Text generation → Prompt → GPT + LM head → 마지막 위치의 token 선택·추가
  └─ Sentiment classification → 리뷰 → GPT + classification head → 마지막 non-pad 위치에서 분류
```

- Smoke tensor trace의 입력 조건은 batch size 2, sequence length 8.

| 지점 | Tensor shape | 관찰 |
|---|---|---|
| input token ID | `(2, 8)` | 리뷰 조각 2개, 각각 8 tokens |
| token embedding | `(2, 8, 64)` | token별 벡터 |
| position embedding | `(8, 64)` | batch 전체에 같은 위치 벡터를 더함 |
| 합산 → block 0 → block 1 → `final_norm` | 각 `(2, 8, 64)` | token별 표현 크기 유지 |
| `out_head` | `(2, 8, 300)` | 각 위치의 token 300개에 대한 logits |

## 2. 핵심 구현

- Byte-level BPE에서 가장 자주 나오는 token pair를 merge하고, `encode`에서 같은 merge 순서 적용
- `GPTDatasetV1`에서 input보다 한 token 뒤로 target을 설정해 각 위치의 next-token prediction에 사용
- Token embedding과 position embedding을 더해 model input 구성
- Causal mask로 현재·이전 token만 참조하도록 제한
- Multi-head attention에서 `view → transpose` 순서로 head 분리
- Transformer block의 attention과 FeedForward에 pre-LayerNorm과 residual connection 적용
- Attention은 token 사이의 정보를 결합하고, FeedForward는 각 token을 독립적으로 변환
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
| Greedy generation | Prompt 4 tokens → 전체 44 tokens | 매 step에서 최근 최대 32 tokens만 model에 입력 |

### Day별 test

| 범위 | 통과 수 |
|---|---:|
| Day 2 · BPE | 17 |
| Day 3 · Dataset | 6 |
| Day 4 · Single-head attention | 10 |
| Day 5 · Multi-head attention | 12 |
| Day 6 · LayerNorm, FeedForward, TransformerBlock | 13 |
| Day 7 · GPT model, loss, generation (Day 6 포함) | 28 |
| Day 8 · sentiment classification | 11 |
| 전체 (중복 제외) | 84 |

## 4. 규모별 실행

### 4.1 Pretraining

- Smoke·Light·Basic 모두 CUDA에서 설정한 epoch 완료. [설정](src/configs.py) · [실행 로그](gpt-lab.ipynb)

#### Model과 data 설정

| Run | Vocab / context length | Embedding / heads / blocks | Parameters | Batch size | Epoch / optimizer steps |
|---|---:|---:|---:|---:|---:|
| Smoke | 300 / 32 | 64 / 4 / 2 | 140,160 | 4 | 1 / 67 |
| Light | 1,000 / 64 | 128 / 4 / 2 | 660,224 | 8 | 5 / 800 |
| Basic | 3,000 / 128 | 192 / 6 / 4 | 2,954,112 | 16 | 2 / 784 |

| Run | Train / validation text(자) | Train / validation samples | 전체 training input tokens | 기록된 소요 시간 |
|---|---:|---:|---:|---|
| Smoke | 5,000 / 1,000 | 270 / 55 | 8,576 | — |
| Light | 100,000 / 10,000 | 1,282 / 128 | 409,600 | Encoding 10.8초 · 학습 5초 |
| Basic | 1,378,687 / 121,314 | 6,281 / 557 | 1,605,632 | BPE training 847초 · encoding 432초 |

#### Loss 결과

| Run | Evaluation steps | 마지막 평가까지 input tokens | Train loss 처음 → 마지막 | Validation loss 처음 → 마지막 |
|---|---|---:|---:|---:|
| Smoke | 0, 20, 40, 60 | 7,808 | 5.750 → 4.556 | 5.802 → 4.434 |
| Light | 0~700 (100 간격) | 358,912 | 7.094 → 5.459 | 7.063 → 5.632 |
| Basic | 0, 200, 400, 600 | 1,230,848 | 8.161 → 6.740 | 8.162 → 6.805 |

- Loss 기록 범위는 첫 update 직후부터 마지막 정기 evaluation까지.
- Vocabulary size 차이를 고려해 각 run 내 loss 추세 비교.
- Basic loss가 Light보다 큰 원인은 높은 균등 예측 기준선(`ln(3000) ≈ 8.0` vs `ln(1000) ≈ 6.9`)과 token당 더 많은 글자 수. 기준선 대비 감소폭은 2 epoch에서 비슷(약 1.2 vs 1.3)하고 4 epoch에서 약 2.3.

![Smoke pretraining loss. Step 0~60의 train·validation loss](images/loss_smoke.png)

![Light pretraining loss. Step 0~700의 train·validation loss](images/loss_light.png)

![Basic pretraining loss. Step 0~600의 train·validation loss](images/loss_basic.png)

### 4.2 Text generation

- 동일 prompt `이 영화는`에 대한 greedy generation 비교.

| Run | Greedy 출력 일부 | 관찰 |
|---|---|---|
| Smoke | `이 영화는� �������� ��� ������ …` | Prompt 복원, 생성 구간에 `�` 다수 출현 |
| Light | `이 영화는건가 있는건다... 이 있는건지이 있는 99. 90년 정말 정말 정말 …` | 리뷰 표현 등장과 단어 반복 |
| Basic | `이 영화는 나서 이러운영화.. 이러운건이 가는 드라마 …` | 리뷰 표현 등장, 문장 연결은 어색함 |

- `�`는 한국어 한 글자(UTF-8 3 bytes)의 일부 byte만 담은 token이 이어지지 못해 decode에 실패한 자리. Vocab 300인 Smoke는 token 대부분이 단일 byte라 빈번하고, Basic greedy 출력에서는 0개.

#### Basic의 generation 방식 비교

- 동일 prompt와 checkpoint에 `model.eval()` 적용. 방식마다 새 token 40개 생성.

| 방식 | 저장된 Basic 출력 |
|---|---|
| Greedy | `이 영화는 나서 이러운영화.. 이러운건이 가는 드라마이 가는 드라마 내가 본거라. 이러운영화..정말 이러가는 드라마.. 이러운` |
| `T=0.8` | `이 영화는 다르�기에 마지막 살필요없다. 모두해라.형영화있다.는 좋고요. 느껴켜도 최고^^ 없다이게 자기 생당은 어울는 모든 백감` |
| `T=0.8, top-k=20` | `이 영화는... 그영화라고, 한다 너무 좋네요.. 개기서 나고 그때도 한 사람인도.. 그냥 봤지만.. 어른다 그냥 한마디로도 자꾸 한나의` |

### 4.3 Sentiment classification

- 공통 설정은 AdamW learning rate `5e-4`, weight decay `0.1`, train batch size 16, validation batch size 64.

#### Fine-tuning 설정

| Backbone | Train / validation 리뷰 | Max tokens | Epoch | Trainable / total parameters |
|---|---:|---:|---:|---:|
| Smoke | 2,000 / 500 | 32 | 2 | 50,050 / 121,090 |
| Light | 4,000 / 800 | 64 | 3 | 198,402 / 532,482 |
| Basic | 4,000 / 800 | 128 | 3 | 445,058 / 2,378,498 |

#### Loss와 accuracy

- Loss는 50 steps 간격으로 train·validation 각각 5 batches 평가.
- Accuracy는 마지막 epoch의 train 리뷰 80개와 validation 리뷰 앞 320개에서 계산.

| Backbone | Train loss 처음 → 마지막 | Validation loss 처음 → 마지막 | Train accuracy | Validation accuracy |
|---|---:|---:|---:|---:|
| Smoke | 0.710 → 0.693 | 0.698 → 0.695 | 45.00% | 49.06% (157/320) |
| Light | 0.797 → 0.534 | 0.782 → 0.703 | 68.75% | 56.56% (181/320) |
| Basic | 0.730 → 0.570 | 0.735 → 0.674 | 71.25% | 59.69% (191/320) |

#### Validation 리뷰 앞 5개의 예측 예시

| 리뷰 | 정답 | Light | Basic |
|---|---|---|---|
| 개재미없다. 감독의 연출력의 한계 | 부정 | 긍정 | 긍정 |
| 이제서야 보게된 대 명작 연출미가 정말 훌륭하다!!!!!!!! | 긍정 | 긍정 | 부정 |
| 소주미라클을 만들어라 | 부정 | 긍정 | 부정 |
| 귀여운 캐릭터들도 많이 나와서 보러 가야 겠어요.. | 긍정 | 긍정 | 부정 |
| 블랙 코미디가 싫어요. | 부정 | 긍정 | 긍정 |

### 4.4 Basic 후속 실험

| 실험 | 확인할 질문 | 바꾼 것 | 고정한 것 |
|---|---|---|---|
| Pretraining 2 → 4 epoch | Pretraining을 더 하면 validation loss와 generation 반복이 줄어드는지 | Epoch 2 → 4 (optimizer steps 784 → 1,568) | Train data, vocabulary, batch size, learning rate, seed 42 |
| Classification train 리뷰 4,000 → 8,000개 | Fine-tuning data를 늘리면 validation accuracy가 오르는지 | Train 리뷰 수 (optimizer steps 750 → 1,500) | 시작 checkpoint(Basic 2 epoch), epoch 3, seed, learning rate, batch size, validation 리뷰 800개 |
| Classification 원인 진단 | Accuracy가 낮은 원인이 backbone 품질인지, 학습 가능한 범위인지 | Backbone checkpoint(2·4·8·12·16 epoch), freeze 범위, learning rate, seed | Train 리뷰 앞 4,000개, epoch 3, batch size, validation 리뷰 800개 |

#### Pretraining 2 → 4 epoch

- 기존 checkpoint의 model weights와 AdamW 상태를 복원해 추가 학습.
- 4.1절의 Basic 마지막 loss는 step 600에서 평가한 validation 10 batches 기준. 이 표는 각 epoch의 최종 checkpoint를 동일 LM validation data 전체에서 평가한 결과.
- 결과: Validation loss 0.64 감소, prompt 3개 중 2개에서 반복 감소.

![Basic pretraining 2 → 4 epoch loss. 누적 step 0~1,568의 train·validation loss와 checkpoint별 전체 validation loss](images/loss_basic_4epochs.png)

- 선은 10 batches 기준 정기 평가, 검은 점은 checkpoint의 전체 validation 평가. 점선은 2 epoch checkpoint에서 재개한 지점.
- 4 epoch 끝까지 loss 감소가 이어져 2 epoch 시점의 Basic은 학습 부족 상태로 판단.

| Pretraining | 누적 optimizer steps | Validation samples / target tokens | Validation loss |
|---|---:|---:|---:|
| 2 epoch | 784 | 557 / 71,296 | 6.3793 |
| 4 epoch | 1,568 | 557 / 71,296 | **5.7354** |
| 차이 | +784 | 동일 | −0.6439 |

| Prompt | `�` 개수 (2 → 4 epoch) | 3-gram 반복 횟수 (2 → 4 epoch) |
|---|---:|---:|
| `이 영화는` | 0 → 0 | 8 → 13 |
| `배우들의 연기가` | 0 → 0 | 10 → 3 |
| `다시 보고 싶은` | 0 → 0 | 8 → 1 |

- 같은 prompt별로 greedy 40 tokens 생성. 연속 3 tokens 조합의 재등장 횟수로 반복 비교.

#### Classification train 리뷰 4,000 → 8,000개

- 동일 Basic 2 epoch checkpoint에서 각각 시작해 같은 validation 리뷰 800개에서 평가.
- 8,000개는 baseline의 앞 4,000개를 포함. Validation 800개는 부정 414 · 긍정 386으로, 한 class만 예측하는 기준 accuracy는 51.75%.
- 결과: 두 classifier 모두 기준 accuracy보다 약 8%p 높고, 서로의 차이는 리뷰 2개.

| Train 리뷰 | Optimizer steps | Validation 정답 | Validation accuracy | Validation loss |
|---|---:|---:|---:|---:|
| 4,000 (baseline) | 750 | 476/800 | 59.50% | 0.6905 |
| 8,000 | 1,500 | 478/800 | 59.75% | 0.6938 |
| 차이 | +750 | +2 | +0.25%p | +0.0033 |

- 리뷰 확대와 함께 optimizer steps도 증가. Accuracy 소폭 상승 및 loss 소폭 증가. [후속 실험 로그](gpt-lab.ipynb)
- 예측 변화는 오답 → 정답 102개, 정답 → 오답 100개. 순증 2개로, 이번 설정에서 data 확대 효과는 확인되지 않음.

#### Classification 원인 진단

**배경.** 같은 train 리뷰 4,000개로 TF-IDF(글자 n-gram) + logistic regression을 학습하면 validation accuracy 78.2%, train accuracy 약 93%. 이 수치는 외부 리뷰어가 과제 스크립트로 같은 data 분할을 재현해 측정한 값이며 노트북에는 포함되지 않음. 리뷰 text에 감성을 가를 정보는 충분하지만 Basic classifier(59.50%)는 train data에서도 낮은 accuracy를 보여 underfitting으로 판단. Validation loss 0.6905도 두 class를 반반으로 찍을 때의 loss(`ln 2 ≈ 0.693`)에 근접.

**가설과 실험.**

| 가설 | 의미 | 확인 실험 |
|---|---|---|
| A. Backbone 품질 | Freeze된 앞쪽 block이 만드는 벡터에 감성 정보가 부족 | 더 오래 pretraining한 checkpoint로 교체 (시나리오 4, 7) |
| B. 학습 범위 | 벡터는 쓸 만하지만 학습 가능한 parameter가 너무 적음 | Freeze를 풀고 전체 fine-tuning (시나리오 5) |

- 전체 fine-tuning은 노트북 실험 셀에서 `prepare_for_classification` 호출 뒤 모든 parameter를 다시 학습 가능하게 설정. 과제 함수는 변경하지 않음.
- Validation 800개에서 accuracy 60% 근처의 표준오차는 약 1.7%p. 그래서 seed 하나짜리 비교는 같은 리뷰에서 예측이 바뀐 수(오답 → 정답, 정답 → 오답)로 McNemar 검정(연속성 보정)을 함께 확인. p 값은 노트북 출력의 예측 변화 수로 별도 계산. 최종 비교는 seed 42, 0, 1 세 개의 평균 사용.

**Seed 42 단일 비교 (시나리오 4, 5).** 기준은 Basic 2 epoch backbone, 마지막 block·`final_norm`·head만 학습, learning rate `5e-4`.

| 설정 | Trainable parameters | Validation accuracy | Validation loss | 오답 → 정답 / 정답 → 오답 | McNemar p |
|---|---:|---:|---:|---:|---:|
| 기준 (2 epoch, 마지막 block) | 445,058 | 59.50% | 0.6905 | — | — |
| A. 4 epoch backbone | 445,058 | 63.00% (+3.50%p) | 0.6705 | 103 / 75 | ≈ 0.04 |
| B. 전체 fine-tuning, lr `5e-4` | 2,378,498 | 65.25% (+5.75%p) | 0.6336 | 145 / 99 | ≈ 0.004 |
| B. 전체 fine-tuning, lr `1e-4` | 2,378,498 | 63.12% (+3.62%p) | 0.6673 | 96 / 67 | ≈ 0.03 |

- A와 B 모두 accuracy 상승으로, 두 원인이 함께 존재한다고 판단.
- 전체 fine-tuning에서 learning rate를 `1e-4`로 낮추면 `5e-4`보다 낮음. 750 steps 안에서 학습이 덜 진행된 결과로 추정.

**Seed 3개 평균 (시나리오 6, 7-2).** A와 B를 함께 적용하고, pretraining을 16 epoch까지 연장. 모든 행이 전체 fine-tuning, lr `5e-4` (첫 행 제외).

| 설정 | Validation accuracy 평균 | Seed별 (42 / 0 / 1) | Classification validation loss 평균 |
|---|---:|---|---:|
| 기준 (2 epoch, 마지막 block) | 59.46% | 59.50 / 59.88 / 59.00% | 0.6898 |
| 4 epoch + 전체 fine-tuning | 65.04% | 64.75 / 63.62 / 66.75% | 0.6544 |
| 8 epoch + 전체 fine-tuning | **67.17%** | 66.75 / 67.12 / 67.62% | 0.6621 |
| 12 epoch + 전체 fine-tuning | 64.92% | 63.50 / 64.62 / 66.62% | 0.6852 |
| 16 epoch + 전체 fine-tuning | 66.42% | 66.62 / 66.12 / 66.50% | 0.7154 |

- 최고 설정은 8 epoch + 전체 fine-tuning으로 기준 대비 +7.71%p. Seed 3개 모두 66.75% 이상.
- Seed 42에서 4 epoch + 전체 fine-tuning(64.75%)은 2 epoch + 전체 fine-tuning(65.25%)과 비슷. 전체 fine-tuning 적용 후에는 pretraining 2 → 4 epoch의 추가 효과가 확인되지 않음.
- 12·16 epoch는 accuracy가 더 오르지 않고 classification validation loss는 증가.

**Pretraining 4 → 16 epoch (시나리오 7).** 4 epoch checkpoint의 model과 AdamW 상태를 복원해 4 epoch씩 이어서 학습. 같은 training data, batch size, learning rate, seed 42.

| Pretraining | 누적 optimizer steps | Train loss (10 batches) | Validation loss (10 batches) | 전체 validation loss |
|---|---:|---:|---:|---:|
| 4 epoch | 1,568 | — | — | 5.7354 |
| 8 epoch | 3,136 | 5.182 | 5.537 | 5.4984 |
| 12 epoch | 4,704 | 4.931 | 5.482 | 5.4598 |
| 16 epoch | 6,272 | 4.725 | 5.472 | 5.4522 |

- Train·validation loss (10 batches)는 각 구간 마지막 정기 평가 값. 전체 validation loss는 LM validation data 전체(target tokens 71,296)에서 계산.
- 8 epoch 이후 train loss는 계속 감소하지만 validation loss는 거의 정체. 같은 training text를 반복 학습하며 일반화보다 암기가 진행되는 상태.
- 따라서 현재 Basic backbone의 한계는 block 수보다 pretraining data 양으로 판단. 같은 data로 block을 늘리면 암기만 빨라질 가능성이 큼 (추정, 미검증).

**결론.**
- Basic classification이 낮았던 원인은 backbone 품질과 학습 가능한 범위 두 가지. 전체 fine-tuning과 pretraining 8 epoch로 59.46% → 67.17%.
- TF-IDF(78.2%)와의 차이는 약 11%p 남음. 더 줄이려면 pretraining data 확대가 필요하지만, 현재 150만 자 encoding에도 약 7분이 걸려 이번 과제에서는 진행하지 않음.
- 확인하지 않은 원인 후보는 마지막 non-pad 위치만 읽는 방식. 작은 GPT의 마지막 위치 벡터는 next-token 예측 정보 위주일 수 있으나, 과제 요구사항과 달라 실험하지 않음.
- 실행 로그는 [노트북](gpt-lab.ipynb)의 시나리오 4~7. 추가 checkpoint는 `data/basic_ckpt_{8,12,16}epochs.pth`.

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
- Pretraining 연장에 따른 validation accuracy 변화 확인. 8 epoch까지 개선, 이후 data 양이 한계
- 단일 seed 비교는 validation 800개에서 오차가 커서 seed 여러 개와 예측 변화 수로 함께 판단
