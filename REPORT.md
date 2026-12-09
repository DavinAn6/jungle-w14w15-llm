# REPORT — mini GPT LLM 구현

NSMC 영화 리뷰로 다음 token을 예측하는 GPT를 구현하고, pretrained model을 sentiment classification에 재사용했다. 전체 test 84개가 통과했고, Smoke·Light·Basic 세 규모에서 pretraining, text generation, sentiment classification을 실행했다. 기본 실습에서 Basic의 마지막 validation accuracy는 320개 리뷰에서 59.69%(191/320)였다. 후속 실험에서는 Basic의 pretraining을 2 → 4 epoch로 늘려 동일한 validation data의 loss를 6.3793 → 5.7354로 낮췄다. sentiment classification은 같은 validation 리뷰 800개에서 train 리뷰를 4,000 → 8,000개로 늘렸을 때 59.50% → 59.75%였다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| | | | |

## 1. 전체 흐름

입력은 NSMC 리뷰의 텍스트다. pretraining에서는 label 없이 다음 token을 맞힌다. Text generation에서는 그 예측을 한 번에 한 token씩 이어 붙인다. sentiment classification에서는 pretrained weights를 별도 model에 불러와 긍정·부정 label을 학습한다.

```text
리뷰 텍스트 → UTF-8 bytes → BPE token ID
  ├─ pretraining → input과 한 칸 뒤 target (B, T)
  │              → embedding → Transformer block × N → final_norm (B, T, C)
  │              → LM head (B, T, V)
  │                ├─ 모든 위치의 예측 → cross entropy loss 계산
  │                └─ 마지막 위치의 예측 → 다음 token 선택 → 입력에 이어 붙이기
  │
  └─ sentiment classification → 리뷰별 token을 자르고 right padding 적용 (B, T)
                 → pretrained weights를 불러온 GPT
                 → classification head (B, T, 2) → 마지막 non-pad token의 점수 (B, 2)
                 → 긍정·부정 예측
```

`B`는 batch size, `T`는 sequence length, `C`는 embedding dimension, `V`는 vocabulary size, `N`은 Transformer block 수다. 각 block에서 causal multi-head attention은 현재 위치와 이전 위치의 정보를 모으고, FeedForward는 각 위치의 벡터를 독립적으로 변환한다. `out_head`는 마지막 표현을 logits(softmax 전 점수)로 바꾼다.

Smoke model에 batch 2개, 길이 8을 넣은 실제 tensor shape다. 같은 결과를 `python tools/selfcheck.py --day 7 --trace`로 확인할 수 있다. [노트북](gpt-lab.ipynb)

| 지점 | Tensor shape | 관찰 |
|---|---|---|
| input token ID | `(2, 8)` | 리뷰 조각 2개, 각각 8 tokens |
| token embedding | `(2, 8, 64)` | token별 벡터 |
| position embedding | `(8, 64)` | batch 전체에 같은 위치 벡터를 더함 |
| 합산 → block 0 → block 1 → `final_norm` | 각 `(2, 8, 64)` | token별 표현 크기 유지 |
| `out_head` | `(2, 8, 300)` | 각 위치의 token 300개에 대한 logits |

Smoke의 pretrained model parameter는 140,160개다.

## 2. 핵심 구현

### 2.1 Byte-level BPE

- `get_pair_counts`는 `zip(ids, ids[1:])`로 인접 token pair을 순회한다. `counts.get(pair, 0) + 1`로 쌍의 빈도를 센다.
- `merge_pair`는 왼쪽부터 보다가 지정된 쌍을 만나면 새 ID를 넣고 두 칸 건너뛴다. 예를 들어 `[5, 5, 5]`에서 `(5, 5)`를 99로 합치면 `[99, 5]`다. 원래 리스트는 그대로 두고 새 리스트를 반환한다.
- `train`은 가장 자주 등장한 쌍을 고른다. 동률이면 첫 번째 ID, 그다음 두 번째 ID가 더 작은 쌍을 선택한다. 새 ID는 현재 vocabulary size다. 두 token의 bytes를 이어 붙여 `id_to_token`과 `token_to_id`에 등록하고 `merges`에 쌍을 기록한 뒤 학습용 ID 열에도 병합을 적용한다. vocabulary가 목표 크기에 도달하거나, 쌍이 없거나, 최고 빈도가 2 미만이면 멈춘다.
- ID 0~3은 special token, 4~259는 기본 byte token, 260부터는 merged token이다. `encode`는 학습 때 저장한 순서대로 병합 규칙을 재적용한다. 병합 순번 `rank`의 새 ID는 `260 + rank`다. `aaabdaaabac`로 손계산한 병합 순서 `[(101, 101), (101, 102), (260, 261)]`와 노트북 출력을 대조했다.
- Smoke에서 `한글`은 `[296, 238, 188, 132]`로 encoding된다. `한`은 3 bytes를 합친 token 하나이고, `글`은 기본 byte token 세 개다. merged token 중에도 `b'\xec\x9d'`처럼 한 글자의 일부만 담는 경우가 있다. decoding은 token별 bytes를 모두 이어 붙인 뒤 UTF-8로 해석한다. [구현](src/bpe.py) · [test](tests/test_bpe.py)

### 2.2 Next-token dataset과 embedding

`GPTDatasetV1`은 `range(0, len(token_ids) - max_length, stride)`로 시작 위치를 정한다. 시작점 `i`에서 입력은 `ids[i:i+max_length]`, 정답은 `ids[i+1:i+max_length+1]`이다. 예를 들어 token sequence `[10, 20, 30, 40]`에서 길이 3짜리 입력은 `[10, 20, 30]`이고 정답은 `[20, 30, 40]`이다. 마지막 입력 위치에도 정답이 있어야 하므로 시작점 범위에서 `max_length`를 뺀다.

노트북 첫 batch의 첫 sample에서 `input[1:] == target[:-1]`이 성립했다. 두 조각을 따로 decoding했을 때 각각 `최고의영화네요 자�`와 `��고의영화네요 자야`가 나왔다. window 경계가 한글의 UTF-8 byte 열 중간에 걸려 잘린 부분이 `�`로 보인 것이다.

`pos_emb(torch.arange(T))`의 모양은 `(T, C)`다. `(B, T, C)` token embedding에 더할 때 같은 위치 벡터가 각 batch에 적용된다. 노트북에서 같은 token 7을 서로 다른 위치에 두었을 때 최종 입력 벡터가 달랐다. [Dataset 구현](src/dataset.py) · [model 구현](src/model.py)

### 2.3 Single-head와 causal multi-head attention

Single-head attention은 `Q @ Kᵀ`로 token 위치 간 점수를 계산하고, mask가 참인 위치의 점수를 `-inf`로 채운다. `sqrt(d_k)`로 나눈 뒤 마지막 축에 softmax를 적용하면 각 위치가 볼 수 있는 token의 attention weights가 된다. weights에 dropout을 적용한 뒤 `V`와 곱한다. 함수가 돌려주는 weights는 dropout을 적용하기 전 값이다. `-inf`는 양수로 나눠도 `-inf`로 남는다.

노트북의 `d_k=64` 예제에서 scaling 전 weights는 반올림하면 `[0, 0, 0.873, 0, 0.127]`, scaling 후에는 `[0.129, 0.102, 0.365, 0.117, 0.287]`이었다. 이 예제에서는 점수의 차이가 줄면서 weights가 여러 token에 더 고르게 분포했다.

Multi-head는 Q·K·V 각각을 다음 순서로 나눈다. `H`는 head 수, `D`는 head당 차원, `d_out = H × D`다.

```text
(B, T, d_out) → view(B, T, H, D) → transpose(1, 2) → (B, H, T, D)
              → attention weights (B, H, T, T) → head별 출력 (B, H, T, D)
              → transpose(1, 2) → contiguous() → view(B, T, d_out) → out_proj
```

- attention 함수는 마지막 두 축으로 행렬곱을 하므로 `B`와 `H`를 유지한 채 모든 head를 한 번에 계산한다. token별로 head를 나눈 뒤 축을 옮겨야 한다. 곧바로 `view(B, H, T, D)` 하면 축의 크기는 맞아도 원소의 순서가 달라진다.
- causal mask는 상삼각 행렬의 대각선 위쪽을 가린다. 자기 위치를 열어 두면 첫 token에 볼 수 있는 위치가 하나 남는다. 첫 행 전체를 `-inf`로 채우면 softmax가 NaN을 낸다. mask는 최대 context length에서 실제 입력 길이만큼 `[:T, :T]`로 자른다.
- head를 합칠 때 `transpose`가 만든 결과의 memory layout은 곧바로 `view`로 합칠 수 없는 경우가 있다. 노트북에서 `is_contiguous=False`와 `view` 오류를 확인했고, `contiguous()`를 거친 뒤 원하는 모양으로 바꿨다. [Single-head 구현](src/attention_practice.py) · [Multi-head 구현](src/attention.py)

### 2.4 Transformer block, loss, text generation

- LayerNorm은 각 token의 마지막 feature 축에서 mean과 variance를 구한다(`dim=-1`, `keepdim=True`, `unbiased=False`). `(x - mean) / sqrt(var + eps)`에 학습 가능한 `scale`과 `shift`를 적용한다. 작은 입력에서 `nn.LayerNorm`과 결과가 일치했다.
- FeedForward는 `Linear(C, 4C) → GELU → Linear(4C, C)`다. GELU가 있어 두 선형층 사이에 비선형 변환을 할 수 있다. 위치 0만 바꾼 실험에서 FeedForward 출력의 위치 1~3은 그대로였고, multi-head attention에서는 해당 위치의 출력이 바뀌었다.
- TransformerBlock은 두 변환 직전에 각각 LayerNorm을 적용하는 pre-LN 구조다. `x = x + drop(att(norm1(x)))`를 먼저 계산하고, 그 결과로 `x = x + drop(ff(norm2(x)))`를 계산한다. 두 식 모두 변환 결과에 dropout을 적용해 원래 입력과 더한다. 노트북에서 `att.W_query.weight`와 `ff.layers.0.weight` 모두에 gradient가 생겼다.
- `GPTModel.forward`는 token·position embedding을 더한 뒤 `drop_emb → trf_blocks → final_norm → out_head`를 거친다. position index는 `torch.arange(T, device=in_idx.device)`로 만들고 입력이 있는 CPU 또는 GPU를 그대로 사용한다.
- `calc_loss_batch`는 logits를 `(B, T, V) → (B*T, V)`, 정답을 `(B, T) → (B*T,)`로 펼친다. 같은 token 위치끼리 순서를 맞춘 뒤 logits를 그대로 `F.cross_entropy`에 넘긴다. 이 함수가 내부에서 정답 확률에 해당하는 로그값을 계산한다.
- `generate_text_simple`은 매번 입력의 마지막 `context_size`개 token을 model에 넣는다. 마지막 위치에서 `argmax(..., keepdim=True)`로 다음 token `(B, 1)`을 고르고 `torch.cat`으로 원래 token sequence에 붙인다. model 호출은 `torch.no_grad()` 안에서 실행한다. [model 구현](src/model.py) · [학습·생성 코드](src/train.py)

### 2.5 sentiment classification head와 마지막 non-pad token

`prepare_for_classification`은 전달받은 model의 기존 parameter를 모두 freeze한 뒤 `out_head`를 `Linear(C, 2)`로 교체한다. 새 head는 기존 head의 device와 dtype을 따른다. 새 head, 마지막 Transformer block, `final_norm`이 학습 대상이다. Smoke의 classifier는 전체 121,090개 중 50,050개를 학습했다.

`last_token_logits`는 right padding을 전제로 `(input != pad).sum(dim=1) - 1`을 계산한다. 예를 들어 `[42, 65, 91, 0, 0]`에서는 non-pad token이 3개라 index 2의 점수를 고른다. 이 위치는 causal attention을 통해 model에 남긴 리뷰의 모든 non-pad token을 볼 수 있다. 전부 padding인 sample은 `clamp(min=0)`으로 위치 0을 사용한다.

같은 리뷰에 padding을 각각 2개, 8개 붙인 실험에서 마지막 non-pad 위치의 logits는 같았다(`allclose=True`). 배열의 맨 끝 `[:, -1, :]`에서 읽으면 padding 위치가 달라져 logits도 달랐다. [구현](src/finetune.py) · [test](tests/test_finetune.py)

## 3. 검증 결과

노트북에 저장된 전체 test 결과는 84 passed다. 2026-12-09 문서 검토 때도 `gpt-lab` 환경에서 `python tools/selfcheck.py --all`을 실행해 84개 통과와 Smoke tensor shape을 재확인했다.

| 범위 | 통과 수 |
|---|---:|
| Day 2 · BPE | 17 |
| Day 3 · Dataset | 6 |
| Day 4 · Single-head attention | 10 |
| Day 5 · Multi-head attention | 12 |
| Day 6 · LayerNorm, FeedForward, TransformerBlock | 13 |
| Day 7 · model, loss, 생성 (Day 6의 13개 포함) | 28 |
| Day 8 · sentiment classification | 11 |
| 전체 (중복 제외) | 84 |

| 점검 | 저장된 결과 | 확인한 내용 |
|---|---|---|
| 초기 loss | Smoke 랜덤 입력·정답에서 `6.012`, 균등 예측 기준 `ln(300) ≈ 5.704` | 차이 약 0.308. `test_train.py`의 별도 vocabulary 200개 실험은 차이 0.6 미만을 요구한다. |
| Causal mask | 길이 5, head 0의 미래 위치 weights가 모두 0. 각 행의 합은 1이며 첫 행은 `[1, 0, 0, 0, 0]` | 현재 위치까지의 정보만 반영한다. 마지막 행은 볼 미래 위치가 없어 같은 weights를 사용한 비교에서 mask 켜기·끄기 결과가 같았다. |
| 미래 token 바꾸기 | Multi-head에서 위치 5~7 변경 → 위치 0~4 출력 동일(`atol=1e-5`). Single-head에서도 위치 3~4 변경 → 위치 0~2 출력 동일 | 선택한 입력에서 미래 위치의 정보가 앞쪽으로 전달되지 않았다. |
| Tiny-batch overfit | Smoke batch `(2, 8)` 하나, AdamW `lr=3e-3`. 200회 반복에서 `5.674 → 0.0030`, step 50에서는 `0.0138` | 고정 batch의 정답을 맞히도록 forward, loss, backward, optimizer가 함께 작동했다. 일반화와 인과성은 각각 validation data와 mask 실험으로 확인한다. |
| Greedy 길이 | Smoke prompt 4 tokens → 총 44 tokens | context를 최대 32 tokens로 잘라 model에 넘기면서 전체 token sequence에 40개를 추가했다. |

모든 token에 같은 확률을 주면 target token의 확률은 `1/V`이고, loss는 `−ln(1/V) = ln(V)`다. 랜덤 초기화 model은 token마다 다른 점수를 만들므로 실제 값은 달라질 수 있다. 초기 loss는 규모와 정답 위치를 살피는 점검이고, 미래 정보 접근 여부는 위의 causal mask 실험에서 따로 확인한다. [자가 점검 코드](tools/selfcheck.py) · [Loss test](tests/test_train.py) · [노트북](gpt-lab.ipynb)

## 4. 규모별 실행

실행 기록은 로컬 CUDA GPU, Python 3.12.16, PyTorch 2.14.1+cu130 기준이다. 세 규모 모두 표에 적힌 epoch를 완료했다. 데이터는 NSMC 영화 리뷰다. pretraining 텍스트는 sentiment classification의 train split에서 만들었으며, 분류 validation·test 분할은 pretraining용 text를 만들 때 제외했다. [데이터 준비 코드](download_data.py) · [공통 설정](src/configs.py)

`main` 원본 노트북에 있던 Smoke·Light 실행 셀과 초기 loss, causal mask, tiny-batch overfit 등 검증 셀을 실행하고 결과를 저장했다. Basic pretraining 셀도 원본에 있었으며, `RUN_BASIC = True`로 켜서 train·validation loss를 기록했다. Basic의 **text generation 비교 셀과 sentiment classification fine-tuning·평가 셀**을 추가했다. Light의 기존 generation 셀 두 곳에는 `light_model.eval()`을 넣어 greedy 비교에 dropout이 개입하지 않도록 했다. [노트북](gpt-lab.ipynb)

### 4.1 Pretraining 조건과 결과

| 규모 | vocabulary | context length | Embedding / heads / blocks | parameter | batch | Optimizer steps |
|---|---:|---:|---|---:|---:|---:|
| Smoke | 300 | 32 | 64 / 4 / 2 | 140,160 | 4 | 67 × 1 epoch = 67 |
| Light | 1,000 | 64 | 128 / 4 / 2 | 660,224 | 8 | 160 × 5 epoch = 800 |
| Basic | 3,000 | 128 | 192 / 6 / 4 | 2,954,112 | 16 | 392 × 2 epoch = 784 |

| 규모 | train / validation 텍스트 | train / validation sample 수 | Training input tokens | 기록된 소요 시간 |
|---|---:|---:|---:|---|
| Smoke | 5,000 / 1,000자 | 270 / 55 | 8,576 | |
| Light | 100,000 / 10,000자 | 1,282 / 128 | 409,600 | encoding·데이터 준비 10.8초, 학습 루프 화면 표시 5초 |
| Basic | 1,378,687 / 121,314자 | 6,281 / 557 | 1,605,632 | BPE 학습 847초, encoding·데이터 준비 432초 |

sliding window는 context length만큼 옮기고, training에서는 마지막 불완전 batch를 버렸다. Training input tokens은 `optimizer steps × batch size × context length`로 계산한 값이다. 같은 sample을 여러 epoch에서 본 횟수까지 합산했다. Basic은 로컬 train·validation 텍스트 파일의 전체 범위를 사용했다.

| 규모 | 기록된 평가 step | 마지막 평가까지 누적 input token | train loss 처음 → 마지막 | validation loss 처음 → 마지막 |
|---|---|---:|---:|---:|
| Smoke | 0, 20, 40, 60 | 7,808 | 5.750 → 4.556 | 5.802 → 4.434 |
| Light | 0부터 700까지 100 간격 | 358,912 | 7.094 → 5.459 | 7.063 → 5.632 |
| Basic | 0, 200, 400, 600 | 1,230,848 | 8.161 → 6.740 | 8.162 → 6.805 |

step은 로그에서 0부터 센다. step 0은 첫 업데이트 직후이고, 마지막 점 뒤에도 남은 batch를 학습했다. 평가는 각 규모에서 train·validation DataLoader의 일부 batch로 했다(Smoke 3, Light 5, Basic 10). train DataLoader는 섞이므로 평가에 쓰인 train batch는 시점마다 달라질 수 있다. [학습·평가 루프](src/train.py)

### 4.2 Loss 그래프 읽기

가로축은 노트북에 찍힌 실제 평가 step이다. 점은 그 시점에 기록된 값이고, 선은 평가 사이의 흐름을 보여준다. 세로축 범위는 규모별로 다르다. vocabulary size가 각각 300·1,000·3,000일 때 균등 예측의 loss가 약 5.70·6.91·8.01로 달라지고 token 분할도 다르므로, 먼저 같은 규모 안에서의 변화를 읽었다.

![Smoke pretraining. step 0부터 60까지 validation loss가 5.802에서 4.434로 하락](images/loss_smoke.png)

*Smoke. validation loss는 기록된 네 시점에서 모두 내려갔다. train loss는 step 40의 4.483에서 step 60의 4.556으로 소폭 올랐다.*

![Light pretraining. step 0부터 700까지 validation loss가 7.063에서 5.632로 하락](images/loss_light.png)

*Light. validation loss는 여덟 평가점에서 7.063 → 5.632로 내려갔다.*

![Basic pretraining. step 0부터 600까지 validation loss가 8.162에서 6.805로 하락](images/loss_basic.png)

*Basic. 두 번째 epoch에 기록한 step 400과 600에서 validation loss가 7.232 → 6.805로 내려갔다. 추가 학습의 결과는 [4.5절](#45-basic-후속-실험)에 기록했다.*

### 4.3 Text generation 결과

세 규모 모두 `이 영화는`으로 시작해 greedy(매번 가장 높은 점수의 token 선택)로 비교했다. 아래는 저장 출력의 일부다.

| 규모 | Greedy 출력 일부 | 관찰 |
|---|---|---|
| Smoke | `이 영화는� �������� ��� ������ …` | prompt는 읽히고, 생성한 구간에는 `�`가 많이 나온다. |
| Light | `이 영화는건가 있는건다... 이 있는건지이 있는 99. 90년 정말 정말 정말 …` | 리뷰에 자주 나오는 단어가 나오기 시작하고 같은 단어를 반복한다. |
| Basic | `이 영화는 나서 이러운영화.. 이러운건이 가는 드라마 …` | `내가 본거라`처럼 리뷰에 가까운 표현이 나온다. 문장 전체의 의미는 매끄럽지 않다. |

학습 도중 저장한 예시에서도 Light는 초반의 `이는이는…` 반복에서 4번째 epoch에 리뷰에 자주 나오는 단어가 보이기 시작했다. Basic은 1번째 epoch의 `이해이나이…` 반복에서 2번째 epoch에 `드라마`, `내가 본거라` 같은 표현이 나왔다.

Basic generation 셀은 `model.eval()` 상태에서 같은 prompt에 40 tokens를 추가했다. 아래는 저장 출력이며 줄바꿈은 한 줄로 정리했다. `T`는 temperature다. 양수일 때 점수를 `T`로 나눠 만든 확률에서 추출한다. Top-k는 점수가 높은 후보만 남긴다.

| 방식 | 저장된 Basic 출력 |
|---|---|
| Greedy | `이 영화는 나서 이러운영화.. 이러운건이 가는 드라마이 가는 드라마 내가 본거라. 이러운영화..정말 이러가는 드라마.. 이러운` |
| `T=0.8` | `이 영화는 다르�기에 마지막 살필요없다. 모두해라.형영화있다.는 좋고요. 느껴켜도 최고^^ 없다이게 자기 생당은 어울는 모든 백감` |
| `T=0.8, top-k=20` | `이 영화는... 그영화라고, 한다 너무 좋네요.. 개기서 나고 그때도 한 사람인도.. 그냥 봤지만.. 어른다 그냥 한마디로도 자꾸 한나의` |

이 실행의 top-k 예시에서는 greedy보다 반복이 덜 보였고 `너무 좋네요`, `그냥 봤지만` 같은 표현이 나왔다. 각 방식의 한 prompt에서 관찰한 결과다. [노트북](gpt-lab.ipynb)

### 4.4 Sentiment classification 조건과 결과

각 규모의 pretrained checkpoint를 별도 model에 불러온 뒤 classification head를 붙였다. AdamW learning rate는 `5e-4`, weight decay는 `0.1`이다. train batch는 16개, validation batch는 64개다. 리뷰를 `max_length`에 맞춰 자르고 right padding을 적용한다.

| Backbone | train / validation 리뷰 | 최대 token 길이 | Epoch | 학습 / 전체 parameter |
|---|---:|---:|---:|---:|
| Smoke | 2,000 / 500 | 32 | 2 | 50,050 / 121,090 |
| Light | 4,000 / 800 | 64 | 3 | 198,402 / 532,482 |
| Basic | 4,000 / 800 | 128 | 3 | 445,058 / 2,378,498 |

loss는 50 step마다 각 DataLoader에서 5 batches를 평가한 첫 값과 마지막 값이다. accuracy는 각 epoch가 끝날 때 train 리뷰 80개(5×16), validation 리뷰 앞 320개(5×64)에서 계산했다. validation 리뷰 320개 중 부정은 161개, 긍정은 159개다. 한 class만 선택하면 최대 161/320(50.31%)이다.

| Backbone | train loss 처음 → 마지막 | validation loss 처음 → 마지막 | 마지막 train accuracy | 마지막 validation accuracy |
|---|---:|---:|---:|---:|
| Smoke | 0.710 → 0.693 | 0.698 → 0.695 | 45.00% | 49.06% (157/320) |
| Light | 0.797 → 0.534 | 0.782 → 0.703 | 68.75% | 56.56% (181/320) |
| Basic | 0.730 → 0.570 | 0.735 → 0.674 | 71.25% | 59.69% (191/320) |

- Smoke는 validation loss가 균등 예측 기준인 `ln(2) ≈ 0.693` 근처이고 validation accuracy도 50% 안팎이다.
- Light는 마지막 train loss가 첫 평가보다 낮았다. validation loss는 step 650에서 0.752, step 700에서 0.703이었고, validation accuracy는 epoch마다 57.50% → 57.19% → 56.56%였다.
- Basic의 validation accuracy는 54.69% → 57.19% → 59.69%였다. 마지막에는 Light보다 같은 320개에서 10개를 더 맞혔다(약 3.13%p). Light와 Basic은 리뷰 수와 epoch를 맞췄고 vocabulary size, context length, model 구조, pretraining에 쓴 data와 step 수가 달랐다. 각 조건이 얼마나 기여했는지는 별도 비교가 필요하다.

validation 앞 5개의 예시는 예측이 어떻게 달라지는지 보여준다. Light는 모두 긍정으로 예측해 2개, Basic은 두 label을 모두 예측해 1개를 맞혔다. 위 accuracy는 320개로 계산했다.

| 리뷰 | 정답 | Light | Basic |
|---|---|---|---|
| 개재미없다. 감독의 연출력의 한계 | 부정 | 긍정 | 긍정 |
| 이제서야 보게된 대 명작 연출미가 정말 훌륭하다!!!!!!!! | 긍정 | 긍정 | 부정 |
| 소주미라클을 만들어라 | 부정 | 긍정 | 부정 |
| 귀여운 캐릭터들도 많이 나와서 보러 가야 겠어요.. | 긍정 | 긍정 | 부정 |
| 블랙 코미디가 싫어요. | 부정 | 긍정 | 긍정 |

### 4.5 Basic 후속 실험

기존 Basic checkpoint를 기준으로 validation 범위, pretraining epoch 수, classification train data의 크기를 비교했다. 실행 로그는 노트북 맨 아래의 「선택 실험 — Basic pretraining과 sentiment classification」에 저장했다. [노트북](gpt-lab.ipynb)

#### 시나리오 1 · sentiment classification validation 리뷰 800개 전체 평가

Basic 2 epoch checkpoint에 classification head를 붙여 기존과 같이 train 리뷰 4,000개를 3 epoch 학습했다. batch 16개, AdamW learning rate `5e-4`, weight decay `0.1`, 최대 128 tokens, seed 42를 사용했다. 같은 model이 앞 320개에서는 59.69%(191/320)로 기존 결과를 재현했고, 고정한 validation 리뷰 800개 전체에서는 **59.50%(476/800)**, validation loss는 0.6905였다. validation sample에는 부정 414개와 긍정 386개가 있어 majority class 기준은 51.75%다. 최종 validation loss는 리뷰 800개 각각의 loss를 평균한 값이다.

#### 시나리오 2 · Basic pretraining 2 → 4 epoch

기존 2 epoch checkpoint의 weights와 AdamW 상태를 복원했다. vocabulary size 3,000, context length 128, batch size 16, learning rate `3e-4`, weight decay `0.1`, gradient clipping `1.0`으로 784회 더 업데이트했다. 이어서 학습할 때 seed는 42로 다시 설정했다. 두 최종 model의 validation loss는 동일한 LM validation sample 전체에서 다음 token의 loss를 token 단위로 평균했다. 생성은 `이 영화는`, `배우들의 연기가`, `다시 보고 싶은`으로 시작해 각각 greedy로 40 tokens를 추가했다.

| pretraining | 누적 optimizer steps | validation sample / target token | 최종 validation loss |
|---|---:|---:|---:|
| 2 epoch | 784 | 557 / 71,296 | 6.3793 |
| 4 epoch | 1,568 | 557 / 71,296 | 5.7354 |

같은 validation data에서 평균 loss가 0.6439 내려갔다. 표의 값은 epoch 끝의 checkpoint를 validation sample 전체에서 평가한 결과다. 위의 규모별 학습 표에는 정기 평가에 사용한 일부 batch의 loss를 표시했다.

| prompt | `�` 개수 (2 → 4 epoch) | 3-gram 반복 횟수 (2 → 4 epoch) |
|---|---:|---:|
| `이 영화는` | 0 → 0 | 8 → 13 |
| `배우들의 연기가` | 0 → 0 | 10 → 3 |
| `다시 보고 싶은` | 0 → 0 | 8 → 1 |

3-gram은 연속된 token 3개를 뜻한다. 새로 생성한 40 tokens 안에서 같은 3-gram이 첫 등장 이후 몇 번 더 나오는지 셌다. `배우들의 연기가`의 4 epoch 출력은 `배우들의 연기가 좋았다.`로 시작했다. 반복은 두 prompt에서 줄고 `이 영화는`에서 늘었다. [저장 출력](gpt-lab.ipynb)

#### 시나리오 3 · 분류 train 리뷰 4,000 → 8,000개

두 실험은 같은 Basic 2 epoch checkpoint에서 각각 시작했다. 기존 4,000개를 포함하는 train 리뷰를 앞 8,000개로 늘렸다. seed, learning rate, batch size와 3 epoch를 고정했다. train 리뷰가 2배가 되면서 업데이트도 750회에서 1,500회로 늘었다. classification accuracy와 loss는 두 model의 마지막 시점을 같은 800개 리뷰에서 비교했다.

| train 리뷰 | Optimizer steps | Validation 정답 / 전체 | validation accuracy | validation loss |
|---|---:|---:|---:|---:|
| 4,000 | 750 | 476/800 | 59.50% | 0.6905 |
| 8,000 | 1,500 | 478/800 | 59.75% | 0.6938 |

8,000개 조건에서 오답이 정답으로 바뀐 리뷰가 102개, 정답이 오답으로 바뀐 리뷰가 100개였다. accuracy는 0.25%p 올랐고 validation loss도 0.0033 올랐다. 이 실행에서 추가로 맞힌 리뷰는 순수하게 2개였다. 이 비교에는 train 리뷰 수와 그에 따른 업데이트 수 변화가 함께 들어 있다.

## 5. 오류와 해결

| 관찰 | 재현과 확인 | 대응과 검증 |
|---|---|---|
| Smoke 생성에서 `�`가 많이 나왔다. | `이 영화는`으로 greedy 40 tokens generation. ID 길이는 4 → 44로 늘고 prompt가 복원됐다. 생성한 ID의 bytes를 이어 붙인 뒤 UTF-8 decoding이 유효하지 않은 byte 열을 `errors="replace"`로 표시한다. | 정상 텍스트의 encoding·decoding 왕복과 길이를 확인했다. 같은 prompt에서 Light·Basic 출력과 비교하니 읽을 수 있는 부분이 늘었다. |
| Light의 두 generation 셀에서 동일한 greedy 조건인데 결과가 달랐다. | 학습 루프가 epoch 끝의 예시 생성을 마치고 `model.train()`으로 돌아간다. Light는 `drop_rate=0.1`이라 별도 generation 셀에서 이 상태로 model을 호출하면 dropout이 적용된다. | 두 Light generation 셀에 `light_model.eval()`을 추가했다. 저장된 두 결과에서 같은 prompt와 40 tokens 길이의 greedy 출력이 일치한다. Basic generation 셀도 `eval()`을 호출한다. |

`model.eval()`은 dropout을 끄는 model 모드 설정이다. `torch.no_grad()`는 gradient 기록을 끈다. 이 저장 예시에서 greedy는 가장 높은 점수를 선택했고, temperature를 사용하는 생성은 난수로 token을 뽑았다. [학습·생성 코드](src/train.py) · [노트북](gpt-lab.ipynb)

## 6. 참고와 AI 사용

| 출처 | 질문·참고 내용 | 먼저 시도한 것 | 확인한 근거 |
|---|---|---|---|
| 교재 2장(2.6) | `GPTDatasetV1`의 sliding window | 교재 코드 구조를 따라 구현 | Dataset test 6개 통과, 첫 batch에서 입력과 정답의 한 칸 차이 확인 |
| AI | Smoke generation 결과에서 `�`가 나오는 이유 | generation 셀 실행, ID 길이 4 → 44 확인 | tokenizer 왕복 결과와 Light 출력 비교 |
| AI | 초기 loss 6.012와 `ln(300)` 비교 | 초기 loss 점검 셀 실행 | vocabulary 200개를 쓰는 단위 test의 허용 오차를 참고하고 미래 token 변경 실험을 별도로 확인 |
| AI | REPORT 초안에 노트북 출력 정리 | 노트북 전 범위 실행 | 표의 수치를 노트북 출력과 대조 |
| AI | 2026-12-09 문서의 수치·설명 검토와 그래프 재작성 | 기존 보고서·작업 기록·노트북 결과 정리 | 코드와 저장 로그를 대조하고, 실제 평가 step으로 그래프를 그려 전체 test 84개 통과를 재확인 |
| AI | Basic 후속 실험 셀 추가·실행 및 결과 정리 | 기존 Basic checkpoint와 평가 범위 확인 | 기존 검증 320개의 accuracy 재현, 같은 validation data로 2·4 epoch와 train 리뷰 4,000·8,000개 비교, 전체 test 84개 통과 |

## 7. 회고

- 이해한 개념. 다음 token을 예측하는 목표 하나로 입력의 각 위치에서 학습 신호를 만들 수 있다. causal mask는 각 위치의 정답이 입력 창 뒤쪽에 들어 있어도 해당 위치가 미래 token에 접근하지 못하게 한다. attention과 FeedForward의 역할은 위치 0만 바꾸는 실험에서 구분해 확인했다. Byte-level BPE에서 token 하나는 한글 한 글자와 항상 대응하지 않으며, 여러 token의 bytes를 이어서야 읽을 수 있는 경우가 있다.
- 남은 질문. Basic에서 리뷰 말투가 더 자주 보였지만 마지막 classification accuracy 차이는 약 3.13%p였다. 같은 tokenizer·context length를 유지한 채 pretraining epoch 수, classification에서 학습하는 block 범위, train data 크기를 하나씩 바꾸면 각 요소의 영향을 얼마나 확인할 수 있을까? 후속 실험에서는 Basic을 4 epoch로 늘렸을 때 validation loss는 내려갔고, 반복은 prompt마다 다르게 바뀌었다. 더 긴 pretraining이 sentiment classification에도 영향을 주는지는 남은 질문이다.
- 다시 구현할 때 확인할 것. Head를 나눌 때 `view` 후 `transpose`, 합칠 때 `transpose → contiguous → view` 순서를 확인한다. 새 position·batch index를 입력 또는 logits와 같은 device에 둔다. right padding이 있는 분류는 마지막 non-pad 위치를 읽는다. 본 학습 전 초기 loss 비교, 미래 token 변경, 작은 batch overfit을 각각 확인한다.
