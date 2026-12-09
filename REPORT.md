# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| | | | |

---

## 1. 전체 흐름

text -> token -> Dataset -> attention -> GPT -> loss·classification이 어떻게 연결되는지 설명합니다.
대표 tensor 상태는 `python tools/selfcheck.py --day 7 --trace`로 확인할 수 있습니다.

```text
text
-> UTF-8 bytes / BPE token IDs
-> next-token Dataset (input, target)        (B, T) / (B, T)
-> tok_emb + pos_emb                         (B, T, C)
-> causal multi-head self-attention          (B, H, T, T) -> (B, T, C)
-> TransformerBlock x N                      (B, T, C)
-> final_norm -> out_head                    (B, T, V)
-> cross entropy loss / 다음 token 생성
-> out_head 교체 -> 마지막 non-pad 위치 logits (B, 2)
```

설명:

- 텍스트를 UTF-8 byte로 바꾸고, BPE merge 규칙을 학습 순서대로 적용해 token ID 열을 만든다. 한글 한 글자는 3 byte라서 vocabulary가 작으면 한 글자가 여러 token으로 남는다.
- `GPTDatasetV1`은 token 열을 `max_length` 길이 window로 자른다. target은 input을 한 칸 뒤로 민 것이라서, 모든 위치에서 "지금까지 본 token으로 다음 token 맞히기" 문제가 된다.
- token embedding(무슨 token인가)과 position embedding(몇 번째 자리인가)을 더해 `(B, T, C)` 표현을 만든다.
- 각 TransformerBlock에서 causal multi-head attention이 과거 token 정보를 섞고, FeedForward가 token마다 독립적으로 비선형 변환을 한다. 두 sublayer 모두 pre-LN과 shortcut 구조이고, block을 지나도 `(B, T, C)` 크기는 유지된다.
- `final_norm` 뒤 `out_head`가 각 위치를 vocabulary 점수(logits, `(B, T, V)`)로 바꾼다. 사전 학습에서는 이 logits를 `(B*T, V)`로 펼쳐 cross entropy를 계산하고, 생성할 때는 마지막 위치의 logits만 사용한다.
- 감성 분류에서는 `out_head`를 `Linear(C, 2)`로 바꾼다. 문장 끝(마지막 non-pad token)은 causal attention 때문에 문장 전체를 본 유일한 위치이므로, 그 위치의 logits `(B, 2)`로 긍정·부정을 판단한다.

SMOKE_CONFIG(batch=2, seq_len=8)의 실제 shape trace:

```text
input ids        (2, 8)
tok_emb          (2, 8, 64)
pos_emb          (8, 64)          <- batch 차원 없이 broadcasting으로 더해짐
tok + pos        (2, 8, 64)
trf_blocks[0]    (2, 8, 64)
trf_blocks[1]    (2, 8, 64)
final_norm       (2, 8, 64)
out_head(logits) (2, 8, 300)
파라미터 수: 140,160
```

---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)

- `get_pair_counts`: `zip(ids, ids[1:])`로 인접 쌍을 돌며 `counts.get(pair, 0) + 1`로 빈도를 센다.
- `merge_pair`: 왼쪽부터 훑다가 pair와 일치하면 `new_id`를 넣고 두 칸 건너뛴다. 겹쳐서 치환하지 않으므로 `[5, 5, 5]`를 `(5, 5)`로 merge하면 `[99, 5]`가 된다. 입력 리스트를 수정하지 않고 새 리스트를 반환한다.
- `train`의 한 반복은 다음과 같다.
  1. 빈도가 가장 높은 pair를 고른다. 빈도가 같으면 ID가 작은 pair를 고른다(`max(counts, key=lambda p: (counts[p], -p[0], -p[1]))`).
  2. 새 ID는 현재 vocabulary 크기(260부터 시작)로 정한다. `id_to_token`과 `token_to_id`에 두 token의 bytes를 이어 붙인 값을 등록하고, `merges`에 pair를 기록한다.
  3. 실제 `ids`에도 merge를 적용한다.
- 멈추는 조건은 세 가지다. vocabulary가 목표 크기에 도달하거나, 더 셀 pair가 없거나, 최고 빈도가 2 미만이면 멈춘다.
- 틀리기 쉬운 부분: encode는 `merges`를 학습 순서대로 다시 적용한다. 그래서 새 ID 규칙(`BYTE_OFFSET + NUM_BYTES + rank`)과 `merges` 순서가 어긋나면 encode 결과가 달라진다. 직접 계산한 toy 예제(`'aaabdaaabac'`)로 merge 순서 `[(101, 101), (101, 102), (260, 261)]`를 확인했다.
- 관찰: Smoke vocabulary(300)에서는 `'한글'`이 `[296, 238, 188, 132]`가 된다. `한`은 하나의 token(3 byte)으로 합쳐졌지만 `글`은 byte 3개로 남는다. merge token 중에도 `b'\xec\x9d'`처럼 한 글자를 다 채우지 못한 조각이 많다.

### 2.2 Dataset (`GPTDatasetV1`)·Embedding

- `range(0, len(token_ids) - max_length, stride)`로 시작 위치를 만든다. input은 `[i : i+max_length]`, target은 `[i+1 : i+max_length+1]`이다.
- 범위 끝을 `len - max_length`로 둔 이유: target이 한 칸 더 필요하므로 마지막 시작 위치에서도 `i + max_length` 위치의 token이 있어야 한다.
- 첫 batch를 decode해 `input[1:] == target[:-1]`이 True임을 확인했다. window 경계에서 한글 byte가 잘리면 decode 결과 양 끝에 `�`가 보이는데, 이는 정상이다(`'최고의영화네요 자�'` / `'��고의영화네요 자야'`).
- Embedding: `pos_emb(torch.arange(T))`는 `(T, C)`이고 `(B, T, C)`에 broadcasting으로 더해진다. 위치가 다른 같은 token의 최종 벡터가 다른 것(False)으로 position 정보가 들어갔음을 확인했다.

### 2.3 Attention (single-head, causal multi-head)

- Single-head(`scaled_dot_product_attention`)의 계산 순서는 다음과 같다.
  1. score를 `q @ k^T`로 계산한다.
  2. mask가 True인 위치를 `-inf`로 채운다.
  3. `sqrt(d_k)`로 나눈 뒤 마지막 축에 softmax를 적용한다.
  4. weight에 dropout을 적용한 값을 V에 곱한다.

  반환하는 weight는 dropout 전의 값이다. `-inf`로 채운 뒤 나눠도 `-inf`가 유지되므로 mask와 scaling의 순서는 결과에 영향이 없다.
- `sqrt(d_k)` scaling의 효과: D=64에서 scaling을 하지 않으면 softmax가 `[0, 0, 0.873, 0, 0.127]`처럼 거의 one-hot이 된다. scaling하면 `[0.129, 0.102, 0.365, 0.117, 0.287]`로 분포가 고르게 남는다.
- Multi-head의 처리 순서는 다음과 같다.
  1. `(B, T, d_out)`을 `view(B, T, H, D)`로 바꾼다.
  2. `transpose(1, 2)`로 `(B, H, T, D)`를 만든다.
  3. single-head 함수에 한 번에 넘긴다. 마지막 두 축만 행렬곱하므로 head 축은 batch처럼 동작한다.
  4. 다시 `transpose(1, 2)`, `contiguous()`, `view(B, T, d_out)`를 거친다.
  5. `out_proj`로 마무리한다.
- 틀리기 쉬운 부분은 세 가지다.
  - `(B, T, d_out)`을 곧바로 `(B, H, T, D)`로 view하면 shape는 맞지만 token과 head가 섞인다.
  - mask는 `self.mask.bool()[:T, :T]`로 실제 길이만큼 잘라야 한다.
  - transpose 뒤에는 memory layout이 연속적이지 않아 `view`가 RuntimeError를 낸다. 노트북에서 `is_contiguous: False`와 오류 메시지로 확인했다.
- causal mask는 `triu(..., diagonal=1)`이라서 대각선(자기 자신)은 가리지 않는다. 대각선까지 가리면 첫 token은 볼 수 있는 위치가 하나도 없어 softmax가 NaN이 된다.

### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)

- LayerNorm: 마지막 feature 차원(`dim=-1, keepdim=True`)에서 평균과 편향 분산(`unbiased=False`)을 구한다. `(x - mean) / sqrt(var + eps)`에 `scale`과 `shift`를 적용하며, `nn.LayerNorm`과 수치가 일치함을 확인했다.
- FeedForward: `Linear(C, 4C) -> GELU -> Linear(4C, C)`. GELU를 빼면 두 Linear가 하나의 선형 변환으로 합쳐진다. 위치 0만 바꿨을 때 FFN 출력의 위치 1~3은 그대로였고 MHA 출력은 달라졌다. 이것으로 token 사이 정보를 섞는 것은 attention뿐임을 확인했다.
- TransformerBlock(pre-LN)은 두 sublayer로 이루어진다.
  - attention sublayer: `x = x + drop(att(norm1(x)))`
  - FFN sublayer: `x = x + drop(ff(norm2(x)))`

  shortcut은 LayerNorm 전의 값을 보관하고, dropout은 변환 결과에만 적용한다. block 통과 후 `att.W_query`와 `ff.layers.0` 양쪽에 gradient가 흐름을 확인했다.
- GPTModel.forward:
  1. `tok_emb(in_idx)`에 `pos_emb(arange(T, device=in_idx.device))`를 더한다.
  2. `drop_emb`, `trf_blocks`, `final_norm`, `out_head` 순서로 통과한다.

  위치 인덱스를 입력과 같은 device에 만들지 않으면 GPU에서 device 불일치 오류가 난다.
- `calc_loss_batch`: logits `(B, T, V)`를 `flatten(0, 1)`로 `(B*T, V)`, target을 `(B*T,)`로 펼쳐 `F.cross_entropy`에 넘긴다. softmax는 적용하지 않는다.
- `generate_text_simple`은 `torch.no_grad()` 안에서 다음을 반복한다.
  1. `idx[:, -context_size:]`로 context window를 자른다.
  2. 마지막 위치 logits에서 `argmax(..., keepdim=True)`로 `(B, 1)`을 얻는다.
  3. `torch.cat`으로 `idx` 뒤에 붙인다.

### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

- `prepare_for_classification`은 다음 순서로 동작한다.
  1. 모든 parameter를 `requires_grad=False`로 동결한다.
  2. `out_head`를 `Linear(C, num_classes)`로 교체한다. 기존 head의 device와 dtype을 따른다.
  3. 마지막 TransformerBlock과 `final_norm`만 다시 학습 가능하게 연다.

  Smoke 모델에서 학습 parameter는 50,050개, 전체는 121,090개였다. 사전 학습한 표현은 유지하고, 문장 표현을 분류에 맞추는 마지막 층만 조정한다.
- `last_token_logits`: `input != pad`의 합에서 1을 빼 마지막 유효 위치를 구한다. 모든 token이 pad이면 `clamp(min=0)`으로 위치 0을 쓴다. 그런 다음 `logits[arange(B), last_idx, :]`로 `(B, 2)`를 꺼낸다.
- 교재의 `[:, -1, :]`를 쓰면 right padding된 샘플에서 pad 자리를 읽는다. 그러면 같은 문장도 padding 길이에 따라 결과가 바뀐다. 노트북에서 비교한 결과는 다음과 같다.
  - 마지막 non-pad 위치를 쓰면 padding 길이가 달라도 결과가 같다(True).
  - `[:, -1, :]`를 쓰면 결과가 달라진다(False).

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`): 84 passed.
  - Day별 결과: BPE 17, Dataset 6, single-head attention 10, multi-head attention 12, Block 13, GPT·loss 28(Block 포함), 분류 11.
- 초기 loss와 `ln(vocab_size)` 비교: 6.012 vs 5.704 (SMOKE_CONFIG, V=300, 학습 전, 랜덤 입력과 target).
  - 차이 0.31은 테스트 허용 범위(0.6) 안이다.
  - 랜덤 초기화한 logits가 완전히 균등하지 않아서 ln(V)보다 약간 높게 나오는 것이 정상이다.
  - 크게 낮았다면 미래 정보 누출을, 크게 높았다면 초기화 문제를 의심했을 것이다.
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험):
  - `MultiHeadAttention(d_in=8, d_out=8, num_heads=2)`, T=5의 head 0 weight를 비교했다. `causal_mask=True`이면 상삼각이 모두 0이고 각 행의 합이 1이다. 첫 행은 `[1, 0, 0, 0, 0]`이다. `causal_mask=False`이면 모든 위치에 weight가 퍼진다.
  - 길이 8 입력에서 위치 5~7만 바꿨을 때 위치 0~4의 출력이 동일했다(`allclose`, atol=1e-5 → True). single-head에서도 같은 실험(위치 3~4 변경 → 0~2 동일)으로 확인했다.
  - 마지막 행(위치 4)은 mask 유무와 관계없이 같다. 마지막 위치는 원래 미래가 없기 때문이다.
- tiny-batch overfit: 초기 loss 5.674 -> 최종 loss 0.0030 (200 step)
  - 조건: SMOKE_CONFIG, batch `(2, 8)` 하나를 반복, AdamW lr=3e-3.
  - 50 step 만에 0.0138까지 떨어졌다. 따라서 forward부터 loss, backward, optimizer까지 계산 graph가 연결되어 있다.
  - 이 실험이 확인하지 못하는 것: 일반화 성능, 그리고 causal mask 누락 같은 정보 누출 버그. 누출이 있어도 loss는 오히려 더 잘 떨어진다.

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | 140,160 | 67 (1 epoch) | 완료 (train 5,000자, 7,808 token 학습) | 5.750 -> 4.556 | 5.802 -> 4.434 |
| Light | 1000 | 64 | 660,224 | 800 (160 × 5 epoch) | 완료 (train 100,000자, 358,912 token 학습, 약 6초) | 7.094 -> 5.459 | 7.063 -> 5.632 |
| Basic | 3000 | 128 | 2,954,112 | 784 (392 × 2 epoch) | 완료 (train corpus 전체 1,378,687자, 1,230,848 token 학습. BPE 학습 847초, encode 432초) | 8.161 -> 6.740 | 8.162 -> 6.805 |

- 실행 환경 (로컬 CPU / Colab GPU 등): 로컬 GPU (CUDA). Python 3.12.16, torch 2.14.1+cu130.
- loss curve: Smoke `images/loss_smoke.png`, Light `images/loss_light.png`, Basic `images/loss_basic.png`

  ![Smoke loss](images/loss_smoke.png)
  ![Light loss](images/loss_light.png)
  ![Basic loss](images/loss_basic.png)

- 규모 간 loss 비교 시 주의: 학습 전 loss는 약 ln(vocab_size)에서 시작한다(ln 300 ≈ 5.7, ln 1000 ≈ 6.9, ln 3000 ≈ 8.0). 그래서 vocabulary가 큰 Basic의 loss 숫자가 Light보다 높다고 해서 Basic이 더 못한 것은 아니다. 규모 간 비교는 생성 결과로 했다.
- Basic은 마지막 평가까지 train·val loss가 계속 내려가고 있었다(Ep 2에서 7.232 -> 6.805). 2 epoch로는 아직 덜 학습된 상태다.
- 완료한 가장 큰 규모의 생성 예시 (prompt, 생성 방식, 결과): Basic, prompt `이 영화는`, 40 token 생성, `model.eval()` 상태.
  - greedy: `이 영화는 나서 이러운영화.. 이러운건이 가는 드라마이 가는 드라마 내가 본거라. 이러운영화..정말 이러가는 드라마.. 이러운`
  - T=0.8: `이 영화는 다르�기에 마지막 살필요없다. 모두해라.형영화있다.는 좋고요. 느껴켜도 최고^^ 없다이게 자기 생당은 어울는 모든 백감`
  - T=0.8, top-k=20: `이 영화는... 그영화라고, 한다 너무 좋네요.. 개기서 나고 그때도 한 사람인도.. 그냥 봤지만.. 어른다 그냥 한마디로도 자꾸 한나의`
- 규모별 생성 비교 (greedy, 같은 prompt):

  | 규모 | 결과 | 관찰 |
  |---|---|---|
  | Smoke | `이 영화는� �������� ��� ������ …` | 띄어쓰기 위치만 학습. 한글 byte 순서를 못 배워 대부분 `�` |
  | Light | `이 영화는건가 있는건다... 이 있는건지이 있는 99. 90년 정말 정말 정말 정말 …` | 리뷰 어휘(`정말`, `ㅋㅋ`, `없는`)는 나오지만 한 단어를 반복 |
  | Basic | `이 영화는 나서 이러운영화.. 이러운건이 가는 드라마 …` | `영화..`, `드라마`, `내가 본거라` 같은 리뷰 말투가 나오고 `�`가 거의 없음. 뜻이 통하는 문장은 아님 |

  - 관찰 1: 학습이 진행되면서 출력이 바뀌었다. Light는 초반 `이는이는…` 반복에서 Ep 4부터 리뷰 어휘가 나타났다. Basic은 Ep 1의 `이해이나이…` 반복에서 Ep 2에 리뷰 말투로 바뀌었다.
  - 관찰 2: greedy는 같은 표현을 반복하는 경향이 있다. top-k sampling은 반복이 줄고 `너무 좋네요`, `그냥 봤지만`처럼 자연스러운 조각이 더 나왔다.
  - 관찰 3: `�`는 모델이 한글의 UTF-8 byte 순서를 완성하지 못한 token 열을 생성했을 때 decode 단계(`errors="replace"`)에서 나타난다. vocabulary가 커질수록 한글 한 글자가 하나의 token이 되는 경우가 많아져 `�`가 줄었다(Smoke 대부분 → Light 일부 → Basic 거의 없음).
  - 관찰 4: Light 생성 셀에 `light_model.eval()`을 추가하기 전에는 같은 greedy 생성인데도 셀마다 결과가 달랐다. 학습 함수가 모델을 train 모드로 돌려놓아 dropout(`drop_rate=0.1`)이 켜져 있었기 때문이다. 추가한 뒤에는 두 셀의 greedy 결과가 같아졌다.
- 감성 분류 실행 조건 (backbone, 데이터 수, max_length, epoch): 공통으로 batch 16, AdamW lr=5e-4, weight_decay 0.1을 썼다.

  | backbone | train / val | max_length | epoch | 학습 parameter / 전체 |
  |---|---|---:|---:|---|
  | Smoke | 2,000 / 500 | 32 | 2 | 50,050 / 121,090 |
  | Light | 4,000 / 800 | 64 | 3 | 198,402 / 532,482 |
  | Basic | 4,000 / 800 | 128 | 3 | 445,058 / 2,378,498 |

  Light와 Basic은 데이터 수와 epoch를 같게 두어 backbone 차이만 비교되도록 했다.

- 감성 분류 loss, 관찰 정확도, 예측 예시: 정확도는 epoch 끝마다 train 5 batch(80개)와 val 5 batch(320개)로 측정했다.

  | backbone | train loss | val loss | train acc (마지막 epoch) | val acc (마지막 epoch) |
  |---|---|---|---:|---:|
  | Smoke | 0.710 -> 0.693 | 0.698 -> 0.695 | 45.00% | 49.06% |
  | Light | 0.797 -> 0.534 | 0.782 -> 0.703 | 68.75% | 56.56% |
  | Basic | 0.730 -> 0.570 | 0.735 -> 0.674 | 71.25% | 59.69% |

  - Smoke는 loss가 ln(2) ≈ 0.693 근처에 머물고 정확도도 50% 안팎이다. 사실상 분류를 학습하지 못했다.
  - Light는 train loss가 내려가고 val 정확도가 57% 정도로 우연보다 조금 높다. 다만 val loss는 0.68~0.75 사이에서 오르내렸고 3 epoch에서는 오히려 올라갔다(0.752). 사전 학습이 짧은 backbone이라 일반화 여지가 작은 것으로 보인다.
  - Basic은 val 정확도 59.69%로 세 규모 중 가장 높지만, Light보다 약 3%p 높은 정도다. val loss도 0.67~0.77 사이에서 오르내렸다. 생성 품질은 크게 좋아진 데 비해 분류 향상은 작다. 사전 학습 backbone 자체가 아직 덜 학습되었고(위 loss 참고), 마지막 block과 `final_norm`만 조정하는 범위로는 개선 폭이 제한된 것으로 보인다.
  - 예측 예시(val 앞 5개, 같은 리뷰):

    | 정답 | Light 예측 | Basic 예측 | 리뷰 |
    |---|---|---|---|
    | 부정 | 긍정 | 긍정 | 개재미없다. 감독의 연출력의 한계 |
    | 긍정 | 긍정 | 부정 | 이제서야 보게된 대 명작 연출미가 정말 훌륭하다!!!!!!!! |
    | 부정 | 긍정 | 부정 | 소주미라클을 만들어라 |
    | 긍정 | 긍정 | 부정 | 귀여운 캐릭터들도 많이 나와서 보러 가야 겠어요.. |
    | 부정 | 긍정 | 긍정 | 블랙 코미디가 싫어요. |

    Light는 5개 모두 긍정으로 예측해 2/5를 맞혔다. Basic은 한쪽으로 쏠리지는 않았지만 1/5만 맞혔다. 5개는 표본이 너무 작아 정확도 판단에는 쓰지 않고, 예측 경향을 보는 용도로만 기록한다.

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| Smoke greedy 생성 결과가 `이 영화는� �������� …`로 깨짐 (오류 없음) | prompt `이 영화는`, `max_new_tokens=40`, smoke_model | 길이 4 -> 44로 정상 증가. prompt 부분은 그대로 복원됨 | 버그 아님. vocab 300에서는 한글 대부분이 byte token으로 남는다. 1 epoch 학습한 모델은 UTF-8 byte 순서(시작 byte 뒤 연속 byte 2개)를 아직 못 배워 잘못된 byte 열을 만들고, decode의 `errors="replace"`가 이를 `�`로 표시한다 | 코드 수정 없음. Light 학습 후 같은 prompt에서 `정말`, `없는` 같은 단어가 정상 출력되고 `�`가 크게 줄어든 것으로 확인 |
| | | | | |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| 교재 2장 (2.6) | `GPTDatasetV1` 슬라이딩 윈도 | 교재 코드 구조를 따라 구현 | `test_dataset.py` 6 passed, 첫 batch decode로 한 칸 차이 확인 |
| AI | Smoke 생성 결과의 한글 깨짐(`�`) 원인 | 생성 셀 실행, 길이 4 -> 44 확인 | tokenizer round-trip 정상 확인, Light 학습 결과와 비교 |
| AI | 초기 loss 6.012가 ln(300)=5.704의 근사로 충분한지 | 검증 1 셀 실행 | `test_train.py`의 허용 범위(0.6)와 비교 |
| AI | REPORT.md 초안 작성 (노트북 출력 수치 정리) | 노트북 전체 실행 | 표의 수치를 노트북 출력과 대조 |
| | | | |

---

## 7. 회고

- 이해한 개념:
  - GPT의 학습 신호는 "한 칸 뒤 token 맞히기" 하나다. 그런데 causal mask 덕분에 한 sequence의 모든 위치가 동시에 학습 샘플이 된다.
  - attention은 token 사이 정보를 섞고 FeedForward는 token별로 변환한다. 이 역할 분담을 위치 0만 바꾸는 실험으로 직접 확인했다.
  - byte-level BPE는 어떤 문자열이든 표현할 수 있다. 하지만 vocabulary가 작으면 한글이 byte 조각으로 남아, 모델이 UTF-8 규칙까지 배워야 한다.
- 남은 질문:
  - Basic에서 생성 품질은 크게 좋아졌는데 분류 정확도는 57%에서 60%로 조금만 올랐다. backbone 사전 학습 부족, 학습 가능 층 범위, 분류 데이터 수 중 무엇이 가장 큰 영향을 주는가?
  - Basic은 2 epoch 끝까지 val loss가 내려가고 있었다. epoch를 늘리면 생성과 분류가 각각 어디까지 좋아지는가?
- 다시 구현할 때 확인할 것:
  - head 분리는 `view(B, T, H, D)` 후 `transpose`로 한다. 결합은 `transpose`, `contiguous()`, `view` 순서로 한다.
  - 위치 인덱스·batch 인덱스처럼 새로 만드는 tensor는 입력과 같은 device에 만든다.
  - 분류에서는 `[:, -1, :]`이 아니라 마지막 non-pad 위치를 읽는다.
  - 학습 전 loss가 ln(V) 근처인지, tiny-batch overfit이 되는지를 먼저 보고 본 학습에 들어간다.
