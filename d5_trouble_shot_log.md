# Day 5 Multi-Head Attention 트러블슈팅 기록

## 1. 학습 목표와 접근 방식

- 작업 파일: `src/attention_wrapper.py`, `src/attention.py`
- 테스트 파일: `tests/test_attention_wrapper.py`, `tests/test_attention.py`
- 환경: Apple Silicon Mac / Conda `gpt-lab`

처음에는 head 분리와 `view`, `transpose`가 포함된 Multi-Head Attention(MHA)을 바로 이해하기 어려웠다. 먼저 `CausalAttention` 객체 여러 개를 호출하는 wrapper 방식을 직접 구현하고, 이후 같은 계산을 head 축으로 묶는 방식으로 연결했다.

학습 순서는 다음과 같다.

```text
Day 4 attention 함수 재사용
→ CausalAttention 하나로 head 이해
→ 독립적인 head 여러 개를 wrapper로 묶기
→ head 배치 처리 방식의 MHA 구현
→ 두 방식의 정확성과 성능 비교 준비
```

Wrapper는 버릴 코드가 아니라, 배치 처리 구현과 비교할 수 있는 이해하기 쉬운 기준 구현으로 남긴다. 이번 wrapper의 `d_out`은 head 하나가 아니라 전체 출력 차원으로 정했고, 배치 처리 버전과 동일하게 `out_proj`를 유지했다.

## 2. Wrapper 구현에서 막힌 부분

### 2.1. 반환값(tensor)

`CausalAttention.forward`는 옵션에 따라 반환값이 달라진다.

```python
head(x)                                      # context tensor
head(x, return_attention_weights=True)        # (context, weight) 튜플
```

처음에는 weight를 요청한 결과를 그대로 `torch.cat`에 넣었다.

```python
torch.cat([
    head(x, causal_mask, return_attention_weights=True)
    for head in self.heads
], dim=-1)
```

하지만 이때 목록의 원소는 tensor가 아니라 `(context, weight)` 튜플이다.

반환값을 분리한 다음에도 다시 같은 목록에 튜플로 묶어 넣었다.

```python
context, weight = head(x, causal_mask, True)
results.append((context, weight))
```

이 상태도 결국 `[(context_1, weight_1), (context_2, weight_2)]`이므로, 그대로 `cat`이나 `stack`에 전달하면 같은 문제가 생긴다.

최종적으로는 head를 한 번씩 호출하고 두 결과를 별도 목록에 모았다.

```python
contexts = []
weights = []
for head in self.heads:
    context, weight = head(
        x, causal_mask=causal_mask, return_attention_weights=True
    )
    contexts.append(context)
    weights.append(weight)

context = torch.cat(contexts, dim=-1)  # (B, T, H * D)
attn_weights = torch.stack(weights, dim=1)  # (B, H, T, T)
```

여기서 `result[0]`은 tensor의 첫 번째 행이 아니라, 반환 튜플의 첫 번째 항목인 context tensor 전체라는 점도 구별해야 했다.

Weight는 context와 합치는 값이 아니다. 각 head가 토큰들을 얼마나 참고했는지 확인할 수 있도록 따로 모아 반환한다. 반환 옵션은 head 내부에서 weight를 계산할지 결정하는 것이 아니라, 이미 계산한 weight를 호출자에게도 돌려줄지 결정한다.

### 2.2. projection 

Context를 concat한 직후 이미 shape는 `(B, T, d_out)`이다.

```python
self.out_proj = nn.Linear(d_out, d_out)
```

이 Linear는 입력과 출력 차원이 같으므로 shape를 바꾸는 것이 목적이 아니다. Head별 결과를 학습 가능한 가중치로 조합하는 역할이다.

```text
head 1 결과 [a, b]
head 2 결과 [c, d]
        ↓ concat
    [a, b, c, d]    ← 결과를 나란히 배치
        ↓ out_proj
    [u, v, w, z]    ← head들의 정보를 학습 가능한 방식으로 섞음
```

정리하면 `concat`은 정보를 모으고, `out_proj`는 모인 정보를 조합한다.

## 3. MHA에서 개념적으로 어려웠던 부분

### 3.1. Head 개념 

Head를 사용하는 이유는 같은 토큰들을 여러 관점에서 분석하기 위해서다.

Wrapper에서 `CausalAttention` 인스턴스 하나가 head 하나다. 동일한 객체를 반복 사용하는 것이 아니라, 각자 독립적인 Q/K/V 가중치를 가진 객체를 여러 개 생성한다.

```text
                 ┌─ head 1: 독립적인 Q/K/V → context 1
동일한 전체 입력 X ┤
                 └─ head 2: 독립적인 Q/K/V → context 2
```

처음에는 전체 입력을 두 head에 전달하면 가중치가 섞일 것이라고 생각했다. 하지만 입력을 공유하는 것과 가중치를 공유하는 것은 다르다. 각 head는 전체 입력을 자기 가중치로 투영하므로 서로 다른 attention 패턴을 학습할 수 있다.

단, head 1은 문법, head 2는 의미처럼 역할을 사람이 미리 지정하는 것은 아니다.

### 3.2. Wrapper와 MHA의 차이

처음에는 다음처럼 생각했다.

> MHA는 출력 차원을 head 수로 나누므로 head마다 수행하는 행렬 연산량 자체가 줄어들어 wrapper보다 빠르다.

하지만 같은 입력·출력 차원과 head 수를 비교하면, 대응하는 계산의 이론적인 주요 산술 연산량은 같다. 차이는 작은 연산을 반복 호출하는지, 큰 행렬 연산과 head 배치 처리로 묶는지에 있다.

예를 들어 `d_in = d_out = 512`, `H = 8`, `D = 64`인 Q 투영을 비교하면:

```text
Wrapper:
  (512 → 64) Linear를 head마다 실행 × 8

MHA:
  (512 → 512) Linear 한 번 실행

토큰 하나당 주요 곱셈량:
  512 × 64 × 8 = 512 × 512
```

K/V 투영도 같은 관계다. Attention 계산 역시 wrapper는 각 head에 대해 함수를 호출하고, MHA는 `(B, H, T, D)`를 전달해 모든 head를 한 번에 처리한다.

따라서 “연산 횟수가 같다”는 표현도 구분이 필요하다.

- 주요 산술 연산량: 대응하는 두 방식이 같다.
- Python 반복과 연산 호출 횟수: wrapper와 배치 처리 방식이 다르다.
- 실제 실행 시간: 입력 크기, head 수, device, 행렬 연산 효율 등에 따라 달라진다.

Head를 나눴다는 이유만으로 총 연산량이 줄어드는 것은 아니다. MHA는 반복 호출을 줄이고 큰 연산으로 묶는 데서 이점을 기대한다.

### 3.3. Q/K/V를 먼저 투영한 뒤 나눠도 되는 이유

독립적인 head별 선형 투영을 하나의 큰 행렬 곱으로 묶을 수 있기 때문이다.

행벡터에 오른쪽에서 곱하는 가중치 표기에서는 다음 관계가 성립한다.

```text
X @ [W₁ | W₂] = [X @ W₁ | X @ W₂]
```

노트에서 그린 토큰 `X = [x₁, x₂]`, 가중치 `(2, 4)` 예시로 풀면:

```text
                 ┌ w11  w12 │ w13  w14 ┐
[x₁, x₂] @       │          │          │
                 └ w21  w22 │ w23  w24 ┘
                      head 1 │ head 2

= [x₁w11 + x₂w21, x₁w12 + x₂w22,
   x₁w13 + x₂w23, x₁w14 + x₂w24]
```

처음 두 출력은 head 1의 가중치 영역에, 뒤 두 출력은 head 2의 가중치 영역에 의존한다. 모든 가중치 영역을 계산하지만, 각 head의 출력은 대응하는 가중치 영역으로만 계산된다.

따라서 하나의 큰 행렬 곱으로 구한 결과를 출력 feature 기준으로 구분할 수 있다.

```text
[q₁, q₂, q₃, q₄]
        ↓ view(H=2, D=2)
[[q₁, q₂], [q₃, q₄]]
```

이것이 노트에서 말한 “행렬 곱 연산의 블록화”의 의미다. 입력까지 분리하는 블록 대각 행렬 구조는 아니며, 각 head의 출력은 입력 `[x₁, x₂]` 전체를 사용한다.

PyTorch의 `nn.Linear`는 weight를 `(d_out, d_in)`으로 저장한다. 위 그림의 `(d_in, d_out)` 행렬은 코드에서 `self.W_query.weight.T`에 해당한다. 설명에서는 bias를 생략했지만 bias가 있어도 출력 구간별로 나눌 수 있다.

### 3.4. Feature 축으로 context를 결합하는 이유

Head별로 계산한 같은 토큰의 context를 이어 붙여, 분리 전과 같은 전체 feature 차원으로 복원하기 위해서다.

Head 수와 feature 차원은 같은 의미가 아니다.

```text
d_out = H × D

전체 출력 차원 8 = head 2개 × head당 feature 4개
```

- `B`: 배치 크기
- `T`: 시퀀스의 토큰 수
- `H`: head 개수
- `D`: head 하나에서 토큰을 표현하는 벡터의 차원, 즉 `head_dim`

Head별 context shape는 `(B, T, D)`다. 여기서 `dim=-1`은 마지막 feature 축을 가리키며, 역순으로 순회한다는 뜻이 아니다.

```text
           head 1       head 2
토큰 1     [a, b]       [g, h]
토큰 2     [c, d]       [i, j]
토큰 3     [e, f]       [k, l]
                  ↓ cat(dim=-1)
토큰 1     [a, b, g, h]
토큰 2     [c, d, i, j]
토큰 3     [e, f, k, l]
```

토큰 수는 유지하면서 토큰 하나에 각 head의 정보를 모두 담는다.

```text
head별 (B, T, D) × H개 → 결합 후 (B, T, H × D)
```

토큰 축으로 붙이면 같은 토큰의 결과가 별도 토큰처럼 늘어난다. 더하거나 평균내면 head별 값이 즉시 섞인다. Feature 축 concat은 같은 토큰의 head별 결과를 그대로 보존한 뒤 `out_proj`에서 조합할 수 있게 한다.

여기서 “복원”은 분리 전 Q/K/V의 값으로 되돌린다는 뜻이 아니다. Attention으로 새로 계산한 context들을 `(B, T, d_out)` 구조로 모으는 것이다.

### 3.5. 왜 `transpose(1, 2)`를 사용하는가

Q/K/V의 출력 feature를 head별로 나누면 shape는 `(B, T, H, D)`가 된다.

```text
축 번호:  0  1  2  3
shape:   (B, T, H, D)
```

Day 4 attention 함수는 마지막 두 축을 `(토큰, feature)`로 사용한다. 따라서 T와 H의 위치를 교환해야 한다.

```python
queries = queries.view(B, T, H, D)
queries = queries.transpose(1, 2)  # (B, H, T, D)
```

이제 head마다 토큰 간 관련도를 계산할 수 있다.

```text
Q:     (B, H, T, D)
Kᵀ:    (B, H, D, T)
score: (B, H, T, T)
```

전체 흐름은 다음과 같다.

```text
Q/K/V 투영     (B, T, d_out)
head 분리      (B, T, H, D)
축 교환        (B, H, T, D)
attention      (B, H, T, D)   ← context
역축 교환      (B, T, H, D)
feature 결합   (B, T, d_out)
out_proj       (B, T, d_out)
```

결합 시에는 축을 교환한 tensor가 연속적인 메모리 배치가 아닐 수 있어 `contiguous()` 후 `view`한다.

```python
context_vec = context_vec.transpose(1, 2)
context_vec = context_vec.contiguous().view(B, T, self.d_out)
```

Wrapper의 `cat`과 MHA의 역축 교환·결합은 모두 같은 토큰의 head별 feature를 이어 붙이는 작업이다.

## 4. 테스트 검증과 구현 기록

기존 `tests/test_attention.py`는 유지하고, wrapper 전용 테스트를 별도로 추가했다. 두 구현을 독립적으로 검증할 수 있도록 구성했다.

검증 항목:

- 출력과 attention weight shape
- Softmax weight의 행 합
- 미래 weight 차단, 대각선 유지, 미래 입력 변경 시 과거 출력 불변
- Mask 비활성화와 배치 독립성
- Head별 투영·scaling, context concat 순서
- Attention dropout과 반환 weight
- 각 head의 Q/K/V 및 `out_proj` gradient
- Device 이동

프로젝트 루트에서 실행한다.

```bash
conda activate gpt-lab

# Wrapper 전용 테스트
python -m pytest tests/test_attention_wrapper.py -v

# Head 배치 처리 버전 테스트
python -m pytest tests/test_attention.py -v

# 함께 실행
python -m pytest tests/test_attention.py tests/test_attention_wrapper.py -q
```

통합 실행 당시 결과는 **46 passed, 1 skipped**였다. CUDA 테스트 skip은 Mac에서 CUDA를 사용할 수 없어 발생한 것이며 실패가 아니다.

이 결과는 각 구현이 자신의 테스트를 통과했다는 뜻이다. 같은 가중치를 넣어 두 구현의 출력과 gradient를 직접 비교하는 동등성 검증까지 완료한 것은 아니다.

AI 활용 및 구현 범위:

- AI가 두 클래스의 생성자와 학습용 TODO, wrapper 전용 테스트를 제공했다.
- Wrapper의 핵심 `forward`는 직접 작성하고, 반환값·축·head의 의미에 대해 질문하며 수정했다.
- `src/attention.py`는 직접 적은 단계별 주석을 기준으로 AI에 `forward` 구현을 요청했다.
- Head 배치 처리의 shape 변화와 큰 투영 행렬을 나눌 수 있는 이유를 예시와 그림으로 확인했다.

## 5. 후속 실험 — Wrapper와 head 배치 처리의 성능 비교

아직 성능 실측은 진행하지 않았다. 아래는 후속 실험 계획이다.

### 5.1. 출력 동등성부터 확인

- Wrapper의 head별 Q/K/V weight를 배치 처리 버전의 대응하는 출력 행 구간에 복사한다.
- Q/K/V bias와 `out_proj`도 동일하게 맞춘다.
- Dropout을 끄고 같은 입력에 대해 출력·head별 weight·gradient를 허용 오차 내에서 비교한다.
- 같은 seed만 사용하는 것으로는 동일한 가중치가 보장되지 않으므로 직접 복사한다.

### 5.2. 전체 차원을 고정하고 head 수를 변경

| 설정 | 첫 비교에 사용할 값 |
| --- | --- |
| B | 8 |
| T | 128 |
| d_in, d_out | 256 |
| H | 1, 2, 4, 8, 16 |
| D | 256 / H |
| Dropout | 0 |

이 설정에서는 전체 학습 파라미터 수를 유지하면서 head별 반복 호출과 배치 처리의 차이를 관찰할 수 있다. 이후 H를 고정하고 T와 B를 변화시킨다.

### 5.3. 측정 조건

- 동일한 입력·가중치·dtype·device·CPU thread 수를 사용한다.
- CPU와 MPS를 구분해 기록한다.
- 두 방식 모두 일반 eager 실행으로 비교한다.
- Warm-up 후 반복 실행한 시간의 중앙값과 처리량을 기록한다.
- 추론 forward와 학습 forward + backward를 별도로 측정한다.
- MPS 측정 전후에는 `torch.mps.synchronize()`로 비동기 실행을 동기화한다.

배치 처리 방식이 반복 호출을 줄여 유리할 수 있지만, 몇 개의 head부터 차이가 나타나는지는 입력 크기와 실행 환경에 따라 실제로 측정해야 한다.

## 6. 최종 정리

Multi-Head Attention은 입력 토큰을 여러 그룹으로 나누는 것이 아니다. 전체 입력을 서로 다른 Q/K/V 가중치로 투영하고, 각 head가 독립적으로 정보를 모은 뒤 같은 토큰의 결과들을 결합하는 구조다.

Wrapper와 head 배치 처리는 이 구조를 서로 다른 실행 방식으로 표현한다. 이번 구현에서 가장 어려웠던 부분은 attention 공식 자체보다, head의 실체와 반환값, feature 축, 그리고 shape 변환을 실제 코드와 연결하는 일이었다.
