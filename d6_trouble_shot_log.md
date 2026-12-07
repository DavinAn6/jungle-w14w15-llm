# Day 6 Transformer 구성 요소 트러블슈팅 기록

## 1. 작업 범위

- 작업 파일: `src/model.py`
- 구현 범위: `LayerNorm.forward`, `FeedForward.__init__`, `TransformerBlock.forward`
- 학습 방식: 직접 구현한 코드를 바탕으로, 한 질문씩 논리 근거를 설명하며 이해 확인

`GPTModel.forward`와 텍스트 생성은 이번 기록의 범위에서 제외한다.

## 2. FFN 인풋값 미스

처음 구현에서는 attention 경로의 결과를 `t_reslt`에 저장했지만, 두 번째 정규화에는 원래 입력 `x`를 전달했다.

```python
t_reslt = shortcut + drop1

shortcut = t_reslt
temp2 = self.norm2(x)
```

이렇게 하면 FFN이 attention으로 새로 모은 정보를 입력으로 받지 못한다. Attention 경로에서 갱신한 값을 다음 FFN 경로에 전달해야 한다.

```python
shortcut = t_reslt
temp2 = self.norm2(t_reslt)
```

현재 코드에서 이 수정이 반영된 것을 확인했다. 블록의 흐름은 다음과 같다.

```text
x → norm1 → attention → dropout → + x
                                  
a → norm2 → FFN       → dropout → + a
```

각 경로의 shortcut은 해당 경로에 들어가기 직전의 값이다. 두 번째 경로에서는 원래 블록 입력이 아니라 첫 번째 경로의 결과를 사용한다.

## 3. LayerNorm에서 헷갈린 부분

### 3.1. feature 축으로만 정규화 하는 이유

입력 shape가 (B, T, emb_dim)일 때 LayerNorm은 각 토큰 벡터 내부의 feature들을 기준으로 평균과 분산을 계산한다.

```python
mean = x.mean(dim=-1, keepdim=True)
var = x.var(dim=-1, keepdim=True, unbiased=False)
```

토큰 축 `dim=1`로 계산하면 서로 다른 토큰의 값이 정규화 통계에 함께 들어간다. 그러면 특정 토큰의 정규화 결과가 다른 토큰에 의존하게 된다. Causal 모델에서는 미래 토큰의 정보가 유입될 수도 있다.

따라서 토큰 간 정보를 섞지 않고, 토큰 하나의 feature 축에서 정규화한다. 분산은 제공된 구현 조건에 따라 unbiased=False를 사용한다.

### 3.2. 평균값의 개수 혼동 

처음에는 입력이 `(2, 3, 4)`라면 평균의 shape도 `(2, 3, 4)`여야 한다고 생각했다. 평균값의 개수를 물었을 때도 feature 수인 4개로 답했다.

하지만 각 차원의 의미는 다음과 같다.

```text
B = 2: 시퀀스 2개
T = 3: 각 시퀀스에 토큰 3개
emb_dim = 4: 각 토큰에 숫자 4개
```

토큰 하나의 숫자 4개를 평균내면 평균 하나가 나온다.

```text
시퀀스 1: 토큰 1 → 평균 1개
          토큰 2 → 평균 1개
          토큰 3 → 평균 1개

시퀀스 2: 토큰 1 → 평균 1개
          토큰 2 → 평균 1개
          토큰 3 → 평균 1개

총 평균값: 2 × 3 = 6개
```

```text
입력                                (2, 3, 4)
mean(dim=-1, keepdim=True)           (2, 3, 1)
mean(dim=-1, keepdim=False)          (2, 3)
```

핵심은 평균에 사용한 숫자의 개수와, 계산 결과로 남는 평균값의 개수를 구별하는 것이다.

### 3.3. scale , shift 의 목적

처음에는 정규화로 강제한 분포에서 원래 토큰 표현을 살려주는 용도라고 설명했다.

정확히는 평균 0, 분산 약 1로 정규화한 뒤, 모델에 필요한 크기와 위치를 feature별로 다시 학습할 수 있게 하는 값이다. 원래 벡터를 복원하는 연산은 아니다.

```python
norm_x = (x - mean) / torch.sqrt(var + self.eps)
out = self.scale * norm_x + self.shift
```

평균과 분산은 각 토큰에서 계산하지만, 학습 가능한 `scale`과 `shift`는 모든 배치와 토큰에 공유된다.

`emb_dim=4`일 때 파라미터 수를 처음에는 4개라고 답했지만, 두 종류를 모두 세어야 한다.

```text
scale: [s1, s2, s3, s4] → 4개
shift: [b1, b2, b3, b4] → 4개
총 학습 파라미터: 8개
```

## 4. FeedForward에서 확인한 내용

### 4.1. GELU가 필요한 이유

```text
emb_dim → Linear → 4 × emb_dim → GELU → Linear → emb_dim
```

중간에 GELU가 없으면 두 Linear는 하나의 affine 변환으로 합칠 수 있다. 차원만 확장했다가 줄이는 것으로는 비선형 표현력을 얻지 못하므로, 중간에 비선형 활성화 함수가 필요하다.

### 4.2. FFN은 토큰끼리 정보를 섞지 않는다

`nn.Linear`는 마지막 feature 축에 적용된다. 같은 FFN이 모든 토큰에 적용되지만, 각 토큰의 벡터는 독립적으로 변환된다.

```text
입력       (B, T, emb_dim)
확장       (B, T, 4 × emb_dim)
GELU       (B, T, 4 × emb_dim)
출력       (B, T, emb_dim)
```

토큰 사이의 정보를 모으는 역할은 attention에 있고, FFN은 각 토큰이 가진 feature를 변환한다.

## 5. Residual에서 확인한 내용

정규화 전 값을 shortcut으로 보관하는 이유는, 역전파에서 shortcut 경로를 미분했을 때 1을 보장해 주기 위해서다.

```text
y = x + F(LayerNorm(x))
```

여기서 직접 더해지는 `x`를 자기 자신으로 미분하면 1이다. 다만 이것은 shortcut 경로에 한정된 미분값이다. 

## 6. 검증 및 AI 활용 기록

- `LayerNorm`, `FeedForward`, `TransformerBlock`의 코드를 직접 작성했다.
- AI에 완성된 설명을 먼저 요청하기보다, 한 질문씩 구현의 논리 근거를 물어보도록 요청했다.
- 질문을 통해 FFN 입력 연결 오류, 평균 shape와 값의 개수, `scale`·`shift`의 파라미터 수에서 혼동을 확인했다.
- 비선형 활성화의 필요성, FFN의 토큰별 독립 처리, residual 덧셈을 위한 차원 일치도 설명하며 확인했다.
- FFN 입력이 `norm2(t_reslt)`로 수정된 것은 현재 코드에서 확인했다.
- 이번 확인 과정에서는 테스트를 실행하지 않았다. 따라서 테스트 통과 결과는 기록하지 않는다.

## 7. 최종 정리

구현 흐름은 이해했지만, tensor의 축을 줄였을 때의 shape와 학습 파라미터 개수를 정확히 세는 데 혼동이 있었다.

정규화·FFN·residual 각각의 역할을 분리해서 이해하고, attention 이후 갱신된 값이 다음 경로로 이어지는지 확인하는 것이 중요했다.
