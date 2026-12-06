# Day 4 Scaled Dot-Product Attention 트러블슈팅 기록

## 1. 환경과 실행 명령

- 작업: Day 4 — Scaled Dot-Product Attention
- 작업 파일: `src/attention_practice.py`
- 테스트 파일: `tests/test_attention_practice.py`
- 환경: Apple Silicon Mac / Conda `gpt-lab` (이전 Day 기록 기준)

프로젝트 루트에서 실행한다.

```bash
conda activate gpt-lab

# 전체 Attention 테스트
python -m pytest tests/test_attention_practice.py -v

# 첫 실패에서 중단
python -m pytest tests/test_attention_practice.py -v -x

# scaling 및 4차원 입력(Multi-Head 재사용) 테스트
python -m pytest tests/test_attention_practice.py::TestScalingAndSoftmax::test_scaled_by_sqrt_d -v
python -m pytest tests/test_attention_practice.py::TestReuseForMultiHead -v
```

이 문서는 단순 문법·메서드명 오류를 제외하고, 텐서 차원과 attention 계산 구조에서 헷갈린 부분을 중심으로 정리했다. 디버깅 중 실제 실패 로그는 별도로 공유되지 않아 임의로 작성하지 않았다.

## 2. TODO — `scaled_dot_product_attention`

### 2.1. Q·K·V와 텐서 차원 이해: `(B, T, D)`와 `(B, H, T, D)`

처음에는 입력 `queries, keys, values (..., T, D)`를 보고 각 Q, K, V가 별도의 사용자 정의 객체인지, 그리고 `T`, `D`가 객체의 속성인지 헷갈렸다.

하지만 `queries`, `keys`, `values`는 이미 선형 변환(`W_query`, `W_key`, `W_value`)을 거친 `torch.Tensor`이며, `(..., T, D)`는 각 축의 크기를 설명하는 shape 표기다.

| 기호 | 의미 | 예시 |
| --- | --- | --- |
| `B` | 배치 크기(한 번에 처리하는 샘플 수) | 문장 2개 |
| `H` | Attention head 개수 (Multi-Head에서 추가) | head 3개 |
| `T` | 시퀀스 길이(토큰 수) | 토큰 5개 |
| `D` | 각 토큰을 표현하는 벡터의 차원 수 | 숫자 4개 |

#### - 왜 마지막 두 축 (T, D) 만으로 연산해야 하는가?

이 함수는 Day 4에서는 단일 head 입력 (B, T, D)로 연습하고, Day 5의 `MultiHeadAttention`에서는 head 축이 추가된 (B, H, T, D)를 그대로 넣어 재사용한다.

```text
Day 4 (단일 head):  (B, T, D)     -> 앞쪽 차원 1개: (B)
Day 5 (multi-head): (B, H, T, D) -> 앞쪽 차원 2개: (B, H)
```

앞쪽 차원의 개수(`B`인지 `B, H`인지)에 의존해 양수 축 번호를 고정하면 4차원 입력에서 축이 어긋난다. 반면 음수 인덱스 `-2`(토큰 축 `T`), `-1`(벡터 축 `D`)만 사용하면 앞쪽 차원이 몇 개든 동일한 코드로 모든 배치와 head를 한 번에 계산할 수 있다.

#### - score가 (..., T, T) 가 되는 과정

현재 코드:

```python
attn_score = queries @ keys.transpose(-2, -1)
```

행렬 곱 `@`은 앞쪽 차원 `(B)` 또는 `(B, H)`를 그대로 유지한 채 마지막 두 축끼리만 행렬 곱을 수행한다.

```text
queries:                 (..., T, D)
keys.transpose(-2, -1):  (..., D, T)
-------------------------------------
attn_score:              (..., T, T)
```


결과 텐서 `attn_score`의 마지막 두 축 (T, T)에서 (i, j) 위치의 값은 i번째 query 토큰과 j번째 key 토큰의 내적 결과다. 

## 3. 최종 검증 및 AI 활용 기록

- Q,K,V의 대한 이해와 차원 의미((B, H, T, D)), dropout 적용 방식, 스케일링 및 반환값 오류를 질문해 설명과 예시를 받았다.

```bash
python -m pytest tests/test_attention_practice.py -v
```

과제의 AI 활용 기록은 `REPORT.md`에도 반영한다.
