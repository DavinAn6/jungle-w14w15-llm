# Day 2 BPE 트러블슈팅 기록

## 1. 환경과 실행 명령

- 작업: Day 2 — byte-level BPE
- 작업 파일: `src/bpe.py`
- 환경: Apple Silicon Mac / Conda `gpt-lab`
- Python: `3.12.16`
- PyTorch: `2.15.0`

프로젝트 루트에서 실행한다.

```bash
conda activate gpt-lab

# 전체 BPE 테스트
python -m pytest tests/test_bpe.py -v

# 병합 순서 테스트
python -m pytest tests/test_bpe.py::TestTrain::test_merges_match_hand_calculation -v

# 새 토큰의 bytes와 ID 등록 테스트
python -m pytest tests/test_bpe.py::TestTrain::test_new_token_bytes_and_ids -v
```

아래 실패 로그는 디버깅 당시 출력에서 핵심 부분을 발췌했다.

## 2. TODO 1 — `get_pair_counts`

### 2.1. 두 번 순회하는 방식에서 한 번 순회하는 방식으로 변경

처음에는 인접 쌍을 유일한 키로 등록한 뒤, 다시 순회하며 횟수를 세는 방식으로 생각했다. 이 로직을 바탕으로 AI가 제안하고 작성한 초기 코드는 다음과 같다.

```python
reslt = {}
for pair in zip(ids, ids[1:]):
    reslt[pair] = 0

for pair in zip(ids, ids[1:]):
    reslt[pair] += 1

return reslt
```

이후 `zip` 없이 인덱스로 인접 쌍을 만드는 방법과, 한 번의 순회로 끝내는 방법을 질문했다. 현재 코드는 다음과 같다.

```python
pair = {}
for i in range(len(ids)-1):
    target = (ids[i], ids[i+1])
    if target not in pair:
        pair[target] = 0
    pair[target] += 1

return pair
```

딕셔너리의 키는 중복되지 않으므로 별도의 유일한 쌍 목록을 만들 필요가 없었다. 처음 등장한 쌍만 초기화하고, 모든 등장에 대해 횟수를 증가시키면 된다.

### 2.2. 최초 발견한 쌍을 왜 0으로 초기화하는가?

처음 쌍을 발견했으니 `1`로 초기화해야 하는 것 아닌지 질문했다.

```python
if target not in pair:
    pair[target] = 0
pair[target] += 1
```

`+= 1`은 `if` 바깥에 있으므로 처음 발견했을 때도 실행된다.

```text
최초 발견: 키 생성 → 0으로 초기화 → 1 증가 → 횟수 1
다시 발견: 초기화 생략 → 기존 횟수에 1 증가
```

이 구조에서 초기값을 `1`로 바꾸면 첫 등장부터 `2`로 집계된다. 초기화 한 줄만 보는 것이 아니라, 그 뒤에 실행되는 코드까지 따라가야 한다는 것을 배웠다.

초기 두 번 순회 구현은 `TestGetPairCounts`의 테스트 3개가 통과했다. 현재 한 번 순회 구현의 결과는 최종 테스트에서 별도로 확인한다.

## 3. TODO 3 — `BPETokenizer.train`

### 3.1. `ids`와 `merges`의 역할 혼동

#### 초기 코드

```python
self.merges = merge_pair(ids, tok_pair, cur_id)
```

병합 결과를 `self.merges`에 저장했다. 하지만 `merge_pair`의 반환값은 병합에 사용한 쌍이 아니라, 병합 후의 토큰 ID 목록이다. 또한 원본 `ids`를 직접 수정하지 않는다.

#### 중간 수정과 실패 로그

```python
new_ids = merge_pair(ids, tok_pair, cur_id)
self.merges = new_ids
ids = new_ids
```

이렇게 바꾸면 다음 반복에 사용할 `ids`는 갱신되지만, `self.merges`에는 여전히 잘못된 종류의 데이터가 들어간다.

```text
AssertionError: merge 순서가 다릅니다: [262, 104, 262, 101, 103].

실제: [262, 104, 262, 101, 103]
기대: [(101, 101), (101, 102), (260, 261)]
```

#### 현재 코드

```python
new_ids = merge_pair(ids, tok_pair, cur_id)
self.merges.append(tok_pair)
ids = new_ids
```

| 변수 | 담아야 하는 데이터 | 갱신 방식 |
| --- | --- | --- |
| `ids` | 현재 병합 상태의 토큰 ID 목록 | 새 목록으로 교체 |
| `self.merges` | 병합에 사용한 ID 쌍의 순서 있는 기록 | 선택한 `tok_pair`를 누적 추가 |

AI와의 문답으로 두 변수의 역할을 구분한 뒤, 요청에 따라 AI가 `self.merges = new_ids`를 `self.merges.append(tok_pair)`로 수정했다.

### 3.2. 빈도 동률 처리

#### 초기 코드

```python
tok_pair = max(counts, key=counts.get)
```

이 표현은 가장 높은 빈도의 value가 아니라, 그 빈도를 가진 key인 토큰 쌍을 반환한다. 다만 빈도가 같을 때 ID가 작은 쌍을 선택한다는 과제 규칙은 명시하지 않았다.

#### 실패 로그

```text
AssertionError: merge 순서가 다릅니다:
[(101, 101), (260, 101), (261, 102)]

기대:
[(101, 101), (101, 102), (260, 261)]
```

첫 병합 후 `(260, 101)`과 `(101, 102)`의 빈도가 같았다. 과제에서는 첫 ID가 작은 `(101, 102)`를 선택해야 하지만, 기존 코드는 `(260, 101)`을 선택했다.

#### 현재 코드

```python
tok_pair = sorted(counts, key=lambda p: (-counts[p], p[0], p[1]))[0]
```

정렬 기준은 다음 순서로 적용된다.

1. `-counts[p]`: 빈도가 높은 쌍 우선
2. `p[0]`: 빈도가 같으면 첫 ID가 작은 쌍 우선
3. `p[1]`: 첫 ID도 같으면 두 번째 ID가 작은 쌍 우선

`sorted`는 기본적으로 오름차순 정렬하므로 빈도에 음수를 붙였다. 정렬 결과의 첫 번째 원소가 원하는 쌍이다.

AI에게 `sorted`와 `lambda` 문법을 설명받고, 이 방식으로 변경해 달라고 요청했다. 변경 후 다음 단일 테스트의 통과를 확인했다.

```text
tests/test_bpe.py::TestTrain::test_merges_match_hand_calculation PASSED
1 passed
```

이 결과는 병합 순서 테스트 하나의 통과이며, 전체 BPE 테스트 통과를 의미하지는 않는다.

### 3.3. 토큰 ID 덧셈과 bytes 연결 혼동

#### 초기 코드

```python
tok_bytes = tok_pair[0] + tok_pair[1]
```

`tok_pair`에는 bytes가 아니라 정수 ID가 들어 있다. 따라서 `(101, 101)`을 선택하면 `b'aa'`가 아니라 `101 + 101 = 202`가 저장됐다.

#### 실패 로그

```text
assert [t.id_to_token[i] for i in (260, 261, 262)] == [b"aa", b"ab", b"aaab"]
AssertionError: assert [202, 203, 521] == [b'aa', b'ab', b'aaab']
At index 0 diff: 202 != b'aa'
```

병합 순서가 맞더라도, 새 토큰에 등록한 값의 타입과 내용은 틀릴 수 있었다.

#### 현재 코드

```python
tok_bytes = self.id_to_token[tok_pair[0]] + self.id_to_token[tok_pair[1]]
self.token_to_id[tok_bytes] = cur_id
self.id_to_token[cur_id] = tok_bytes
```

먼저 각 ID가 가리키는 bytes를 조회한 뒤, 두 bytes를 연결해야 한다.

```text
ID 덧셈:    101 + 101 = 202
bytes 연결: b'a' + b'a' = b'aa'
```

AI가 실패 로그를 바탕으로 ID와 bytes의 차이를 설명하고, 어느 딕셔너리로 조회해야 하는지 질문했다. 현재 소스에는 bytes를 조회해 연결하는 코드가 반영되어 있다. 이 수정 이후의 전체 테스트 통과 여부는 별도로 확인해야 한다.

## 4. 최종 검증 및 AI 활용 기록

- AI의 설명뿐 아니라 코드 작성·수정 도움도 받았다.
- TODO 1의 초기 두 번 순회 구현, 인덱스 기반 한 번 순회 예시를 제공받았다.
- TODO 3의 `self.merges.append(tok_pair)` 변경과 동률 처리 정렬식 변경은 요청에 따라 AI가 직접 반영했다.
- 토큰 ID와 bytes의 차이는 실패 로그와 작은 예시로 확인했다.
- 이 문서 작성 시 전체 테스트를 다시 실행하지 않았으므로, 현재 코드의 최종 결과는 아래 명령으로 확인하여 추가 기록한다.

```bash
python -m pytest tests/test_bpe.py -v
```

과제의 AI 활용 기록은 `REPORT.md`에도 반영한다.
