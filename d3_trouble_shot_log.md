# Day 3 Dataset 트러블슈팅 기록

## 1. 환경과 실행 명령

- 작업: Day 3 — Next-token Dataset과 Embedding
- 작업 파일: `src/dataset.py`
- 환경: Apple Silicon Mac / Conda `gpt-lab`
- Python: `3.12.16`
- PyTorch: `2.15.0`

프로젝트 루트에서 실행한다.

```bash
conda activate gpt-lab

# 전체 Dataset 테스트
python -m pytest tests/test_dataset.py -v

# input과 target의 한 칸 이동 테스트
python -m pytest tests/test_dataset.py::TestGPTDatasetV1::test_target_is_input_shifted_by_one -v

# 샘플 수와 마지막 target 테스트
python -m pytest tests/test_dataset.py::TestGPTDatasetV1::test_number_of_samples -v
```

아래 실패 로그는 디버깅 당시 출력에서 핵심 부분을 발췌했다. 최종 예외 메시지는 공유하지 않아, 이 발췌만으로 예외 종류를 확정하지 않았다.

## 2. TODO — `GPTDatasetV1.__init__`

### 2.1. 샘플 누적 대신 덮어쓰기

#### 초기 코드

```python
st = 0
while st < len(token_ids):
    self.input_ids = torch.tensor(token_ids[st:st+max_length])
    self.target_ids = torch.tensor(
        token_ids[st+stride:st+stride+max_length]
    )
    st += 1
```

각 반복에서 tensor를 직접 대입했다. 하지만 대입은 기존 리스트를 tensor로 교체하며, 다음 반복에서는 이전 샘플을 덮어쓴다.

#### 실패 로그

```text
_ TestGPTDatasetV1.test_target_is_input_shifted_by_one _

> x, y = _ds(100, 8, 8)[0]
```

첫 샘플을 가져오는 과정에서 실패했다. AI가 “기존 리스트에 추가하는가, 변수 자체를 tensor로 교체하는가?”라고 질문했고, 각 샘플을 누적하려면 `append`가 필요하다고 답했다.

#### 현재 코드

```python
self.input_ids.append(torch.tensor(token_ids[st:st+max_length]))
self.target_ids.append(torch.tensor(token_ids[st+1:st+1+max_length]))
```

초기 코드의 마지막 input 조각은 원소 하나만 남는다. 이 상태의 `self.input_ids[0]`은 길이 `max_length`인 샘플이 아니라 스칼라 tensor가 된다. 샘플 tensor 자체와, 여러 샘플을 담는 리스트를 구분해야 한다는 것을 배웠다.

또한 `token_ids[99:107]`에서 범위 초과 오류가 난다고 생각했지만, Python 슬라이싱은 존재하는 부분만 반환한다. 오류가 없더라도 길이가 부족한 샘플이 만들어질 수 있었다.

### 2.2. target 이동량과 stride 혼동

#### 초기 코드

```python
self.target_ids = torch.tensor(
    token_ids[st+stride:st+stride+max_length]
)
st += 1
```

AI가 `max_length=8`, `stride=4`일 때 target은 1과 4 중 어디서 시작해야 하는지 질문했다. 처음에는 target도 4부터 시작한다고 답했다.

하지만 GPT의 학습 목표는 바로 다음 토큰을 예측하는 것이므로, target은 input보다 항상 한 칸 뒤에서 시작한다.

```text
첫 샘플
input:  [0, 1, 2, 3, 4, 5, 6, 7]
target: [1, 2, 3, 4, 5, 6, 7, 8]

stride=4인 다음 샘플
input:  [4, 5, 6, 7, 8, 9, 10, 11]
target: [5, 6, 7, 8, 9, 10, 11, 12]
```

#### 현재 코드

```python
self.target_ids.append(torch.tensor(token_ids[st+1:st+1+max_length]))
st += stride
```

- target의 한 칸 이동: 다음 토큰 예측이라는 학습 목표
- stride: 다음 샘플 시작점까지 이동하는 거리

AI와의 문답으로 두 이동량의 역할을 구분한 뒤, target 시작점을 `st + 1`로 바꾸고 다음 샘플로 이동할 때는 `stride`를 적용했다.

### 2.3. 테스트 통과 후 발견한 종료 조건 오류

#### 중간 수정 코드

앞선 내용을 수정한 뒤 제공된 Dataset 테스트가 통과했다. 당시 종료 조건은 다음과 같았다.

```python
while st < len(token_ids):
    if len(token_ids) == max_length:
        break
    if st > len(token_ids) - stride:
        break
```

AI에게 현재 코드를 직접 읽도록 요청했고, 코드 검토에서 종료 기준에 문제가 남아 있음을 발견했다.

샘플의 길이를 보장해야 하는데, 이동 간격인 `stride`를 종료 기준에 사용한 것이다.

<b>반례</b>

토큰 10개, `max_length=8`, `stride=2`인 경우를 확인했다.

```text
st=2에서도 기존 종료 조건을 통과한다.

input:  token_ids[2:10] → 8개
target: token_ids[3:11] → 7개
```

슬라이싱은 범위를 넘어도 오류를 내지 않으므로, 길이가 부족한 target이 저장될 수 있었다.

#### 현재 코드

target의 마지막 인덱스는 `st + max_length`다. 이 인덱스의 토큰이 존재해야 하므로, AI에게 다음 조건을 제안받아 반영했다.

```python
st = 0
while st + max_length < len(token_ids):
    self.input_ids.append(torch.tensor(token_ids[st:st+max_length]))
    self.target_ids.append(torch.tensor(token_ids[st+1:st+1+max_length]))
    st += stride
```

이 조건으로 기존의 두 `break` 조건을 대체했다. `stride`는 시작점 이동에만 사용한다.

제공 테스트를 통과했다고 모든 입력에서 올바른 것은 아니라는 것을 배웠다. `stride`와 `max_length`가 다른 작은 반례로 경계 조건을 확인해야 한다.

## 3. 최종 검증 및 AI 활용 기록

- 샘플 누적, target 이동량, stride 적용을 수정한 뒤 제공 테스트 통과를 확인했다.
- 정답 구현 대신 질문을 통한 디버깅을 요청했다.
- 대입과 누적의 차이, 슬라이싱 동작, target 이동량과 stride의 차이를 설명받고 직접 코드를 수정했다.
- 이후 AI의 코드 검토로 종료 조건의 추가 오류를 발견했다.
- 종료 조건은 AI에게 구체적인 코드 제안을 받아 반영했다.
- 문서 작성 시 종료 조건 수정 후의 테스트는 다시 실행하지 않았으므로, 현재 코드의 최종 결과는 아래 명령으로 확인하여 추가 기록한다.

```bash
python -m pytest tests/test_dataset.py -v
```

추가로 토큰 10개, `max_length=8`, `stride=2`에서 샘플이 하나만 생성되고, input과 target의 길이가 모두 8인지 확인한다.

과제의 AI 활용 기록은 `REPORT.md`에도 반영한다.
