# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| 팀 확인 | 팀 확인 | 팀 확인 | 개인 브랜치 `JSZeroDev`에서 구현·검증 후 팀 리뷰와 병합 |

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

사전 학습은 원문을 한 토큰 밀어 정답을 만들고, 각 위치에서 다음 토큰의 점수가 높아지게 학습한다. 감성 분류는 같은 백본에서 얻은 리뷰당 점수 한 줄을 긍정·부정 라벨과 비교한다.

---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)
- UTF-8 바이트에서 인접 쌍의 빈도를 세고 동률이면 ID가 작은 쌍을 먼저 병합한다. 학습한 규칙으로 인코딩하고, ID의 바이트를 이어 디코딩한다.

### 2.2 Dataset (`GPTDatasetV1`)·Embedding
- 슬라이딩 윈도로 입력과 정답을 한 위치씩 어긋나게 자른다. 토큰 임베딩과 위치 임베딩을 더해 종류와 위치를 함께 전달한다.

### 2.3 Attention (single-head, causal multi-head)

- Day 4에서 Q·K 내적을 스케일링하고 미래 위치를 가렸다. softmax 가중치로 V를 합산해 문맥 벡터를 구했다.
- Day 5에서 토큰별 Q·K·V의 성분을 헤드로 나눈 뒤, 축을 바꿔 같은 헤드에 모든 토큰을 모았다. Day 4 함수에 한 번에 넘겨 헤드별 문맥 벡터를 얻고, 같은 토큰의 결과를 이어 붙인 뒤 출력 투영을 적용했다.

### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)
- Day 6에서 마지막 성분 축을 정규화하는 LayerNorm과 토큰별 FeedForward를 구현했다. Attention과 FeedForward 경로마다 입력을 보관하고 변환 결과에 더했다.

- Day 7에서 토큰·위치 임베딩부터 logits까지 연결했다. 생성은 마지막 위치의 최고점 후보 ID를 붙이고, 손실 계산은 점수와 정답을 같은 위치 순서로 펼쳤다.

### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

- 사전 학습 파라미터를 동결하고, 새 감성 출력층·마지막 블록·`final_norm`을 학습한다. 오른쪽 패딩을 제외한 마지막 실제 위치의 두 클래스 점수를 쓴다. 전부 패딩이면 위치 0을 사용한다.

---

## 3. 검증 결과

- 전체 테스트 결과 `python tools/selfcheck.py --all` **85개 통과**. Day 8은 Basic 입력 상한 회귀 테스트를 포함해 **12개 통과**.
- Day 7 초기 loss 6.012, 균등 예측 기준 `ln(300) ≈ 5.704`.
- Day 4 단위 테스트 10개 통과. `python tools/selfcheck.py --day 4` 결과는 `10 passed in 1.16s`.
- causal mask를 켜자 둘째 위치가 셋째 위치에 주는 가중치가 약 0.401에서 0으로 바뀌었다. 마스크를 유지하고 셋째 입력을 `[1, 1]`에서 `[9, -5]`로 바꿨다. 앞 두 문맥 벡터는 변경 전후 모두 `[1, 0]`, `[0.3302, 0.6698]`였고, `torch.allclose` 결과는 `True`였다.
- 스케일링 실험에서 같은 점수 행을 `√64 = 8`로 나눈 뒤 softmax를 적용하자 최대 가중치가 0.873에서 0.365로 줄었다.
- Day 5 Unit 테스트 12개 통과. `python tools/selfcheck.py --day 5` 결과는 `12 passed in 1.32s`. 출력 모양, 헤드 분리, 미래 입력의 영향 차단, 드롭아웃 전달, 투영층의 기울기를 확인했다.
- Day 6 단위 테스트 13개 통과. WSL에서 python tools/selfcheck.py --day 6 결과는 13 passed in 1.50s. LayerNorm 4개, FeedForward 4개, TransformerBlock 5개를 확인했다.
- Day 7 `python tools/selfcheck.py --day 7 --trace`에서 28개 통과. 입력 (2, 8), 블록 출력 (2, 8, 64), logits (2, 8, 300)을 확인했다.
- Tiny-batch overfit: 같은 배치로 200 step 반복해 손실 5.6743 → 0.0030.

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | 140,160 | 67 | 학습 5천 자, 1 epoch, greedy 생성 40토큰 | 5.750 → 4.556 (step 0 → 60 기록) | 5.802 → 4.434 (step 0 → 60 기록) |
| Light | 1000 | 64 | 660,224 | 800 | 학습 100,000자, 5 epoch | 7.094 → 5.459 (step 0 → 700) | 7.063 → 5.632 (같은 지점) |
| Basic | 3000 | 128 | 2,954,112 | 784 | 학습 1,500,000자, 2 epoch | 8.161 → 6.736 (step 0 → 600) | 8.162 → 6.800 (같은 지점) |

- WSL Ubuntu, Python 3.12.16, PyTorch 2.14.1+cu130, NVIDIA GeForce RTX 5080에서 실행했다. Smoke 사전 학습은 VS Code 노트북, Day 8 실행은 같은 WSL 환경을 사용했다.
- Smoke·Light·Basic 체크포인트와 손실 그래프는 `data/`에 저장했다. 로컬 실행 로그는 `data/day8_run.txt`, 측정값은 `data/day8_metrics.jsonl`이다.
- Basic BPE는 병합 규칙이 같은 임시 C++ 가속기로 9.0초에 준비했다. Smoke에서 Python 구현과 병합 순서, 토큰 바이트, 인코딩 결과가 일치했다. Basic 모델·학습 설정은 노트북 기준이다.
- Basic에서 `이 영화는` 뒤에 greedy로 40토큰을 붙였다. 길이는 2 → 42토큰이고, 출력은 “이 영화는 그려운 영화.. 이리게 나서 이러운가..정말 재미있고 이러지. 아라.. 이러운영화..정말 이러지게 한게 하다~”이었다.
- Smoke에서도 4 → 44토큰을 확인했다. 생성 바이트의 UTF-8 조합이 잘못된 곳에는 대체 문자 `�`가 표시됐다.
### 감성 분류 결과

| 백본 | 학습 / 검증 리뷰 | 최대 토큰 | epoch | 학습 가능 / 전체 파라미터 | 학습 손실 첫·마지막 기록 | 전체 검증 손실 전후 | 전체 검증 정확도 |
|---|---:|---:|---:|---:|---|---|---:|
| Smoke | 2,000 / 500 | 32 | 2 | 50,050 / 121,090 | 0.688 → 0.685 | 0.719 → 0.695 | 52.40% |
| Light | 4,000 / 800 | 64 | 3 | 198,402 / 532,482 | 0.821 → 0.477 | 0.813 → 0.683 | 60.25% |

Light 검증 예시

- “개재미없다. 감독의 연출력의 한계” · 정답 부정, 예측 긍정
- “이제서야 보게된 대 명작 연출미가 정말 훌륭하다!!!!!!!!” · 정답 긍정, 예측 긍정
- “소주미라클을 만들어라” · 정답 부정, 예측 긍정

Smoke와 Light에서 오른쪽 패딩 길이를 바꿔도 분류 점수가 같았다. Basic은 노트북 범위에 따라 사전 학습과 생성까지 실행했다.

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| Day 4 전치 연산에서 `AttributeError` | 작은 Q·K 텐서로 점수 계산 | 점수 행렬을 만들기 전에 실패 | 메서드 이름을 `transport`로 잘못 입력 | `transpose`로 고친 뒤 어텐션 테스트 10개 통과 |
| Day 6 FFN에 정규화 전 입력 전달 | 배치 1개, 토큰 2개, 토큰당 성분 4개 | FFN 입력은 norm2 출력이어야 함 | self.ff(shortcut)으로 보관한 잔차를 넘김 | self.ff(x)로 수정. AI가 작은 입력에서 norm2 출력과 실제 FFN 입력이 같은지 비교했고, selfcheck 13개가 통과했다. |
| Day 7 `NameError: name 'F' is not defined` | `TestCalcLossBatch`에서 손실 계산 | 점수와 정답을 펼친 뒤 cross entropy 호출에서 중단 | `F` 별칭이 정의되지 않음 | `torch.nn.functional.cross_entropy`로 수정해 손실 테스트 3개 통과 |
| Day 8 Basic 백본의 입력 길이 한도 초과 | Basic 한도 128, 250토큰 입력, `max_length=200` | 모델에 전달하는 길이 ≤ 128 | 잘라낼 때만 백본 한도를 적용하고 패딩에는 요청 길이를 사용 | 자르기와 패딩에 같은 상한을 적용. 긴 입력과 짧은 입력의 회귀 테스트 통과 |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| ChatGPT · Day 4 | Q·K의 행과 열, 마스크와 스케일링의 역할을 문답으로 학습하고 실험 코드와 보고서 정리를 도움받았다. | 단일 헤드 어텐션 함수를 작성하고 단위 테스트를 실행했다. | WSL에서 마스크 전후 가중치, 미래 입력 변경 전후 출력, 스케일링 전후 가중치를 직접 비교했다. |
| ChatGPT · Day 5 | 축의 의미와 순서, Day 4 함수 호출, 출력 투영층, `reshape`와 `view`의 차이를 그림과 문답으로 확인하고 코드 주석 정리를 도움받았다. | 객관식 힌트를 바탕으로 `forward`를 직접 작성했다. 반환값에 밑줄이 표시된 뒤 빠진 Day 4 함수 호출을 추가했다. | WSL의 `mini-gpt` 환경에서 Day 5 Unit 테스트와 selfcheck를 직접 실행했다. |
| ChatGPT · Day 6 | shape와 keepdim, 두 잔차 경로, 변수 x의 갱신을 문답으로 확인하고 주석과 기록 정리를 도움받았다. | LayerNorm, FeedForward, TransformerBlock을 직접 작성했다. 코드 검토 후 FFN에 넘길 값을 직접 수정했다. | Windows와 WSL에서 LayerNorm 테스트를 실행했고, WSL에서 FeedForward와 TransformerBlock 단위 테스트를 직접 실행했다. |
| ChatGPT · Day 7 | logits 축, 위치 번호의 장치, 생성에서 마지막 위치를 고르는 이유, cross entropy와 tiny-batch 결과를 문답으로 학습했다. 실행 로그 해석과 주석 정리를 도움받았다. | 세 함수를 작성했고 `F` 오류를 직접 수정했다. | WSL에서 Day 7 selfcheck를 실행하고 VS Code에서 tiny-batch, CUDA Smoke 학습과 greedy 생성을 실행했다. |
| ChatGPT · Day 8 | 개념 문답 후 사용자 요청에 따라 분류 TODO 두 개와 한국어 주석을 작성했다. 길이 상한 수정, 회귀 테스트, 실습 실행 및 보고서를 맡았다. | 사용자는 분류 출력 크기와 파라미터 동결을 문답으로 확인했다. | AI가 전체 테스트와 실제 학습 결과를 확인했다. 검증 손실·정확도, 패딩 불변성, 생성 길이를 기록했다. |

---

## 7. 회고

- 사전 학습과 감성 분류는 GPT 백본을 재사용하며, 각 작업에 필요한 위치와 정답을 골라 손실을 계산한다.
- 작은 배치 반복은 학습 경로를 확인하고, 분류 성능은 따로 둔 검증 리뷰에서 측정했다.
- 재구현할 때 어휘 크기, 위치 인덱스 장치, 유효 입력 길이, 점수와 라벨의 축을 먼저 점검한다.
