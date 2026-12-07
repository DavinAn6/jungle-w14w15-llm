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

---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)
### 2.2 Dataset (`GPTDatasetV1`)·Embedding
### 2.3 Attention (single-head, causal multi-head)

- Day 5에서 토큰별 Q·K·V의 성분을 헤드로 나눈 뒤, 축을 바꿔 같은 헤드에 모든 토큰을 모았다. Day 4 함수에 한 번에 넘겨 헤드별 문맥 벡터를 얻고, 같은 토큰의 결과를 이어 붙인 뒤 출력 투영을 적용했다.

### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)
- Day 6에서 마지막 성분 축을 정규화하는 LayerNorm과 토큰별 FeedForward를 구현했다. Attention과 FeedForward 경로마다 입력을 보관하고 변환 결과에 더했다.

### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`):
- 초기 loss와 `ln(vocab_size)` 비교: ____ vs ____
- Day 4 단위 테스트 10개 통과. `python tools/selfcheck.py --day 4` 결과는 `10 passed in 1.16s`.
- causal mask를 켜자 둘째 위치가 셋째 위치에 주는 가중치가 약 0.401에서 0으로 바뀌었다. 마스크를 유지하고 셋째 입력을 `[1, 1]`에서 `[9, -5]`로 바꿨다. 앞 두 문맥 벡터는 변경 전후 모두 `[1, 0]`, `[0.3302, 0.6698]`였고, `torch.allclose` 결과는 `True`였다.
- 스케일링 실험에서 같은 점수 행을 `√64 = 8`로 나눈 뒤 softmax를 적용하자 최대 가중치가 0.873에서 0.365로 줄었다.
- Day 5 Unit 테스트 12개 통과. `python tools/selfcheck.py --day 5` 결과는 `12 passed in 1.32s`. 출력 모양, 헤드 분리, 미래 입력의 영향 차단, 드롭아웃 전달, 투영층의 기울기를 확인했다.
- Day 6 단위 테스트 13개 통과. WSL에서 python tools/selfcheck.py --day 6 결과는 13 passed in 1.50s. LayerNorm 4개, FeedForward 4개, TransformerBlock 5개를 확인했다.
- tiny-batch overfit: 초기 loss ____ -> 최종 loss ____ (____ step)

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | | | | | |
| Light | 1000 | 64 | | | | | |
| Basic | 3000 | 128 | | | | | |

- 실행 환경 (로컬 CPU / Colab GPU 등):
- loss curve: (이미지 첨부)
- 완료한 가장 큰 규모의 생성 예시 (prompt, 생성 방식, 결과):
- 감성 분류 실행 조건 (backbone, 데이터 수, max_length, epoch):
- 감성 분류 loss, 관찰 정확도, 예측 예시:

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| Day 4 전치 연산에서 `AttributeError` | 작은 Q·K 텐서로 점수 계산 | 점수 행렬을 만들기 전에 실패 | 메서드 이름을 `transport`로 잘못 입력 | `transpose`로 고친 뒤 어텐션 테스트 10개 통과 |
| Day 6 FFN에 정규화 전 입력 전달 | 배치 1개, 토큰 2개, 토큰당 성분 4개 | FFN 입력은 norm2 출력이어야 함 | self.ff(shortcut)으로 보관한 잔차를 넘김 | self.ff(x)로 수정. AI가 작은 입력에서 norm2 출력과 실제 FFN 입력이 같은지 비교했고, selfcheck 13개가 통과했다. |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| ChatGPT · Day 4 | Q·K의 행과 열, 마스크와 스케일링의 역할을 문답으로 학습하고 실험 코드와 보고서 정리를 도움받았다. | 단일 헤드 어텐션 함수를 작성하고 단위 테스트를 실행했다. | WSL에서 마스크 전후 가중치, 미래 입력 변경 전후 출력, 스케일링 전후 가중치를 직접 비교했다. |
| ChatGPT · Day 5 | 축의 의미와 순서, Day 4 함수 호출, 출력 투영층, `reshape`와 `view`의 차이를 그림과 문답으로 확인하고 코드 주석 정리를 도움받았다. | 객관식 힌트를 바탕으로 `forward`를 직접 작성했다. 반환값에 밑줄이 표시된 뒤 빠진 Day 4 함수 호출을 추가했다. | WSL의 `mini-gpt` 환경에서 Day 5 Unit 테스트와 selfcheck를 직접 실행했다. |
| ChatGPT · Day 6 | shape와 keepdim, 두 잔차 경로, 변수 x의 갱신을 문답으로 확인하고 주석과 기록 정리를 도움받았다. | LayerNorm, FeedForward, TransformerBlock을 직접 작성했다. 코드 검토 후 FFN에 넘길 값을 직접 수정했다. | Windows와 WSL에서 LayerNorm 테스트를 실행했고, WSL에서 FeedForward와 TransformerBlock 단위 테스트를 직접 실행했다. |

---

## 7. 회고

- 이해한 개념:
- 남은 질문:
- 다시 구현할 때 확인할 것:
