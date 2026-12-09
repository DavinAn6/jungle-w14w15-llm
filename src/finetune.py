"""
NSMC 감성 분류 미세 튜닝.  (교재 6장)

[학생 구현] prepare_for_classification, last_token_logits   (TODO 2개)
[제공]     데이터 준비, NSMCDataset, calc_accuracy_loader, calc_loss_batch, calc_loss_loader,
           evaluate_model, train_classifier_simple, classify_review

교재와 같은 흐름입니다. 사전 학습한 GPTModel의 out_head를 2개 class용 Linear로 바꾸고,
마지막 token 위치의 출력으로 리뷰의 감성을 분류합니다.
교재는 마지막 위치 [:, -1, :]를 쓰지만, 이 과제는 padding을 건너뛴 마지막 유효 token을 사용합니다.

NSMCDataset의 max_length는 backbone의 context_length 이하로 두세요.
position embedding은 context_length개 위치만 가지고 있습니다.
"""
import json
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset


def make_sentiment_dataset(train_tsv_path, test_tsv_path=None, val_ratio=0.08,
                           seed=42, output_dir=None):
    def read(p):
        rows = []
        for line in Path(p).read_text(encoding="utf-8").splitlines()[1:]:
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            text, label = parts[1].strip(), parts[2].strip()
            if not text or label not in ("0", "1"):
                continue
            rows.append({"text": text, "label": int(label)})
        return rows
    data = read(train_tsv_path)
    random.Random(seed).shuffle(data)
    n_val = int(len(data) * val_ratio)
    val, train = data[:n_val], data[n_val:]
    test = read(test_tsv_path) if test_tsv_path else []
    if output_dir:
        d = Path(output_dir); d.mkdir(parents=True, exist_ok=True)
        for name, rows in [("train", train), ("val", val), ("test", test)]:
            (d / f"nsmc_sentiment_{name}.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    return train, val, test


def load_sentiment_jsonl(path, limit=None):
    """download_data.py가 만든 data/nsmc_sentiment_*.jsonl을 읽습니다."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


class NSMCDataset(Dataset):
    """교재 6.3의 SpamDataset과 같은 구조. rows는 {"text", "label"} dict의 리스트입니다."""

    def __init__(self, rows, tokenizer, max_length=None, pad_token_id=0):
        self.rows = rows
        self.encoded_texts = [tokenizer.encode(r["text"]) for r in rows]
        if max_length is None:
            self.max_length = self._longest_encoded_length()
        else:
            self.max_length = max_length
            self.encoded_texts = [t[:self.max_length] for t in self.encoded_texts]
        self.encoded_texts = [t + [pad_token_id] * (self.max_length - len(t))
                              for t in self.encoded_texts]

    def __getitem__(self, index):
        return (torch.tensor(self.encoded_texts[index], dtype=torch.long),
                torch.tensor(self.rows[index]["label"], dtype=torch.long))

    def __len__(self):
        return len(self.rows)

    def _longest_encoded_length(self):
        return max((len(t) for t in self.encoded_texts), default=1)




def prepare_for_classification(model, num_classes=2):
    """
    TODO 1 : 사전 학습한 GPTModel을 분류 모델로 바꿉니다. (교재 6.5)

    1) 모든 parameter를 동결합니다 (requires_grad=False).
    2) out_head를 (emb_dim -> num_classes) Linear로 교체합니다.
       emb_dim은 기존 out_head의 입력 크기에서 얻을 수 있습니다.
       새로 만든 Linear는 기본적으로 학습 가능합니다.
    3) 마지막 TransformerBlock과 final_norm은 다시 학습 가능하게 합니다.
    4) 바뀐 model을 반환합니다.

    out_head를 교체하면 이 model로는 더 이상 다음 token을 생성할 수 없습니다.
    ————————————————————————————————————————————————————————————
    기존 GPTModel의 backbone을 재사용하고 Classification에 필요한 일부 parameter만 학습하도록 설정

    Args
        model       : 사전 학습한 GPTModel 객체
        num_classes : 분류할 class의 개수 (부정 0, 긍정 1)

    Returns
        Classification용으로 변경된 GPTModel 객체

    B : Batch size
    T : Sequence length
    C : Embedding dimension
    V : Vocabulary size

    기존 out_head : (B, T, C) → (B, T, V)
    변경 out_head : (B, T, C) → (B, T, num_classes)
    """

    #! [1] Parameter Freezing

    ## 기존 GPTModel의 모든 parameter를 동결
    ## requires_grad=False : 해당 parameter의 gradient를 계산하지 않음
    ## NOTE : 동결된 parameter도 forward 계산에는 그대로 사용됨
    for param in model.parameters():
        param.requires_grad = False

    #! [2] Classification Head 교체

    ## 기존 out_head의 입력 feature 개수(embedding dimension)를 가져옴
    ## nn.Linear의 in_features 속성에는 입력 차원의 크기가 저장되어 있음
    emb_dim = model.out_head.in_features

    ## 기존 out_head가 위치한 device와 자료형을 확인
    device = model.out_head.weight.device
    dtype = model.out_head.weight.dtype

    ## 기존 Language Model Head를 새로운 Classification Head로 교체
    ## Linear(C, V) → Linear(C, num_classes)
    ## 새로 생성한 Linear의 parameter는 기본적으로 requires_grad=True
    ## device와 dtype을 기존 모델에 맞춰 CPU/GPU 및 자료형 불일치 방지
    model.out_head = nn.Linear(
        emb_dim, num_classes, device=device, dtype=dtype
    )

    #! [3] 일부 Layer 동결 해제

    ## 마지막 TransformerBlock을 다시 학습 가능하도록 설정
    ## trf_blocks[-1] : 전체 TransformerBlock 중 마지막 Block에 접근
    ## 기존 token representation을 감성 분류에 적합하도록 조정
    for param in model.trf_blocks[-1].parameters():
        param.requires_grad = True

    ## Classification Head 직전의 Final LayerNorm도 학습 가능하도록 설정
    ## LayerNorm의 scale과 shift를 감성 분류에 맞게 조정
    for param in model.final_norm.parameters():
        param.requires_grad = True

    #! [4] 변경된 Classification Model 반환

    ## 새로운 model 객체를 만드는 것이 아니라 기존 model 자체를 변경
    return model



def last_token_logits(model, input_batch, pad_token_id=0):
    """
    TODO 2 : 각 샘플의 마지막 유효(non-pad) 위치의 logits를 반환합니다.

            단계                                          기대 shape
        1) model 출력                                    logits  (B, T, num_classes)
        2) 샘플마다 padding이 아닌 마지막 유효 위치        last    (B,)
           padding은 문장 오른쪽에 붙어 있습니다.
           모든 token이 pad인 샘플은 위치 0을 사용합니다.
        3) 샘플마다 last 위치의 logits만 선택             (B, num_classes)

    왜 "마지막" 위치인가:
        GPT는 causal이라 위치 i는 0..i만 봅니다.
        따라서 문장 전체를 본 유일한 위치가 마지막 유효 token입니다.

    왜 교재의 [:, -1, :]를 쓰지 않는가:
        뒤쪽이 <pad>로 채워져 있으면 padding 자리를 읽게 됩니다.
        같은 문장인데 padding 길이만 달라도 결과가 바뀝니다. 테스트가 이걸 잡습니다.
    ————————————————————————————————————————————————————————————
    Args
        model        : Classification용으로 변경된 GPTModel
        input_batch  : 리뷰별 tokenID들을 담은 Tensor (B, T)
        pad_token_id : Padding에 사용하는 특수 token의 ID (기본값 0)

    Returns
        각 리뷰의 마지막 유효 token 위치에서 계산한 Classification Logits
        (B, num_classes)

    [1] GPTModel forward
        |
    [2] Non-pad mask 생성 및 유효 token 개수 계산
        |
    [3] 마지막 유효 token의 position index 계산
        |
    [4] Batch별 마지막 유효 위치의 logits 추출
        |
    [5] Classification Logits 반환
    """

    #! [1] GPTModel forward

    ## 모든 Batch의 모든 token 위치에 대한 Classification Logits 계산
    ## (B, T) → (B, T, num_classes)
    ## 감성 분류에서는 num_classes=2 (부정, 긍정)
    logits = model(input_batch)

    #! [2] Non-pad mask 생성 및 유효 token 개수 계산

    ## 각 tokenID가 pad_token_id와 다른지 비교하여 Boolean Tensor 생성
    ## 실제 token 위치는 True, padding 위치는 False (B, T)
    ## 예시 : [42, 65, 91, 0, 0] → [True, True, True, False, False]
    non_pad_mask = input_batch != pad_token_id

    ## Sequence dimension(dim=1)을 기준으로 True의 개수를 합산
    ## Boolean Tensor를 sum하면 True는 1, False는 0으로 계산됨
    ## 각 리뷰의 유효 token 개수를 구함 (B, T) → (B,)
    valid_lengths = non_pad_mask.sum(dim=1)

    #! [3] 마지막 유효 token의 position index 계산

    ## position index는 0부터 시작하므로 유효 token 개수에서 1을 뺌
    ## Right Padding이므로 유효 token 개수 - 1 = 마지막 유효 token 위치
    ## 예시 : 유효 token 3개 → 마지막 유효 token의 index는 2
    last_token_indices = valid_lengths - 1

    ## 모든 token이 padding이면 valid_lengths=0이므로 index가 -1이 됨
    ## torch.clamp(min=0) : 0보다 작은 값을 0으로 보정
    ## 과제 요구사항에 따라 모든 token이 pad인 샘플은 위치 0을 사용
    last_token_indices = last_token_indices.clamp(min=0)

    #! [4] Batch별 마지막 유효 위치의 logits 추출

    ## input_batch.shape[0] : Batch size
    batch_size = input_batch.shape[0]

    ## 각 리뷰의 Batch index를 0부터 B-1까지 생성 (B,)
    ## GPU에서도 indexing할 수 있도록 logits와 같은 device에 생성
    batch_indices = torch.arange(batch_size, device=logits.device)

    ## Advanced Indexing을 이용하여 각 Batch의 마지막 유효 위치 선택
    ## batch_indices와 last_token_indices의 원소를 순서대로 짝지어 접근
    ## 마지막 차원(:)은 해당 위치의 모든 Class Logits를 가져옴
    ## (B, T, num_classes) → (B, num_classes)
    classification_logits = logits[batch_indices, last_token_indices, :]

    #! [5] Classification Logits 반환

    ## Softmax나 Argmax를 적용하지 않은 Raw Logits 반환
    ## 이후 calc_loss_batch에서는 Cross Entropy Loss 계산에 사용하고
    ## calc_accuracy_loader, classify_review에서는 Class 예측에 사용
    return classification_logits





def calc_accuracy_loader(data_loader, model, device, num_batches=None, pad_token_id=0):
    model.eval()
    correct_predictions, num_examples = 0, 0
    if num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            input_batch, target_batch = input_batch.to(device), target_batch.to(device)
            with torch.no_grad():
                logits = last_token_logits(model, input_batch, pad_token_id)
            predicted_labels = torch.argmax(logits, dim=-1)
            num_examples += predicted_labels.shape[0]
            correct_predictions += (predicted_labels == target_batch).sum().item()
        else:
            break
    return correct_predictions / max(num_examples, 1)


def calc_loss_batch(input_batch, target_batch, model, device, pad_token_id=0):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = last_token_logits(model, input_batch, pad_token_id)
    return torch.nn.functional.cross_entropy(logits, target_batch)


def calc_loss_loader(data_loader, model, device, num_batches=None, pad_token_id=0):
    total_loss = 0.0
    if len(data_loader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(input_batch, target_batch, model, device, pad_token_id)
            total_loss += loss.item()
        else:
            break
    return total_loss / num_batches


def evaluate_model(model, train_loader, val_loader, device, eval_iter, pad_token_id=0):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, eval_iter, pad_token_id)
        val_loss = calc_loss_loader(val_loader, model, device, eval_iter, pad_token_id)
    model.train()
    return train_loss, val_loss


def train_classifier_simple(model, train_loader, val_loader, optimizer, device, num_epochs,
                            eval_freq, eval_iter, pad_token_id=0):
    """교재 6.7의 분류 미세 튜닝 루프.
    반환: (train_losses, val_losses, train_accs, val_accs, examples_seen)"""
    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    examples_seen, global_step = 0, -1

    for epoch in range(num_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model, device, pad_token_id)
            loss.backward()
            optimizer.step()
            examples_seen += input_batch.shape[0]
            global_step += 1

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter, pad_token_id)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                print(f"Ep {epoch+1} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")

        train_accuracy = calc_accuracy_loader(train_loader, model, device, eval_iter, pad_token_id)
        val_accuracy = calc_accuracy_loader(val_loader, model, device, eval_iter, pad_token_id)
        print(f"Training accuracy: {train_accuracy*100:.2f}% | "
              f"Validation accuracy: {val_accuracy*100:.2f}%")
        train_accs.append(train_accuracy)
        val_accs.append(val_accuracy)

    return train_losses, val_losses, train_accs, val_accs, examples_seen


def classify_review(text, model, tokenizer, device, max_length=None, pad_token_id=0):
    """교재 6.8. 리뷰 하나를 "긍정" 또는 "부정"으로 분류합니다."""
    model.eval()
    input_ids = tokenizer.encode(text)
    supported_context_length = model.pos_emb.weight.shape[0]
    if max_length is None:
        max_length = supported_context_length
    input_ids = input_ids[:min(max_length, supported_context_length)]
    input_ids += [pad_token_id] * (max_length - len(input_ids))
    input_tensor = torch.tensor(input_ids, device=device).unsqueeze(0)
    with torch.no_grad():
        logits = last_token_logits(model, input_tensor, pad_token_id)
    predicted_label = torch.argmax(logits, dim=-1).item()
    return "긍정" if predicted_label == 1 else "부정"
