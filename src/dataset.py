"""
GPT 사전 학습용 Dataset / DataLoader.  (교재 2.6)

[학생 구현] GPTDatasetV1.__init__의 슬라이딩 윈도 루프   (약 4줄)
[제공]     __len__, __getitem__, create_dataloader_v1
"""
import torch
from torch.utils.data import DataLoader, Dataset


class GPTDatasetV1(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride): 
        self.input_ids = []
        self.target_ids = []

        token_ids = tokenizer.encode(txt)

        # TODO (약 4줄): 슬라이딩 윈도로 (input, target) 쌍을 만들어 두 리스트에 추가합니다.
        #
        # GPT는 "현재까지의 token으로 다음 token을 맞히는" 모델이므로
        # target은 input을 한 칸 뒤로 민 것입니다.
        #
        #     token_ids = [10, 11, 12, 13, 14],  max_length = 3,  stride = 1
        #     시작 0: input [10, 11, 12]  target [11, 12, 13]
        #     시작 1: input [11, 12, 13]  target [12, 13, 14]
        #
        # - 시작 위치는 0부터 stride 간격입니다.
        # - target에 한 칸이 더 필요하므로, 마지막 시작 위치에서도
        #   시작 + max_length 위치의 token이 존재해야 합니다.
        # - 각 조각은 torch.tensor로 바꿔 self.input_ids, self.target_ids에 추가합니다.
        ## 책 37, 38페이지에 나온 코드 그대로 쓰임
        for i in range (0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i:i + max_length]
            target_chunk = token_ids[i + 1: i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    ## sample 갯수 반환
    def __len__(self):
        return len(self.input_ids)

    ## 특정 index의 input/target 쌍 반환
    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx] 

""" 
원본 텍스트를 학습용 Dataset으로 변환하고, 학습 데이터를 batch 단위로 Dataloader가 제공
"""
def create_dataloader_v1(
    txt,                ## 원본 텍스트
    tokenizer,          ## 텍스트를 tokenID로 변환하는 tokenizer (BPE)
    batch_size=4,       ## 한 batch에 포함할 샘플 개수
    max_length=256,     ## 각 샘플의 token 개수
    stride=128,         ## 다음 sliding window까지 이동할 token 개수
    shuffle=True,       ## 매 epoch마다 샘플 순서를 무작위로 섞을지 여부
    drop_last=True,     ## batch_size를 채우지 못한 마지막 batch를 버릴지 여부
    num_workers=0       ## 데이터 로딩에 사용할 별도 worker 프로세스 개수 (0이면 메인 프로세스만 사용)
    ):
    
    ## Dataset 생성
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)
    
    ## Dataloaoder 생성 및 반환
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last, num_workers=num_workers)
