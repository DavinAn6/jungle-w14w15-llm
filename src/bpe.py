# -*- coding: utf-8 -*-
"""
UTF-8 byte-level BPE 토크나이저.

[학생 구현] get_pair_counts, merge_pair, BPETokenizer.train의 병합 루프  (합쳐서 약 17줄)
[제공]     그 외 전부 (특수 토큰, encode, decode, save, load)

get_pair_counts와 merge_pair는 torch도 UTF-8도 클래스 상태도 다루지 않는 순수 함수입니다.
train은 이 두 함수로 "가장 자주 붙어 나오는 pair를 새 token으로 등록"하는 과정을 반복합니다.
손으로 검산할 수 있으니, 막히면 tests/test_bpe.py의 예시를 종이에 써 보세요.
"""
import json
from pathlib import Path

PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN = "<pad>", "<unk>", "<bos>", "<eos>"
SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN]
SPECIAL_IDS = {t: i for i, t in enumerate(SPECIAL_TOKENS)}
BYTE_OFFSET = len(SPECIAL_TOKENS)
NUM_BYTES = 256

## ==============================================================================================================================

def get_pair_counts(ids: list[int]) -> dict[tuple[int, int], int]:
    """
    TODO 1 (약 3줄): 인접한 token pair가 몇 번 나오는지 셉니다.

    예시:
        get_pair_counts([1, 2, 1, 2, 3]) -> {(1, 2): 2, (2, 1): 1, (2, 3): 1}
        get_pair_counts([])              -> {}

    힌트: zip(ids, ids[1:])를 쓰면 인접 쌍을 순회할 수 있습니다.
    """

    ## counts 딕셔너리 : 각 pair의 횟수 저장 
    ## key : 인접한 두 tokenID의 튜플
    ## value : 해당 pair의 등장 횟수
    counts = {}
    
    ## ids와 한칸 뒤로 밀린 ids[1:]를 zip으로 묶어서 현재 token과 다음 token을 가져옴
    for first, second in zip(ids, ids[1:]):
        ## 인접한 token을 튜플로 묶음
        pair = (first, second)
        
        ## 기존 등장 횟수를 가져와 1 증가. 처음 등장이면 0에서 시작
        counts[pair] = counts.get(pair, 0) + 1
            
    return counts


def merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """
    TODO 2 (약 7줄): ids에서 pair가 나타나는 모든 자리를 new_id 하나로 바꿉니다.

    예시:
        merge_pair([1, 2, 1, 2, 3], (1, 2), 99) -> [99, 99, 3]
        merge_pair([5, 5, 5],       (5, 5), 99) -> [99, 5]   # 겹쳐서 쓰지 않음
        merge_pair([1, 2, 3],       (7, 8), 99) -> [1, 2, 3]

    주의:
    - 왼쪽부터 훑으면서 매칭되면 두 칸을 건너뜁니다. 겹쳐서 치환하면 안 됩니다.
    - 입력 리스트를 제자리에서 수정하지 말고 새 리스트를 반환하세요.

    """
    ## 병합 결과를 저장할 새 리스트 merged
    ## : list[int]는 타입 힌트. 여기에 정수 저장할꺼다
    merged: list[int] = []
    
    ## 현재 확인하고 있는 token의 index
    i = 0
    
    ## 리스트의 모든 token을 순회
    while i < len(ids):
        
        ## 조건1 : 현재 token의 다음 token이 존재하는가
        ## 조건2 : 현재 token과 다음 token이 병합할 pair와 일치하는가
        if i+1 < len(ids) and (ids[i], ids[i+1]) == pair:
                ## 두 조건을 만족할 경우 새로운 tokenID 추가
                merged.append(new_id)
                ## token 두개를 처리했으니까 index 두칸 이동
                i = i+2
        else: 
            ## 병합 대상이 아니거나 다음 token이 없을 경우 현재 token 그대로 리스트 추가
            merged.append(ids[i])
            i = i+1

    return merged

## ==============================================================================================================================

class BPETokenizer:
    """ 
    Tokenizer 객체 생성
        목표 vocabulary 크기는 3000으로 설정
        id_to_token : tokenID를 통해 해당 token의 bytes를 찾는 딕셔너리.
        token_to_id : token의 bytes를 통해 해당 tokenID를 찾는 딕셔너리.
        merges : 학습한 pair를 병합 순서대로 저장
        init_special_tokens : 특수 token과 기본 byte token 초기화
    """
    def __init__(self, vocab_size: int = 3000):
        self.vocab_size = vocab_size
        self.id_to_token: dict[int, bytes] = {}
        self.token_to_id: dict[bytes, int] = {}
        self.merges: list[tuple[int, int]] = []
        self._init_special_tokens()

    """ 
    1. 기존 vocabulary와 병합 기록 초기화
    
    2. 특수 token 4개 등록 (SPECIAL_IDS)
        1) 문자열 형태의 특수 token을 UTF8 bytes로 변환
        2) tokenID -> bytes 저장
        3) bytes -> tokenID 저장
        
    3. 기본 byte token 256개 등록
        1) byte값 0~255 반복 (NUM_BYTES)
        2) byte값에 4를 더해 tokenID 생성 (4~259)
        3) 0~255 숫자를 실제 byte로 변환
        4) tokenID -> bytes 저장
        5) bytes -> tokenID 저장
    """
    def _init_special_tokens(self):
        self.id_to_token, self.token_to_id, self.merges = {}, {}, []
        
        for tok, idx in SPECIAL_IDS.items():
            b = tok.encode("utf-8")
            self.id_to_token[idx] = b
            self.token_to_id[b] = idx
            
        for v in range(NUM_BYTES):
            idx = BYTE_OFFSET + v
            b = bytes([v])
            self.id_to_token[idx] = b
            self.token_to_id[b] = idx

    def get_pad_id(self): return SPECIAL_IDS[PAD_TOKEN]
    def get_unk_id(self): return SPECIAL_IDS[UNK_TOKEN]
    def get_bos_id(self): return SPECIAL_IDS[BOS_TOKEN]
    def get_eos_id(self): return SPECIAL_IDS[EOS_TOKEN]
    def __len__(self): return len(self.id_to_token)     ## 현재 등록되어 있는 전체 token 갯수 반환

    def train(self, corpus: str):
        """
        TODO 3 (약 7줄): while 본문에서 merge 하나를 학습합니다.

        반복할 때마다:
          1) ids의 인접 pair 빈도를 셉니다. pair가 없으면 중단합니다.
          2) 가장 자주 나온 pair를 고릅니다. 빈도가 같으면 ID가 작은 pair를 고릅니다.
                 key=lambda p: (counts[p], -p[0], -p[1])
             이 규칙을 지켜야 제공된 data/*.json vocabulary와 같은 결과가 나옵니다.
          3) 가장 높은 빈도가 2 미만이면 중단합니다.
          4) 새 token을 등록합니다.
             - 새 ID는 현재 vocabulary 크기입니다. 260, 261, ... 순서로 늘어납니다.
             - 새 token의 bytes는 두 token의 bytes를 이어 붙인 값입니다.
             - id_to_token, token_to_id, merges 세 곳을 모두 갱신합니다.
          5) ids에서 그 pair를 새 ID로 병합합니다.

        encode는 merges를 학습 순서대로 다시 적용하며, k번째 merge의 ID를 260 + k로 계산합니다.
        따라서 merges의 순서와 새 ID 규칙이 어긋나면 encode 결과가 달라집니다.
        """
        
        ## 특수 token과 기본 byte token 초기화
        self._init_special_tokens()
        
        ## 학습할 문자열(corpus)을 UTF8 bytes로 변환
        ## 각 byte 값에 4를 더해 tokenID 리스트 생성
        ids = [b + BYTE_OFFSET for b in corpus.encode("utf-8")]
        
        ## 현재 vocabulary 크기가 목표 크기(3000)보다 작으면 계속 학습
        while len(self.id_to_token) < self.vocab_size:
            #! [1] 인접 pair의 등장 횟수 계산
            ## 현재 ids에 등장하는 모든 인접 pair의 빈도를 계산
            counts = get_pair_counts(ids)
            
            ## count가 비어있으면 병합할 pair가 없으니 종료
            if not counts:
                break
            
            #! [2] 가장 자주 등장한 pair 선택
            ## 우선순위
            ## 1. 등장 횟수가 가장 많은 pair
            ## 2. 등장 횟수가 같으면 첫번째 tokenID가 작은 pair 우선
            ## 3. 첫번째 tokenID도 같으면 두번째 tokenID가 작은 pair 우선
            best_pair = max(counts, key=lambda p: (counts[p], -p[0], -p[1]))
            
            #! [3] 최소 병합 빈도 확인
            ## 가장 자주 등장한 pair가 2번 미만 등장했으면 더 이상 반복하는 pair가 없으니 종료
            if counts[best_pair] < 2:
                break
            
            #! [4] 새로운 token 생성 및 등록
            ## 현재 vocabulary 크기를 새 token의 ID로 사용 (초기 260부터 순서대로 증가)
            new_id = len(self.id_to_token)
            
            ## 선택된 pair의 각 ID에 해당하는 bytes 조회 후 이어붙여서 새로운 token 생성
            new_token = self.id_to_token[best_pair[0]] + self.id_to_token[best_pair[1]]
            
            ## tokenID -> bytes 저장
            self.id_to_token[new_id] = new_token
            
            ## bytes -> tokenID 저장
            self.token_to_id[new_token] = new_id
            
            ## 어떤 pair를 병합했는지 학습 순서 기록. 나중에 encode에서 동일한 순서로 병합하기 위해 필요
            self.merges.append(best_pair)
            
            #! [5] 실제 token 병합
            ## 현재 ids에서 선택된 pair가 등장하는 위치를 새로운 tokenID 하나로 변경
            ## 반환된 새로운 리스트를 다시 ids에 저장
            ids = merge_pair(ids, best_pair, new_id)
            
            ## 다음 while loop에서는 방금 병합한 ids를 대상으로 pair 등장 횟수를 다시 계산
        
        ## 학습이 완료된 tokenizer를 바로 사용할 수 있게 반환
        return self 
## ==============================================================================================================================


    def save(self, path):
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"vocab_size": self.vocab_size,
                   "id_to_token": {str(k): list(v) for k, v in self.id_to_token.items()},
                   "merges": [list(p) for p in self.merges]}
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def load(self, path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        self.vocab_size = payload["vocab_size"]
        self.id_to_token = {int(k): bytes(v) for k, v in payload["id_to_token"].items()}
        self.token_to_id = {v: k for k, v in self.id_to_token.items()}
        self.merges = [tuple(p) for p in payload["merges"]]
        return self

    def encode(self, text: str, add_bos_eos: bool = False) -> list[int]:
        ids = [b + BYTE_OFFSET for b in text.encode("utf-8")]
        for rank, pair in enumerate(self.merges):
            ids = merge_pair(ids, pair, BYTE_OFFSET + NUM_BYTES + rank)
        if add_bos_eos:
            ids = [self.get_bos_id()] + ids + [self.get_eos_id()]
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        out = bytearray()
        for i in ids:
            if skip_special and i in (0, 1, 2, 3):
                continue
            out += self.id_to_token.get(i, b"")
        return out.decode("utf-8", errors="replace")
