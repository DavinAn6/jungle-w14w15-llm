"""
GPT 모델 구성 요소.  (교재 4장)

[학생 구현] LayerNorm.forward, FeedForward.__init__, TransformerBlock.forward,
           GPTModel.forward, generate_text_simple
[제공]     GELU, LayerNorm·TransformerBlock·GPTModel의 __init__

속성 이름은 교재와 같습니다. finetune.py와 테스트가 이 이름으로 접근하니 바꾸지 마세요.

 * LayerNorm
        eps           : epsilon. 모든 Feature의 값이 동일하면 Variance(분산)가 0이 되는데 이때 0으로 나누는 문제를 방지하고 수치적 안정성을 확보하기 위해 필요
        scale         : 학습 가능한 확대·축소 parameter
        shift         : 학습 가능한 이동 parameter

 * TransformerBlock
        att           : MultiHeadAttention (token 간 문맥 정보 반영)
        ff            : FeedForward (token별 비선형 변환)
        norm1         : Attention 입력 정규화
        norm2         : FeedForward 입력 정규화
        drop_shortcut : Attention·FeedForward 출력에 Dropout 적용

 * GPTModel
        tok_emb       : Token Embedding (token ID를 벡터로 변환)
        pos_emb       : Position Embedding (위치 정보를 벡터로 변환)
        drop_emb      : Embedding 결과에 Dropout 적용
        trf_blocks    : 여러 TransformerBlock을 순차적으로 연결
        final_norm    : TransformerBlock 통과 후 최종 정규화
        out_head      : Token Vector를 vocabulary logits로 변환

"""
import torch
import torch.nn as nn

try:
    from .attention import MultiHeadAttention
except ImportError:
    from attention import MultiHeadAttention


class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()  ## 부모 클래스인 nn.Module의 생성자 호출. PyTorch 신경망 모듈로 동작하기 위한 기본 초기화 필요
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        """
        TODO (3줄): 마지막 차원(feature)의 평균과 분산으로 정규화한 뒤 scale/shift를 적용합니다.

            out = scale * (x - mean) / sqrt(var + eps) + shift

        주의:
            - batch 차원이 아니라 **마지막 차원**을 정규화합니다. dim=-1, keepdim=True
            - 분산은 unbiased=False (편향 분산)를 씁니다. nn.LayerNorm과 수치를 맞추기 위함입니다.
            - `return x`로 두면 shape 테스트는 통과하지만 평균/표준편차 테스트에서 잡힙니다.
        """
        #! [1] 각 token 벡터의 feature 평균 계산
        ## (B, T, C) —> (B, T, 1)
        mean = x.mean(dim=-1, keepdim=True)
        
        #! [2] 각 token 벡터의 feature variance 계산
        """ 
        (B, T, C) —> (B, T, 1)
        dim=-1	        마지막 Dimension(Feature)을 기준으로 variance 계산
        keepdim=True	계산 후에도 해당 Dimension을 크기 1로 유지
        unbiased=False	variance 계산 시 C-1이 아닌 C로 나눔
        """
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        
        #! [3] 평균을 빼고 표준편차에 해당하는 값으로 나누어 정규화
        ## eps는 분산이 0일 때 0으로 나누는 문제를 방지
        ## (B, T, C)
        normalized_x = (x - mean) / torch.sqrt(var + self.eps)
        
        #! [4] 학습 가능한 scale과 shift를 적용하여 반환
        ## (B, T, C)
        return self.scale * normalized_x + self.shift

class GELU(nn.Module):
    """[제공] 교재 4.3의 tanh 근사 GELU. ReLU와 달리 음수 입력에도 작은 기울기가 남습니다."""

    """
    GELU(x) = x * Φ(x)  (Φ: 표준정규분포의 누적분포함수)
    직접 계산하는 대신 교재 4.3의 tanh 근사식을 사용.
    입력값에 0~1 사이의 통과 비율을 곱해 비선형 변환.
    """
    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) * (x + 0.044715 * torch.pow(x, 3))))


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        # TODO (약 5줄): self.layers를 nn.Sequential로 정의합니다.
        #
        #     (..., emb_dim) -> Linear -> (..., 4 * emb_dim) -> GELU -> Linear -> (..., emb_dim)
        #
        # 각 token 벡터를 독립적으로 4배 크기로 확장하고, 비선형 변환한 뒤, 원래 크기로 줄입니다.
        # 활성화 함수를 빼면 두 Linear가 하나의 선형 변환이 되어 비선형성 테스트에서 잡힙니다.
        
        ## emb_dim        : 입력 및 최종 출력의 feature 크기
        ## cfg["emb_dim"] : config dict에서 "emb_dim" 키의 값을 꺼내씀
        emb_dim = cfg["emb_dim"]
        
        ## FFN 내부에서 사용할 중간 feature 크기
        hidden_dim = 4 * emb_dim
        
        self.layers = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim), ## 1) feature 차원을 4배 확장 (B, T, C) —> (B, T, 4C)
            GELU(),                         ## 2) 각 feature에 GELU로 nonlinearity 적용 (B, T, 4C) —> (B, T, 4C)
            nn.Linear(hidden_dim, emb_dim)  ## 3) 4배 확장한걸 원래 feature 차원으로 축소 (B, T, 4C) —> (B, T, C)
        )

    def forward(self, x):
        return self.layers(x)


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"], d_out=cfg["emb_dim"],
            context_length=cfg["context_length"], num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"], qkv_bias=cfg["qkv_bias"])
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        """
        TODO (약 8줄): pre-LN + shortcut(residual) 구조입니다.
        
         * TransformerBlock 실행 흐름 (Pre-LN 구조)
            1. Attention : norm1(정규화) → att(문맥 반영) → drop_shortcut → shortcut 덧셈
            2. FFN       : norm2(정규화) → ff(비선형 변환) → drop_shortcut → shortcut 덧셈

        각 경로에 들어가기 직전의 x를 shortcut으로 보관했다가 마지막에 더합니다.    
        shortcut을 빼도 shape 테스트는 통과하지만 residual 테스트에서 잡힙니다.
        
        shortcut : 각 Sublayer의 LayerNorm 전 입력을 보관했다가 변환 결과에 더함. 
                   첫 번째는 최초 입력, 두 번째는 Attention Sublayer의 최종 결과
        Shape    : (B, T, C) → (B, T, C)
        """
        #! [1] Attention Sublayer
        ## LayerNorm 적용 전의 원래 입력을 shortcut으로 보관
        shortcut = x
        
        ## Pre-LayerNorm: Attention에 전달할 입력 정규화
        ## (B, T, C)
        normalized_x = self.norm1(x)
        
        ## Causal MultiHeadAttention으로 token 사이의 문백 정보 반영
        ## (B, T, C)
        atten_output = self.att(normalized_x)
        
        ## Attention의 계산 결과에만 Dropout 적용
        ## shortcut 경로에는 Dropout을 적용하지 않음
        atten_output = self.drop_shortcut(atten_output)
        
        ## 첫번째 Shortcut connection
        ## 기존 입력에 Attention의 변환 결과를 더함
        x = shortcut + atten_output
        
        #! [2] Feedforward Sublayer
        ## Attention sublayer의 최종 결과를 새로운 shortcut으로 보관
        shortcut = x
        
        ## Pre LayerNorm : FeedForward에 전달할 입력 정규화
        ## (B, T, C)
        normalized_x = self.norm2(x)
        
        ## 각 token 벡터를 독립적으로 비선형 변환
        ## 내부적으로 C —> 4C —> GELU —> C
        ## 최종 출력: (B, T, C)
        ff_output = self.ff(normalized_x)
        
        ## FeedForward의 계산 결과에만 Dropout 적용
        ff_output = self.drop_shortcut(ff_output)
        
        ## 두번째 Shortcut connection
        ## Attention sublayer의 결과에 FFN의 변환 결과를 더함
        x = shortcut + ff_output
        
        ## 다음 TransformerBlock으로 전달할 최종 결과
        return x 

class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        self.trf_blocks = nn.Sequential(*[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)
        """ 
        * nn.Embedding : 입력된 ID에 해당하는 Embedding Vector를 가져오는 Layer. 내부 벡터는 학습을 통해 갱신됨
        * tok_emb : Token Embedding Layer / tok_emb.weight : Token Embedding Matrix)
        * pos_emb : Position Embedding Layer / pos_emb.weight : Position Embedding Matrix)
        * drop_emb : (Token Embedding + Position Embedding) 결과에 Dropout을 적용하는 Layer
        * trf_blocks : 여러 TransformerBlock을 순차적으로 연결
            nn.Sequential : 등록된 모듈을 순서대로 실행하는 컨테이너
            안에 내용은 TransformerBlock을 n_layer개 생성하고 순차적으로 연결
        * final_norm : TransformerBlock을 모두 통과한 token 벡터를 최종 정규화
        * out_head : 각 token 벡터를 vocabulary logits로 변환
        """

    def forward(self, in_idx):
        """
        TODO : token ID에서 logits까지 계산합니다.

            in_idx (B, T)
            -> token embedding (B, T, C) + position embedding (T, C)   브로드캐스팅으로 더함
            -> drop_emb -> trf_blocks -> final_norm
            -> out_head -> logits (B, T, vocab_size)

        - 위치 인덱스는 0..T-1입니다. 입력과 같은 device에 만들어야 GPU에서 오류가 나지 않습니다.
        - logits는 softmax 전 점수입니다. loss는 train.py의 calc_loss_batch에서 계산합니다.
        ———————————————————————————————————————————————————————————————————————————————————————————
        in_idx : input indices, GPTModel에 입력되는 tokenID들을 담은 tensor (B, T)
        B : Batch size
        T : Sequence length
        C : embedding dimension
        V : vocabulary size

        [1] Input tokenIDs
            |
        [2] Input embedding (token embedding + position embedding)
            |
        [3] Embedding dropout
            |
        [4] TransformerBlock(12개)
            |
        [5] Final LayerNorm
            |
        [6] Output Head
            |
        [7] Vocabulary Logits (B, T, V)
        """
        ## 각 tokenID에 대응하는 token embedding vector 가져옴 (B, T) → (B, T, C)
        token_embed = self.tok_emb(in_idx)
        
        ## Sequence length. shape[1]가 (B, T)에서 T 차원 크기를 가져옴
        sequence_len = in_idx.shape[1]
        
        ## 각 token의 position index 생성
        ## torch.arange(sequence_len, ...) : 0부터 (sequence_len - 1)까지의 정수를 담은 Tensor를 생성
        ## device=in_idx.device : 입력 Tensor와 동일한 장치(CPU 또는 GPU)에 생성
        positions = torch.arange(sequence_len, device=in_idx.device)
        
        ## 각 position index에 대응하는 position embedding vector 가져옴 (T, ) → (T, C)
        position_embed = self.pos_emb(positions)
        
        ## token embedding vector와 position embedding vector 를 더함
        x = token_embed + position_embed
        
        ## Eval mode에서는 dropout이 적용되지 않음
        x = self.drop_emb(x) 
        
        ## Transformer block들을 순차적으로 통과
        x = self.trf_blocks(x)
        
        ## 모든 Transformer block을 통과한 token 벡터에 LayerNorm 한번 더 적용
        x = self.final_norm(x)
        
        ## 각 token 벡터를 vocabulary 전체에 대한 예측 점수로 변환 (B, T, C) → (B, T, V)
        logits = self.out_head(x)
        
        return logits
        

def generate_text_simple(model, idx, max_new_tokens, context_size):
    """
    TODO : greedy 방식으로 max_new_tokens개를 이어 붙입니다.  (교재 4.7)

    max_new_tokens번 반복하면서:
      1) idx의 뒤쪽 context_size개만 잘라 model에 넣는다   (context window 초과 방지)
      2) 마지막 위치의 logits만 꺼낸다
      3) 가장 점수가 높은 token 하나를 고른다              (B, 1) 모양 유지
      4) idx 뒤에 이어 붙인다'
    
    생성 중에는 gradient가 필요 없으므로 torch.no_grad()로 감쌉니다.
    temperature/top-k를 붙인 확장판은 train.py의 generate()로 제공됩니다.
        => generate_text_simple()보다 다양한 방식으로 token을 선택할 수 있는 generate() 함수가 train.py에 이미 구현되어 있다는 뜻
    
    ———————————————————————————————————————————————————————————————————————————————————————————
    Greedy Autoregressive Generation 방식으로 다음 token을 하나씩 예측해서 기존 입력에 추가
    
    Args
        model           : GPTModel 객체
        idx             : 최초 입력 tokenIDs (B, T)
        max_new_tokens  : 추가로 생성할 token 개수
        context_size    : 모델에 전달할 최대 token 개수
    
    Returns
        최초 입력 + 새로 생성된 tokenIDs (B, T + max_new_tokens)
    """
     
    ## with : 특정 설정을 들여쓰기된 코드 블록 안에서만 적용하는 Python 문법
    with torch.no_grad():
        
        ## max_new_tokens 개수만큼 다음 token 예측 반복
        for i in range(max_new_tokens):
            
            #! [1] Context window 적용
            ## 모든 batch(:)에서 뒤쪽 context_size개의 token(-context_size:)만 추출
            ## NOTE : Python의 Slicing은 범위를 초과하면 존재하는 원소까지만 가져옴 (B, T) → (B, min(T, context_size))
            context_window_tokens = idx[:, -context_size:]
            
            #! [2] GPTModel forward
            ## 현재 입력의 모든 token위치에 대한 logits 계산 
            ## (B, T_context) → (B, T_context, V)
            ## T_context : context window에 맞게 잘라낸 sequence length
            ## model(context_window_tokens) ⟶ pytorch.nn.Module.__call__() ⟶ GPTModel.forward() 실행 ⟶ logits 반환
            logits = model(context_window_tokens)
            
            #! [3] 다음 token 예측에 필요한 Logits 추출
            ## 현재 Sequence 뒤에 이어질 token을 생성하려면 마지막 위치의 Logits만 필요함
            ## [:, -1, :] : 모든 Batch에서 마지막 token 위치의 Vocabulary 전체 예측 점수 추출
            ## (B, T_context, V) → (B, V)
            next_token_logits = logits[:, -1, :]
            
            #! [4] Greedy Decoding
            ## torch.argmax : 가장 큰 logits 값을 가진 원소의 index 반환
            ## Vocabulary에서 가장 높은 logits의 index  선택 (B, V) → (B, 1)
            idx_next = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            
            #! [5] 기존 Token sequence에 새 token 추가
            ## torch.cat : 여러 tensor를 기존 dimension 기준으로 concatenate
            ## Sequence dimension(dim=1)을 기준으로 연결 (B, T) + (B, 1) → (B, T+1)
            idx = torch.cat((idx, idx_next), dim=1)
            
        return idx
            
            