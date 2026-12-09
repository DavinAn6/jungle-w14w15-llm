"""
Causal Multi-Head Self-Attention.  (교재 3.6.2)  ★ 이 과정의 핵심입니다.

[학생 구현] forward  (약 8줄)
[제공]     __init__ (W_query, W_key, W_value, out_proj, dropout, causal mask buffer)

score, mask, softmax 계산은 Day 4에 만든 scaled_dot_product_attention을 그대로 사용합니다.
여기서 새로 익힐 개념은 "d_out개의 feature를 num_heads개 head로 나누어 동시에 계산하고 다시 합치는 것"입니다.
"""
import torch
import torch.nn as nn

try:
    from .attention_practice import scaled_dot_product_attention
except ImportError:
    from attention_practice import scaled_dot_product_attention


class MultiHeadAttention(nn.Module):
    mask: torch.Tensor                                          ## Type annotation 추가
    
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0, "d_out은 num_heads로 나누어떨어져야 합니다"
        # ---------------- 아래는 전부 제공됩니다 ----------------
        self.d_out = d_out                                      ## Output dimension
        self.num_heads = num_heads                              ## Attention head 개수 (H)
        self.head_dim = d_out // num_heads                      ## Head 하나의 output dimension (D = d_out / H)
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)    ## Query weight matrix (W_q)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)      ## Key weight matrix (W_k)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)    ## Value weight matrix (W_v)
        self.out_proj = nn.Linear(d_out, d_out)                 ## Output projection weight matrix (W_o)
        self.dropout = nn.Dropout(dropout)
        # 미래 위치(대각선 위쪽)가 1인 상삼각 행렬. 대각선(자기 자신)은 가리지 않습니다.
        self.register_buffer(
            "mask", torch.triu(torch.ones(context_length, context_length), diagonal=1))

    """ NOTE
    torch.ones(*size) : 모든 원소가 1인 Tensor를 생성함.
        size: 생성할 Tensor의 각 축의 크기

    torch.triu(input, diagonal=n)
        행렬의 upper triangular part를 반환
        input: 대상 Tensor
        diagonal: 기준으로 삼을 대각선의 위치 (1이면 대각선 위쪽)
        지정한 대각선과 그 위쪽만 남기고 나머지는 0으로 만듦

    self.register_buffer(name, tensor, persistent=True)
        name: 등록할 속성의 이름
        tensor: 등록할 Tensor
        persistent: 모델의 state_dict(저장할 모델 상태)에 포함할지 여부
        학습 대상은 아니지만 모델 내부에서 유지해야 하는 Tensor를 등록하는 함수
    
    self.register_buffer("mask", ...)
        이렇게 등록하면 이후 self.mask로 접근할 수 있음
    """



    def forward(self, x, causal_mask=True, return_attention_weights=False):
        """
        TODO (약 8줄): head를 나누고, Day 4 함수로 attention을 계산한 뒤, head를 다시 합칩니다.

            B, T, d_in = x.shape
            H, D = self.num_heads, self.head_dim          # self.d_out == H * D

            단계                                            기대 shape
            1) W_query, W_key, W_value                     queries, keys, values 각각 (B, T, d_out)
            2) head 분리: 각 token의 d_out개 feature를        (B, H, T, D)
               H개 구간(각 D개)으로 나누고 head 축을 앞으로
            3) causal_mask가 True이면 self.mask를 bool로 바꿔 [:T, :T]만 사용
            4) scaled_dot_product_attention 호출            context_vec (B, H, T, D), attn_weights (B, H, T, T)
               self.dropout을 함께 넘깁니다
            5) head 결합: 2)의 역순                          (B, T, d_out)
            6) out_proj                                     (B, T, d_out)

        반환:
            return_attention_weights=False -> context_vec
            return_attention_weights=True  -> (context_vec, attn_weights)

        막히면 각 단계 뒤에서 print(t.shape)로 위 표와 대조하세요.

        자주 하는 실수:
        - (B, T, d_out)을 곧바로 (B, H, T, D)로 view    -> shape는 맞지만 token과 head가 섞임 (head 분리 테스트 실패)
        - mask를 [:T, :T]로 자르지 않음                  -> shape 불일치
        - 결합할 때 축을 바꾼 뒤 바로 view                -> RuntimeError (memory layout 문제)
        - self.dropout을 넘기지 않음                    -> attention dropout 테스트 실패
        """
        
        B, T, d_in = x.shape
        H, D = self.num_heads, self.head_dim
        
        #! [1] QKV Projection : 각 token의 input embedding을 Query, Key, Value 벡터로 변환
        ## (B, T, d_in) —> (B, T, d_out)
        ## self.W_query가 nn.Linear 객체이기 때문에 내부적으로 알아서 x @ self.W_query.weight.T 진행 (책 예제 참고)
        ## nn.Linear : PyTorch의 torch.nn 모듈에서 제공하는 Linear Layer (가중합+편향) class
        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)
        
        #! [2] Head 분리 : D = d_out/H
        ## (B, T, d_out) —> (B, T, D)
        ## view : PyTorch에서 tensor의 데이터는 그대로 유지하면서 shape만 변경하는 함수 (책 예제 참고)
        ##        각 token의 feature를 D개씩 묶어서 H개의 head로 나눠줌 (나누어 떨어지는지 여부는 이미 앞에서 Assert)
        queries = queries.view(B, T, H, D)
        keys = keys.view(B, T, H, D)
        values = values.view(B, T, H, D)
        
        ## Head 축과 token 축의 위치를 바꾸기
        ## 왜? 마지막 두 축을 기준으로 head별 attention을 계산해야함
        ## (B, T, H, D) —> (B, H, T, D)
        queries = queries.transpose(1, 2)
        keys = keys.transpose(1, 2)
        values = values.transpose(1, 2)
        
        #! [3] Causal Mask 준비
        ## 미리 생성한 mask에서 token 개수(T)만큼 사용
        ## True면 가리고, False면 그대로 둠
        mask = None
        
        ## 1) self.mask로 호출
        ## 2) tensor.bool() : tensor 자료형을 boolean으로 변환. 0은 False, 1은 True
        ## 3) [:T, :T] : Tensor slicing —> tensor[row_start:row_end, col_start:col_end]
        ## self.mask는 모델이 처리할 수 있는 최대 token 길이 (context_length)를 기준으로 생성했으나,
        ## 실제 입력 token 개수는 그보다 적을 수 있어서 잘라서 사용해야함
        if causal_mask:
            mask = self.mask.bool()[:T, :T]
        
        #! [4] Scaled Dot Product Attention
        ## 각 head에 대해 독립적으로 Causal Attention 계산
        ## context_vector   (B, H, T, D)
        ## atten_weights    (B, H, T, T)
        context_vector, atten_weights = scaled_dot_product_attention(queries, keys, values, mask=mask, dropout=self.dropout)
        
        #! [5] Head 결합
        ## Head 축과 token 축을 원래 순서로 되돌림
        ## (B, H, T, D) —> (B, T, H, D)
        context_vector = context_vector.transpose(1, 2)
        
        ## Memory layout 정리 (transpose 이후 view를 사용하기 위함)
        context_vector = context_vector.contiguous()
        
        ## 각 Attention head 결과를 concatenate
        ## (B, T, H, D) —> (B, T, d_out)
        context_vector = context_vector.view(B, T, self.d_out)
        
        #! [6] Output Projection
        ## 합쳐진 내용을 학습 가능한 Linear layer로 변환
        ## 서로 다른 Attention head에서 얻은 정보를 섞어 최종 context vector 생성
        ## 내부 연산 : context_vector @ self.out_proj.weight.T + self.out_proj.bias
        ## (B, T, d_out) —> (B, T, d_out)
        context_vector = self.out_proj(context_vector)
        
        if return_attention_weights: return context_vector, atten_weights
        return context_vector
