"""
Head를 하나씩 호출하는 학습용 Multi-Head Attention wrapper.

[학생 구현] CausalAttention.forward, MultiHeadAttentionWrapper.forward
[제공] 두 클래스의 __init__

Day 4의 scaled_dot_product_attention을 재사용합니다.
src/attention.py와 비교하기 위해 wrapper의 d_out은 전체 출력 차원으로 정의하고
out_proj도 유지합니다. 교재의 단순 wrapper에서 d_out이 head 하나의 출력 차원인
것과 구별하세요. 기존 모델에서 사용하는 MultiHeadAttention은 변경하지 않습니다.

실행: pytest tests/test_attention_wrapper.py -v
forward를 직접 구현하기 전에는 해당 동작 테스트가 NotImplementedError로 실패합니다.
"""
import torch
import torch.nn as nn

try:
    from .attention_practice import scaled_dot_product_attention
except ImportError:
    from attention_practice import scaled_dot_product_attention


class CausalAttention(nn.Module):
    """Head 하나. 여기서 d_out은 이 head 하나의 출력 차원입니다."""

    def __init__(self, d_in, d_out, context_length, dropout, qkv_bias=False):
        super().__init__()
        # ---------------- 아래는 전부 제공됩니다 ----------------
        self.d_out = d_out
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask", torch.triu(torch.ones(context_length, context_length), diagonal=1))

    def forward(self, x, causal_mask=True, return_attention_weights=False):
        """
        TODO: head 하나의 Q/K/V를 만들고 Day 4 함수로 attention을 계산합니다.

            입력 x: (B, T, d_in), 이 head의 출력 차원 D = self.d_out

            단계                                           기대 shape
            1) W_query, W_key, W_value를 전체 x에 각각 적용   각각 (B, T, D)
            2) causal_mask=True이면 mask를 bool로 바꾸고
               현재 길이 [:T, :T]로 자르기                  (T, T)
               False이면 사용할 mask는 None
            3) scaled_dot_product_attention 호출            context_vec (B, T, D)
               Q/K/V, mask, self.dropout을 전달             attn_weights (B, T, T)
            4) return_attention_weights에 따라 반환

        반환:
            False -> context_vec
            True  -> (context_vec, attn_weights)
            attn_weights는 dropout 이전 값입니다. Day 4 함수가 이미 보장합니다.

        자주 하는 실수:
        - 입력 feature를 미리 자름: 각 head는 전체 x를 받아 독립적인 투영을 학습합니다.
        - mask를 현재 T에 맞게 자르지 않음: context_length보다 짧은 입력에서 실패합니다.
        - score/softmax를 여기서 다시 구현: 기존 Day 4 함수를 재사용하세요.
        - dropout을 반환 weight에 적용: dropout은 context 계산에만 사용합니다.
        """
        # 0. 각 층마다 자기만의 W^(Q,K,V) 만들기 
        Q = self.W_query(x)
        K = self.W_key(x)
        V = self.W_value(x)
        mask = None
        if (causal_mask) :
            # t = self.W_query.shape[-2] ## nn.Linear 모듈에는 shape가 없다? 
            t = x.shape[1]
            # 마스킹 범위 지정 
            mask = self.mask[:t, :t].bool()
        reslt = scaled_dot_product_attention(Q, K, V, mask, self.dropout)
        if (return_attention_weights):
            return reslt 
        else :
            return reslt[0] 

    
        


class MultiHeadAttentionWrapper(nn.Module):
    """독립 head들을 Python 반복문으로 호출하고 context를 결합합니다."""

    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert num_heads > 0, "num_heads는 양수여야 합니다"
        assert d_out % num_heads == 0, "d_out은 num_heads로 나누어떨어져야 합니다"
        # ---------------- 아래는 전부 제공됩니다 ----------------
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.heads = nn.ModuleList([
            CausalAttention(d_in, self.head_dim, context_length, dropout, qkv_bias)
            for _ in range(num_heads)
        ])
        self.out_proj = nn.Linear(d_out, d_out)

    def forward(self, x, causal_mask=True, return_attention_weights=False):
        """
        TODO: head별 결과를 모아서 결합하고 출력 투영을 적용합니다.

            입력 x: (B, T, d_in)
            H = self.num_heads, D = self.head_dim, d_out = H * D

            단계                                           기대 shape
            1) self.heads를 순회하며 각 head에 전체 x 전달    head별 context (B, T, D)
               causal_mask 옵션도 전달
               weight가 필요하면 head에도 반환을 요청       head별 weight (B, T, T)
            2) context들을 feature 축(dim=-1)으로 cat        (B, T, H * D)
            3) self.out_proj 적용                           (B, T, d_out)
            4) weight 반환 요청 시 head 축(dim=1)으로 stack  (B, H, T, T)

        반환 (src/attention.py와 같은 규약):
            return_attention_weights=False -> context_vec
            return_attention_weights=True  -> (context_vec, attn_weights)

        자주 하는 실수:
        - 이전 head의 출력을 다음 head에 전달: 모든 head는 동일한 원본 x를 받습니다.
        - context에 stack 사용: 새 축을 만들지 말고 feature 축으로 cat하세요.
        - weight에 cat 사용: head 축을 새로 만드는 stack이 필요합니다.
        - out_proj 생략: 배치 처리 버전과 동일한 계산을 비교하기 위해 유지합니다.
        - head 결과를 detach하거나 torch.tensor로 복사: gradient 연결이 끊어집니다.

        이 방식은 독립 head를 반복 호출합니다. 별도의 병렬 실행을 하는 코드는 아닙니다.
        """
        # attn weight 별도로 가 필요한경우 각 헤드에서 분리시켜줘야함.
        if (return_attention_weights): 
            ctx_vec= []
            wgt_vec = []
            # 1. self.heads 순회 
            for head in self.heads : 
                context, weight = head(x, causal_mask, return_attention_weights)
                ctx_vec.append(context)
                wgt_vec.append(weight)

            ctxt = torch.cat(ctx_vec, dim=-1)
            context_vec = self.out_proj(ctxt)
            attn_weight = torch.stack(wgt_vec, dim=1)
            return context_vec, attn_weight
            
        ## -1 방향으로 하는 이유는?
        context = torch.cat([head(x, causal_mask) for head in self.heads], dim=-1)
        context_vec = self.out_proj(context)
        return context_vec


         
