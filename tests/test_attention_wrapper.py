# -*- coding: utf-8 -*-
"""
Wrapper 학습용 테스트. 실행: pytest tests/test_attention_wrapper.py -v

기존 test_attention.py의 모든 검증 항목을 wrapper 구조에 맞춰 반영합니다.
추가 검증: 단일 head, 파라미터 비공유, concat 순서, bias, buffer 이동.
두 forward가 TODO인 동안 동작 테스트는 실패하는 것이 정상입니다.
초기 스모크 테스트: pytest tests/test_attention_wrapper.py -k TestConstruction -v
기존 배치 처리 구현이나 테스트를 import하지 않으므로 독립 실행할 수 있습니다.
"""
import math

import pytest
import torch
from conftest import *  # noqa

from attention_wrapper import CausalAttention, MultiHeadAttentionWrapper


def _wrapper(d=8, num_heads=2, dropout=0.0, d_in=None, qkv_bias=False):
    m = MultiHeadAttentionWrapper(
        d_in=d if d_in is None else d_in, d_out=d, context_length=16,
        dropout=dropout, num_heads=num_heads, qkv_bias=qkv_bias)
    m.eval()
    return m


@pytest.fixture(params=["single", "wrapper"])
def attention(request):
    """공통 attention 성질을 단일 head와 wrapper 양쪽에서 검사합니다."""
    torch.manual_seed(42)
    if request.param == "single":
        return CausalAttention(8, 4, 16, 0.0).eval()
    return _wrapper()


class TestConstruction:
    def test_independent_registered_heads(self):
        m = _wrapper()
        assert isinstance(m.heads, torch.nn.ModuleList)
        assert len(m.heads) == 2
        for name in ("W_query", "W_key", "W_value"):
            first = getattr(m.heads[0], name).weight
            second = getattr(m.heads[1], name).weight
            assert first.shape == second.shape == (4, 8)
            assert first.data_ptr() != second.data_ptr(), "head 간 weight를 공유하면 안 됩니다."
        registered = dict(m.named_parameters())
        assert "heads.0.W_query.weight" in registered
        assert "heads.1.W_query.weight" in registered
        assert m.out_proj.weight.shape == (8, 8)

    @pytest.mark.parametrize("qkv_bias", [False, True])
    def test_qkv_bias_option(self, qkv_bias):
        for head in _wrapper(qkv_bias=qkv_bias).heads:
            for name in ("W_query", "W_key", "W_value"):
                assert (getattr(head, name).bias is not None) == qkv_bias

    def test_invalid_dimensions(self):
        with pytest.raises(AssertionError):
            _wrapper(d=7, num_heads=2)
        with pytest.raises(AssertionError):
            _wrapper(num_heads=0)

    def test_mask_buffer_and_dtype_move(self):
        m = _wrapper().to(dtype=torch.float64)
        for head in m.heads:
            assert "mask" in dict(head.named_buffers())
            assert "mask" not in dict(head.named_parameters())
            assert head.mask.dtype == torch.float64
            expected = torch.triu(torch.ones(16, 16, dtype=torch.float64), diagonal=1)
            torch.testing.assert_close(head.mask, expected)


class TestShape:
    @pytest.mark.parametrize("d_in,d_out,num_heads", [(8, 8, 2), (6, 8, 2), (8, 8, 1)])
    def test_output_and_weight_shapes(self, d_in, d_out, num_heads):
        m = _wrapper(d_out, num_heads, d_in=d_in)
        x = torch.randn(2, 6, d_in)
        out = m(x)
        assert isinstance(out, torch.Tensor)
        assert out.shape == (2, 6, d_out)
        out_with_weights, w = m(x, return_attention_weights=True)
        torch.testing.assert_close(out, out_with_weights)
        assert w.shape == (2, num_heads, 6, 6)

    def test_single_head_shape(self):
        m = CausalAttention(6, 4, 16, 0.0).eval()
        x = torch.randn(2, 5, 6)
        out = m(x)
        assert isinstance(out, torch.Tensor)
        assert out.shape == (2, 5, 4)
        out_with_weights, w = m(x, return_attention_weights=True)
        torch.testing.assert_close(out, out_with_weights)
        assert w.shape == (2, 5, 5)

    @pytest.mark.parametrize("length", [1, 4, 16])
    def test_variable_sequence_length(self, attention, length):
        out, w = attention(torch.randn(2, length, 8), return_attention_weights=True)
        assert out.shape[:2] == (2, length)
        assert w.shape[-2:] == (length, length)


class TestSoftmaxAndCausality:
    def test_rows_sum_to_one(self, attention):
        _, w = attention(torch.randn(2, 6, 8), return_attention_weights=True)
        torch.testing.assert_close(w.sum(-1), torch.ones_like(w.sum(-1)))

    def test_future_weights_are_zero(self, attention):
        _, w = attention(torch.randn(2, 6, 8), return_attention_weights=True)
        assert torch.count_nonzero(w.triu(diagonal=1)) == 0

    def test_diagonal_is_not_masked(self, attention):
        _, w = attention(torch.randn(2, 6, 8), return_attention_weights=True)
        assert not torch.isnan(w).any()
        torch.testing.assert_close(w[..., 0, 0], torch.ones_like(w[..., 0, 0]))
        assert (w.diagonal(dim1=-2, dim2=-1) > 0).all()

    def test_changing_future_does_not_change_past(self, attention):
        x = torch.randn(2, 8, 8)
        changed = x.clone()
        changed[:, 5:] = torch.randn_like(changed[:, 5:])
        torch.testing.assert_close(attention(x)[:, :5], attention(changed)[:, :5])

    def test_mask_off_sees_future(self, attention):
        _, w = attention(
            torch.randn(1, 4, 8), causal_mask=False, return_attention_weights=True)
        assert (w[..., 0, 3] > 0).all()

    def test_batch_independence(self, attention):
        x = torch.randn(2, 6, 8)
        changed = x.clone()
        changed[0] = torch.randn_like(changed[0])
        torch.testing.assert_close(attention(x)[1], attention(changed)[1])


class TestHeads:
    def test_head_projection_scaling_and_concat_order(self):
        """각 head에 feature 선택 행렬을 설정해 weight와 context를 모두 검증합니다."""
        torch.manual_seed(7)
        d, h = 8, 2
        hd = d // h
        m = _wrapper(d, h)
        with torch.no_grad():
            for index, head in enumerate(m.heads):
                selector = torch.eye(d)[index * hd:(index + 1) * hd]
                for lin in (head.W_query, head.W_key, head.W_value):
                    lin.weight.copy_(selector)
            m.out_proj.weight.copy_(torch.eye(d))
            m.out_proj.bias.zero_()
        x = torch.randn(2, 3, d)
        out, w = m(x, causal_mask=False, return_attention_weights=True)
        expected_contexts = []
        for index in range(h):
            xs = x[..., index * hd:(index + 1) * hd]
            expected_w = torch.softmax(xs @ xs.transpose(-2, -1) / math.sqrt(hd), dim=-1)
            torch.testing.assert_close(w[:, index], expected_w)
            expected_contexts.append(expected_w @ xs)
        torch.testing.assert_close(out, torch.cat(expected_contexts, dim=-1))

    def test_each_head_receives_full_input(self):
        """각 head가 입력 feature 전체에 의존하도록 설정합니다."""
        m = _wrapper(d_in=6)
        with torch.no_grad():
            for head in m.heads:
                head.W_value.weight.fill_(1.0)
        x = torch.ones(1, 1, 6)
        for head in m.heads:
            torch.testing.assert_close(head(x), torch.full((1, 1, 4), 6.0))


class TestAttentionDropout:
    @pytest.mark.parametrize("kind", ["single", "wrapper"])
    def test_dropout_applies_only_to_context(self, kind):
        if kind == "single":
            m = CausalAttention(8, 4, 16, 1.0)
        else:
            m = _wrapper(dropout=1.0)
        m.train()
        x = torch.randn(2, 4, 8)
        out, w = m(x, return_attention_weights=True)
        expected = (torch.zeros_like(out) if kind == "single"
                    else m.out_proj.bias.detach().expand_as(out))
        torch.testing.assert_close(out, expected)
        torch.testing.assert_close(w.sum(-1), torch.ones_like(w.sum(-1)))
        m.eval()
        eval_out, eval_w = m(x, return_attention_weights=True)
        torch.testing.assert_close(w, eval_w)
        assert not torch.allclose(out, eval_out), "eval에서는 dropout을 끄세요."
        torch.testing.assert_close(eval_out, m(x))


class TestGradientAndDevice:
    def test_gradients_reach_all_projections(self):
        torch.manual_seed(42)
        m = _wrapper(qkv_bias=True).train()
        x = torch.randn(2, 6, 8, requires_grad=True)
        m(x).square().sum().backward()
        for name, param in m.named_parameters():
            assert param.grad is not None, f"{name}: gradient 연결이 끊겼습니다."
            assert torch.isfinite(param.grad).all(), f"{name}: 유한하지 않은 gradient"
            # K bias는 softmax의 행별 상수 이동으로 상쇄되므로 nonzero를 요구하지 않습니다.
            if not name.endswith("W_key.bias"):
                assert param.grad.abs().sum() > 0, f"{name}: gradient가 모두 0입니다."
        assert x.grad is not None and x.grad.abs().sum() > 0

    def test_float64_forward_moves_mask_with_module(self):
        m = _wrapper().double()
        out = m(torch.randn(2, 4, 8, dtype=torch.float64))
        assert out.dtype == torch.float64

    @pytest.mark.parametrize("device", ["cuda", "mps"])
    def test_accelerator_device_move(self, device):
        available = (torch.cuda.is_available() if device == "cuda"
                     else torch.backends.mps.is_available())
        if not available:
            pytest.skip(f"{device} 사용 불가")
        m = _wrapper().to(device)
        out, w = m(torch.randn(2, 4, 8, device=device), return_attention_weights=True)
        assert out.device.type == w.device.type == device
        assert all(head.mask.device.type == device for head in m.heads)
