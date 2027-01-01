"""Mathematical equivalence test proving `compute_masked_lm_loss` equals full-vocab CrossEntropyLoss(ignore_index=-100)."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
torch = pytest.importorskip("torch")
nn = torch.nn
F = torch.nn.functional

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = str(ROOT / "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

import train_v4_2_qlora as r8


class _MiniBackbone(nn.Module):
    def __init__(self, vocab: int, hidden: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, hidden)
        self.proj = nn.Linear(hidden, hidden)

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        h = torch.tanh(self.proj(self.emb(input_ids)))
        return SimpleNamespace(last_hidden_state=h)


class _MiniCausalLM(nn.Module):
    def __init__(self, vocab: int = 64, hidden: int = 16) -> None:
        super().__init__()
        self.model = _MiniBackbone(vocab, hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids, attention_mask=None, labels=None):
        h = self.model(input_ids, attention_mask=attention_mask).last_hidden_state
        logits = self.lm_head(h)
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        return F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)


def test_masked_only_ce_loss_and_gradients_match_full_vocab_exactly():
    torch.manual_seed(42)
    m1 = _MiniCausalLM()
    m2 = _MiniCausalLM()
    m2.load_state_dict(m1.state_dict())

    ids = torch.randint(0, 64, (1, 20))
    mask = torch.ones_like(ids)
    labels = torch.full_like(ids, -100)
    labels[0, 12:18] = ids[0, 12:18]  # only 6 of 20 tokens supervised (like system/user/tool masked!)

    loss_full = m1(ids, attention_mask=mask, labels=labels)
    loss_full.backward()

    loss_masked, n_sup = r8.compute_masked_lm_loss(m2, ids, mask, labels, use_bf16_autocast=False)
    loss_masked.backward()

    assert n_sup == 6
    assert torch.allclose(loss_full, loss_masked, atol=1e-6)
    for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        assert n1 == n2
        assert torch.allclose(p1.grad, p2.grad, atol=1e-6), f"Grad mismatch on {n1}"
