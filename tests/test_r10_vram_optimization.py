"""Targeted tests for R10 VRAM optimizations: PagedAdamW8bit trainable-only params and non-truncating 1024 budget."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest
bnb = pytest.importorskip("bitsandbytes")
torch = pytest.importorskip("torch")
nn = torch.nn

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = str(ROOT / "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

import train_v4_2_qlora as r8


class _FrozenPlusAdapter(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.frozen = nn.Linear(16, 16)
        self.frozen.weight.requires_grad_(False)
        self.frozen.bias.requires_grad_(False)
        self.adapter = nn.Linear(16, 4)


def test_paged_adamw_8bit_optimizes_only_trainable_adapter_params():
    m = _FrozenPlusAdapter()
    opt, trainable_n, total_n = r8.build_trainable_optimizer(m, lr=4e-5)
    assert isinstance(opt, bnb.optim.PagedAdamW8bit)
    assert trainable_n < total_n
    assert trainable_n == sum(p.numel() for p in m.adapter.parameters())
    opt_params = {id(p) for g in opt.param_groups for p in g["params"]}
    assert id(m.frozen.weight) not in opt_params
    assert id(m.adapter.weight) in opt_params


@pytest.mark.skipif(not (ROOT / "data" / "training_v4" / "v4_4" / "manifest.json").is_file(), reason="local git-ignored data/training_v4/v4_4 not present in CI")
def test_new_canary_proposal_uses_768_masked_ce_and_paged_adamw_and_invalidates_old_approval():
    prop = r8.build_immutable_canary_proposal()
    assert prop["hyperparameters"]["max_length"] == 768
    assert prop["hyperparameters"]["skip_over_length_without_truncation"] is True
    assert prop["hyperparameters"]["include_longest_sequences_in_canary"] is True
    assert prop["hyperparameters"]["use_cache"] is False
    assert prop["hyperparameters"]["gradient_checkpointing"] is True
    assert prop["resource_budget"]["min_free_vram_mb"] == 6800
    assert prop["expandable_segments_windows"] is False
    assert "PagedAdamW8bit" in prop["optimizer"]
    assert "masked_supervised_tokens_only" in prop["loss_precision"]
    assert prop["proposal_digest"] != "6bb5b01873c85ae211b679f182e68487a5b55f67a24e9bf2d65c63741bb10ff7"
