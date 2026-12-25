"""Hypothesis properties for the AI-native subsystems."""

from __future__ import annotations

import itertools

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from cascade.budget.tokens import estimate_prompt_tokens
from cascade.cache.semantic import LocalNgramEncoder, cosine_similarity
from cascade.guardrails.vault import PiiVault
from cascade.routing.context import compact_messages
from cascade.streaming.rehydrate import StreamRehydrator

settings.register_profile("cascade-ai", max_examples=60, deadline=None)
settings.load_profile("cascade-ai")


@given(text=st.text(min_size=0, max_size=80))
def test_encoder_self_similarity(text: str) -> None:
    encoder = LocalNgramEncoder()
    vector = encoder.encode(text)
    assert cosine_similarity(vector, vector) == pytest.approx(1.0)


@given(
    prefix=st.text(alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="<>"), max_size=24),
    suffix=st.text(alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="<>"), max_size=24),
    cuts=st.lists(st.integers(min_value=0, max_value=40), min_size=1, max_size=6),
)
def test_rehydration_survives_random_chunk_splits(prefix: str, suffix: str, cuts: list[int]) -> None:
    vault = PiiVault()
    vault.tokenize_text("contact prop@example.com")
    source = f"{prefix}<EMAIL_1>{suffix}"
    expected = f"{prefix}prop@example.com{suffix}"
    points = sorted({0, len(source), *[min(len(source), cut) for cut in cuts]})
    rehydrator = StreamRehydrator(vault)
    pieces: list[str] = []
    for start, end in itertools.pairwise(points):
        pieces.append(rehydrator.feed(source[start:end]))
    pieces.append(rehydrator.flush())
    assert "".join(pieces) == expected


@given(
    turns=st.integers(min_value=3, max_value=8),
    width=st.integers(min_value=20, max_value=60),
    budget=st.integers(min_value=40, max_value=120),
)
def test_compaction_respects_token_budget(turns: int, width: int, budget: int) -> None:
    messages = [{"role": "system", "content": "sys"}]
    for index in range(turns):
        messages.append({"role": "user", "content": f"u{index}-" + ("x" * width)})
        messages.append({"role": "assistant", "content": f"a{index}-" + ("y" * width)})
    compacted, changed = compact_messages(messages, max_tokens=budget)
    if estimate_prompt_tokens(messages) <= budget:
        assert not changed
    else:
        assert changed
        assert estimate_prompt_tokens(compacted) <= budget
        assert compacted[0]["role"] == "system"
    assert compacted[-1]["role"] in {"user", "assistant"}


@given(email_local=st.from_regex(r"[a-z]{3,8}", fullmatch=True))
def test_vault_roundtrip_property(email_local: str) -> None:
    vault = PiiVault()
    original = f"write {email_local}@example.com please"
    tokenized, findings = vault.tokenize_text(original)
    assert findings
    assert email_local not in tokenized
    assert vault.rehydrate_text(tokenized) == original
