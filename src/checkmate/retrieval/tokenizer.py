"""Korean legal tokenizers for BM25 retrieval (Whitespace baseline vs Kiwi morpheme)."""

from __future__ import annotations

import re
from typing import Protocol

from kiwipiepy import Kiwi

_WS_TOKEN_RE = re.compile(r"[가-힣A-Za-z0-9]+")
_LEGAL_REF_RE = re.compile(r"제\d+조(?:의\d+)?")
_NUMERIC_UNIT_RE = re.compile(r"\d+(?:시간|일|개월|년|%|원|만원|억원|배)")
_KEEP_POS_PREFIXES = ("NNG", "NNP", "VV", "VA", "XR", "SN", "SL", "MAG", "MM")


class LegalTokenizer(Protocol):
    """Tokenizer interface for sparse retrieval."""

    def tokenize(self, text: str) -> list[str]:
        ...


class WhitespaceTokenizer:
    """Simple regex whitespace/alphanumeric baseline tokenizer (ablation baseline)."""

    def tokenize(self, text: str) -> list[str]:
        return [tok.lower() for tok in _WS_TOKEN_RE.findall(text or "") if len(tok) >= 1]


class KiwiLegalTokenizer:
    """Morpheme + legal-citation tokenizer built on kiwipiepy."""

    def __init__(self) -> None:
        self._kiwi = Kiwi()

    def tokenize(self, text: str) -> list[str]:
        if not text:
            return []

        tokens: list[str] = []

        # Preserve exact Korean statute article markers & numeric legal units
        for m in _LEGAL_REF_RE.finditer(text):
            tokens.append(m.group(0))
        for m in _NUMERIC_UNIT_RE.finditer(text):
            tokens.append(m.group(0))

        # Extract normalized Korean content morphemes
        for morph in self._kiwi.tokenize(text):
            if morph.tag in _KEEP_POS_PREFIXES:
                form = morph.form.lower().strip()
                if form:
                    tokens.append(form)

        return tokens
