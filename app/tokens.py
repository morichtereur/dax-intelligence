"""Tokenizer for the BM25 pass.

Plain str.split() leaves punctuation attached, so "dividend," and "dividend"
are different terms and "€1.90." never matches "1.90".
"""

import re

_TOKEN = re.compile(r"\d[\d.,]*\d|\w+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())
