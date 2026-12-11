"""Cleaning for the RoBERTa model.

Applies the project's shared clean_text (Unicode NFKC, URL removal,
whitespace) after stripping HTML tags/entities, as the original RoBERTa
package did. Only the RoBERTa model uses the HTML step: the verified
baseline and MiniLM models were trained without it, so their inputs are
unchanged.
"""

from __future__ import annotations

import warnings

from bparadigm.sentiment import clean_text


def strip_html(text: str) -> str:
    if "<" not in text and "&" not in text:
        return text  # fast path: nothing to strip
    from bs4 import BeautifulSoup, MarkupResemblesLocatorWarning

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MarkupResemblesLocatorWarning)
        return BeautifulSoup(text, "html.parser").get_text(separator=" ")


def clean_text_html(text) -> str:
    if not isinstance(text, str):
        return ""
    return clean_text(strip_html(text))
