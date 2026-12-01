"""Text tokenisation shared by the keyword index and the hashing embedder.

Design decisions, in order of application:

1. **Unicode normalisation (NFKC).** Visually identical strings (for example ``e`` + combining
   accent versus the precomposed ``é``) must produce identical tokens, so we normalise first.
2. **Lower-casing.** ``"Policy"`` and ``"policy"`` are the same term.
3. **Word splitting.** A token is a run of Unicode letters and digits (``[^\\W_]+``). Runs may be
   joined by an internal ``-``, ``.`` or ``_`` when a letter or digit follows on both sides.
   That is what keeps codes such as ``ISO-27001``, ``v2.3`` or ``HAL_4031`` in one piece, while a
   sentence-final full stop (``"... ended."``) is *not* absorbed, because nothing follows it.
4. **Compound expansion.** A joined token is emitted whole *and* as its parts:
   ``"iso-27001"`` becomes ``iso-27001``, ``iso``, ``27001``. The whole form gives precise
   matches for people who type the exact code; the parts let ``"27001"`` or ``"iso"`` find it too.
5. **Optional stop-word removal** with a small built-in English list.
6. **Optional plural stripping** with a deliberately crude rule (see :func:`strip_plural`).
   It is off by default so that the benchmark shows what a plain keyword index does with
   inflected queries.
"""

import re
import unicodedata

_TOKEN_RE = re.compile(r"[^\W_]+(?:[-._][^\W_]+)*")
_CONNECTOR_RE = re.compile(r"[-._]")

STOP_WORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can", "do", "does",
        "for", "from", "had", "has", "have", "how", "i", "if", "in", "into", "is", "it", "its",
        "my", "of", "on", "or", "our", "so", "than", "that", "the", "their", "then", "there",
        "these", "they", "this", "to", "was", "we", "were", "what", "when", "where", "which",
        "who", "why", "will", "with", "you", "your",
    }
)  # fmt: skip


def strip_plural(token: str) -> str:
    """Remove a plural ending with three tiny rules (a poor man's stemmer).

    * ``ies`` -> ``y``   (``policies`` -> ``policy``)
    * ``sses``, ``xes``, ``ches``, ``shes`` -> drop ``es``   (``boxes`` -> ``box``)
    * other trailing ``s`` -> dropped, unless the word ends in ``ss``, ``us`` or ``is``

    Tokens of three characters or fewer and tokens containing digits are returned unchanged, so
    codes like ``v2s`` and short words like ``bus`` are safe. The rule is wrong for irregular
    words (``series`` -> ``sery``); it is applied identically to documents and queries, so a
    wrong stem is still consistent.
    """
    if len(token) <= 3 or any(ch.isdigit() for ch in token):
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith(("sses", "xes", "ches", "shes")):
        return token[:-2]
    if token.endswith(("ss", "us", "is")):
        return token
    if token.endswith("s"):
        return token[:-1]
    return token


def tokenize(text: str, *, stop_words: bool = False, plurals: bool = False) -> list[str]:
    """Split ``text`` into normalised tokens, keeping duplicates and order.

    Args:
        text: Arbitrary text.
        stop_words: Drop tokens found in :data:`STOP_WORDS`.
        plurals: Apply :func:`strip_plural` to every token.

    Returns:
        The token list. Repeated words are repeated, because term frequency matters to BM25.
    """
    normalised = unicodedata.normalize("NFKC", text).lower()
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(normalised):
        word = match.group()
        parts = _CONNECTOR_RE.split(word)
        candidates = [word, *parts] if len(parts) > 1 else [word]
        for candidate in candidates:
            if stop_words and candidate in STOP_WORDS:
                continue
            tokens.append(strip_plural(candidate) if plurals else candidate)
    return tokens
