"""Is a value safe to use as the GOLD answer?

h reads the probability of ONE token, so the gold value must be a word the model
actually answers with as that single token, and confidently. Two failures seen on
PARCC Qwen3.8-27B with raw vocabulary tokens:
  ' vatanda'  exists as a token, but the model writes ' vat' + 'anda'   -> h = 0
  ' yeni'     the model answers ' yeni' but also puts mass on ' **' (bold) and
              ' new' (a translation)                                  -> h ~ 0.6 everywhere
So a gold value must (1) be an ordinary English word (english_words.txt, from the
hunspell en_US dictionary, plus regular inflections: -s, -es, -ies, -ed, -d, -ing,
-er, -ers, -ly) and (2) be copied from a one-record prompt as the top next token
with probability > MIN_P, and (3) hold at least MIN_WORD_SHARE of the probability
on word-like tokens. Lost mass is treated by kind: format tokens (newlines, '**')
only lower h evenly, so a plain word such as 'children' (p = 0.65, the rest on
'\n\n') passes; a rival WORD (' new' for 'yeni', ' vat' for 'vatanda') makes h
unreliable, so it fails. Distractor values are not restricted.
"""

from pathlib import Path

from oracle import norm
from task import build_dense_prompt

MIN_P = 0.5          # raw probability of the gold token (format tokens may take the rest)
MIN_WORD_SHARE = 0.9 # gold's share among word-like tokens (no other word may compete)
_ENGLISH = None


def english_words():
    global _ENGLISH
    if _ENGLISH is None:
        path = Path(__file__).with_name("english_words.txt")
        _ENGLISH = {w.strip() for w in path.read_text().splitlines() if w and not w.startswith("#")}
    return _ENGLISH


SUFFIXES = ("ies", "es", "s", "ed", "d", "ing", "ers", "er", "ly")


def is_english(word):
    """In the dictionary, or a regular inflection of a dictionary word."""
    E = english_words()
    if word in E:
        return True
    for suf in SUFFIXES:
        if word.endswith(suf) and len(word) > len(suf) + 2:
            stem = word[: -len(suf)]
            if stem in E or stem + "e" in E or (suf == "ies" and stem + "y" in E):
                return True
            if len(stem) > 2 and stem[-1] == stem[-2] and stem[:-1] in E:   # stopped, running
                return True
    return False


def gold_ok(oracle, value):
    """(ok, reason)."""
    if not is_english(value):
        return False, "not an English word"
    probe = {"gold": (123456, value), "distractors": []}
    dist, *_ = oracle.next_token(build_dense_prompt(probe, 1), gold=value)
    tok = dist[0][0]
    if norm(tok) != value:
        return False, f"model starts with {tok!r}"
    # all spellings of the gold word count together (" word" and "word" after a quote)
    p = sum(q for t, q in dist if norm(t) == value)
    if p <= MIN_P:
        return False, f"copied with p = {p:.2f} <= {MIN_P}"
    words = [(t, q) for t, q in dist if norm(t).isalpha()]
    share = p / sum(q for _, q in words)
    if share < MIN_WORD_SHARE:
        rival = max((x for x in words if norm(x[0]) != value), key=lambda x: x[1])
        return False, f"gold has {share:.2f} of the word-like mass; rival {rival[0]!r} p = {rival[1]:.2f}"
    return True, "ok"
