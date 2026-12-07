"""Distinct single-token values for the dense task, taken from the model's own vocabulary.

A value is any vocabulary token of the form " word" (leading space, then 3-12 lowercase
ASCII letters) that the tokenizer encodes back to exactly that one token. Values need
not be English nouns: they only need to be one token each and all different, so that
the gold value is unique and every wrong answer points to exactly one record.

tokenizer.json comes from the local Hugging Face cache or is downloaded (no login needed)
and the list is cached in cache/value_tokens_<name>.json. A few values are then
spot-checked through the API: the model, asked to copy the value from a one-record
prompt, must put it as its top next token.
"""

import json
import random
import urllib.request
from pathlib import Path

from paths import CACHE

# model name used by the scripts -> (cache name, Hugging Face repo holding tokenizer.json)
TOKENIZERS = {
    "parcc/Qwen": ("qwen3", "Qwen/Qwen3-8B"),
    "local/qwen3-1.7b": ("qwen3", "Qwen/Qwen3-1.7B"),
    "local/gemma-3-4b": ("gemma3", "unsloth/gemma-3-4b-it"),
}
SPACE_MARKS = ("\u0120", "\u2581")   # byte-level BPE (Qwen) uses 'Ġ'; SentencePiece (Gemma) uses '▁'
STOP = set("the and for are but not you all any can had her was one our out day get has him his "
           "how man new now old see two way who boy did its let put say she too use that with have "
           "this will your from they know want been good much some time very when come here just "
           "like long make many more only over such take than them well were what".split())


def _tokenizer_file(repo, path):
    """tokenizer.json from the local Hugging Face cache if present (works on compute
    nodes without internet), else downloaded."""
    if path.exists():
        return path
    try:
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(repo, "tokenizer.json"))
    except Exception:
        url = f"https://huggingface.co/{repo}/resolve/main/tokenizer.json"
        print(f"downloading tokenizer: {url}", flush=True)
        with urllib.request.urlopen(url, timeout=300) as r:
            path.write_bytes(r.read())
        return path


def value_tokens(model, oracle=None, n_check=40, seed=0):
    if model not in TOKENIZERS:
        raise SystemExit(f"no tokenizer configured for {model}; add it to TOKENIZERS in value_tokens.py")
    name, repo = TOKENIZERS[model]
    CACHE.mkdir(exist_ok=True)
    out = CACHE / f"value_tokens_{name}.json"
    if out.exists():
        return json.loads(out.read_text())["values"]

    try:
        from tokenizers import Tokenizer
    except ImportError:
        raise SystemExit("pip install tokenizers   (inside .venv), then rerun")
    tj = _tokenizer_file(repo, CACHE / f"tokenizer_{name}.json")
    tok = Tokenizer.from_file(str(tj))
    vocab = json.loads(Path(tj).read_text())["model"]["vocab"]
    if isinstance(vocab, list):                       # Unigram models store [piece, score] pairs
        vocab = [p[0] for p in vocab]

    cands = []
    for piece in vocab:
        if not piece.startswith(SPACE_MARKS):         # a token that begins with a space
            continue
        w = piece[1:]
        if 3 <= len(w) <= 12 and w.isascii() and w.isalpha() and w.islower() and w not in STOP:
            if len(tok.encode(" " + w, add_special_tokens=False).ids) == 1:
                cands.append(w)
    cands = sorted(set(cands))
    print(f"{len(cands)} single-token values in the {name} vocabulary", flush=True)
    if not cands:
        raise SystemExit(f"no usable tokens found in {tj}")

    check = {}
    if oracle is not None and n_check:
        rng = random.Random(seed)
        ok = 0
        for w in rng.sample(cands, min(n_check, len(cands))):
            user = ("Below is a list of records. Each record is a key and its value.\n\nKey 123456: " + w +
                    ".\n\nQuestion: what is the value of Key 123456? "
                    "Reply with only that one word, in plain text with no quotes or formatting.")
            dist, *_ = oracle.next_token(user)
            good = dist[0][0].strip().lower() == w
            ok += good
            check[w] = [t for t, _ in dist[:3]]
        print(f"API spot check: the model copied {ok}/{min(n_check, len(cands))} values as one top token", flush=True)
        if ok < 0.8 * min(n_check, len(cands)):
            raise SystemExit("spot check failed: the API model's tokenizer may differ from "
                             f"{repo}; the value list was not saved")
    out.write_text(json.dumps({"tokenizer": repo, "values": cands, "spot_check": check}, indent=0))
    return cands
