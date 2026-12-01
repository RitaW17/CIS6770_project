"""Synthetic key-value retrieval task (the project's main task).

An instance q has k records "Key 483920: lantern." each followed by neutral filler.
Exactly one record is the gold item; the question at the end asks for its value.
Moving the gold item to slot i removes it and reinserts it at i; every other record
(and every slot's filler) keeps its place, so only the gold record moves.

Context length is controlled only by the filler per slot; k stays fixed.
"""

import random

NOUNS = (
    "lantern river window garden pencil bottle castle forest blanket ladder engine mirror "
    "basket candle carpet button pocket rabbit tiger dragon pirate wizard violin trumpet "
    "guitar piano rocket planet comet island desert valley canyon meadow harbor bridge "
    "tunnel tower palace temple museum library kitchen cellar attic chimney fence gate hammer "
    "shovel bucket barrel saddle anchor compass helmet shield sword arrow cannon wagon "
    "carriage sleigh kettle teapot spoon ladle napkin pillow mattress curtain ribbon thread "
    "needle zipper wallet ticket stamp envelope parcel magnet battery cable socket printer "
    "camera puzzle marble pebble crystal diamond pearl silver copper bronze velvet cotton "
    "leather cactus tulip daisy maple cedar willow acorn walnut peanut cherry lemon melon "
    "peach plum onion carrot pepper cabbage falcon eagle parrot penguin dolphin otter badger "
    "beaver turtle saucer violet orchid lobster oyster hornet beetle spider jacket sweater "
    "scarf glove boot sandal hat crown ring bracelet locket mitten trophy medal banner flag "
    "kite drum flute harp cello trolley tractor canoe yacht ferry glacier volcano lagoon "
    "orchard vineyard prairie cottage barn stable granary quarry mill forge loom spindle"
).split()

_SUBJ = ["The committee", "A local farmer", "The museum staff", "Several volunteers",
         "The town council", "A delivery driver", "The school board", "Two engineers",
         "The weather service", "A small bakery", "The library", "Most residents",
         "The ferry operator", "A visiting choir", "The park rangers", "The regional office"]
_VERB = ["reviewed", "discussed", "postponed", "announced", "inspected", "updated",
         "described", "organized", "planned", "reported on", "approved", "cleaned up"]
_OBJ = ["the spring schedule", "a new bus route", "the old stone bridge", "the harvest figures",
        "the community garden", "a short exhibit on local trade", "the hiking trail",
        "the evening concert", "the parking rules", "the annual fair", "the reading room",
        "the river path", "the repair budget", "the holiday hours", "the safety equipment"]
_WHEN = ["on Tuesday", "last week", "earlier this month", "after lunch", "before the weekend",
         "during the morning", "in the afternoon", "late on Friday", "at the start of the season"]


def filler_sentence(rng):
    return f"{rng.choice(_SUBJ)} {rng.choice(_VERB)} {rng.choice(_OBJ)} {rng.choice(_WHEN)}."


def similar_keys(rng, k):
    """A gold key and k-1 distractor keys that each differ from it in one or two digits
    (one-digit changes and adjacent swaps first, then two-digit changes), shuffled.
    Returned with the gold key first."""
    gold = str(rng.randrange(100000, 1000000))
    near = set()
    for p in range(6):                                   # one digit changed
        for d in "0123456789":
            if d != gold[p] and not (p == 0 and d == "0"):
                near.add(gold[:p] + d + gold[p + 1:])
    for p in range(5):                                   # two neighbours swapped
        sw = gold[:p] + gold[p + 1] + gold[p] + gold[p + 2:]
        if sw != gold and sw[0] != "0":
            near.add(sw)
    near = sorted(near)
    rng.shuffle(near)
    picked = near[:k - 1]
    while len(picked) < k - 1:                           # two digits changed, if more are needed
        a, b = rng.sample(range(6), 2)
        c = list(gold)
        c[a] = rng.choice([d for d in "0123456789" if d != gold[a] and not (a == 0 and d == "0")])
        c[b] = rng.choice([d for d in "0123456789" if d != gold[b] and not (b == 0 and d == "0")])
        c = "".join(c)
        if c != gold and c not in picked:
            picked.append(c)
    return [int(gold)] + [int(x) for x in picked]


def make_instance(k, filler_per_slot, values, seed, keys="random"):
    """One instance. `values` is the pool of single-token nouns (at least k of them).
    keys="random": distinct random 6-digit keys (the spec's task).
    keys="similar": every distractor key differs from the gold key in one or two digits
    (harder: the model must match the exact key, not just its neighbourhood)."""
    rng = random.Random(seed)
    if keys == "similar":
        keys = similar_keys(rng, k)
    elif keys == "random":
        keys = rng.sample(range(100000, 1000000), k)
    else:
        raise ValueError(f"keys must be 'random' or 'similar', not {keys!r}")
    vals = rng.sample(list(values), k)
    records = list(zip(keys, vals))
    gold, distractors = records[0], records[1:]
    filler = [" ".join(filler_sentence(rng) for _ in range(filler_per_slot)) for _ in range(k)]
    return {"k": k, "seed": seed, "gold": gold, "distractors": distractors, "filler": filler}


def record_order(inst, slot):
    """Records in prompt order with the gold item at 1-based `slot`."""
    items = list(inst["distractors"])
    items.insert(slot - 1, inst["gold"])
    return items


def build_prompt(inst, slot):
    """User message with the gold item at 1-based `slot`."""
    lines = [f"Key {key}: {val}. {inst['filler'][s]}".rstrip()
             for s, (key, val) in enumerate(record_order(inst, slot))]
    return ("Below is a list of records. Each record starts with a key and its value, "
            "followed by unrelated notes.\n\n" + "\n".join(lines) +
            f"\n\nQuestion: what is the value of Key {inst['gold'][0]}? "
            "Reply with only that one word, in plain text with no quotes or formatting.")


def filler_for_tokens(target_tokens, k, chars_per_token=4.7):
    """Filler sentences per slot so the prompt is about `target_tokens` long.
    chars_per_token = 4.7 was measured on PARCC Qwen3.8-27B; the true length is
    always read back from the API (usage.prompt_tokens) and reported."""
    base_chars = 300 + k * 23                      # header, question, "Key 123456: value."
    sent_chars = 62                                # mean filler sentence + space
    need = target_tokens * chars_per_token - base_chars
    return max(0, round(need / (k * sent_chars)))


# --------------------------------------------------------------------------- #
# Dense variant: the context is filled with records only (no filler), as in the
# key-value task of Liu et al. The number of records n is large (thousands), so
# gold positions are queried on a grid of depths rather than exhaustively.
# Only the gold value is unique; distractor values are drawn with replacement
# from the pool minus the gold value (there are far fewer single-token nouns than
# records) unless the pool has at least n values, in which case every record gets
# its own value. Keys are distinct 6-digit numbers.
# --------------------------------------------------------------------------- #

EXTRA_NOUNS = (
    "apple apron arch armor axe bag ball balloon banana band bank barrel bat beach bean bear "
    "bed bee bell belt bench berry bird blade boat bone book bottle bowl box brain branch "
    "brick broom brush bubble bucket bull bus cake can candy cap car card cart cat chain chair "
    "chalk cheese chest chicken circle clock cloud coat coin collar comb cow cup cushion desk "
    "dish dog doll door dress drill duck egg elbow engine eye fan farm feather finger fish "
    "flower fork fox frog fruit garage giraffe goat grape grass hair hand heart horn horse "
    "house ink iron island jar jelly jewel key king kitten knife knot lamp leaf leg letter lid "
    "lion lip lock map mask match milk monkey moon mouse mouth mug nail neck nest net nose nut "
    "oven owl page paint pan paper pen pig pin pipe plane plate plow pot potato pump queen "
    "rail rain rat rice ring road robe rock roof root rope rose sail salt sand scale school "
    "screw seed sheep shelf ship shirt shoe skirt sky snake sock sofa soup spade sponge spoon "
    "spring square star steam stem stick stone stove straw street string sugar sun table tail "
    "tent thumb toe tooth towel town toy train tray tree truck umbrella van vase wall watch "
    "water wave wheel whip whistle wing wire wolf worm yard zebra"
).split()


def near_keys(gold):
    """All keys that differ from `gold` (a 6-digit string) in one or two digits, or by
    one swap of neighbours, with no leading zero."""
    out = set()
    digits = "0123456789"
    for a in range(6):
        for da in digits:
            if da == gold[a] or (a == 0 and da == "0"):
                continue
            one = gold[:a] + da + gold[a + 1:]
            out.add(one)
            for b in range(a + 1, 6):
                for db in digits:
                    if db != gold[b]:
                        out.add(one[:b] + db + one[b + 1:])
    for p in range(5):
        sw = gold[:p] + gold[p + 1] + gold[p] + gold[p + 2:]
        if sw[0] != "0":
            out.add(sw)
    out.discard(gold)
    return sorted(out)


def make_dense_instance(n, values, seed, keys="random", near=0, fmt="key"):
    """n records, no filler. keys="similar" puts every near-miss of the gold key
    (one or two digits changed, or a neighbour swap; about 1,300 keys) among the
    distractors, the rest random. With keys="random", near=N puts N such near-miss keys
    at random positions among random keys, closest first (one digit changed or a
    neighbour swap, about 59 keys; random keys contain about one of these). fmt="compact" writes "570241: avid" instead
    of "Key 570241: avid." (build_dense_prompt). near=0, fmt="key" give exactly the
    instances of earlier runs."""
    rng = random.Random(seed)
    gold_key = str(rng.randrange(100000, 1000000))
    unique = len(values) >= n
    if unique:                       # every record gets its own value
        vals = rng.sample(list(values), n)
        gold_val, dvals = vals[0], vals[1:]
    else:                            # only the gold value is unique
        gold_val = rng.choice(values)
        pool = [v for v in values if v != gold_val]
    taken = {gold_key}
    dkeys = []
    if keys == "similar":
        near = near_keys(gold_key)
        rng.shuffle(near)
        dkeys = near[:n - 1]
        taken.update(dkeys)
    elif keys != "random":
        raise ValueError(f"keys must be 'random' or 'similar', not {keys!r}")
    elif near:                       # near-miss keys among the random ones, closest first:
        close = near_keys(gold_key)  # one digit changed or a neighbour swap (about 59),
        one = [k for k in close if sum(a != b for a, b in zip(k, gold_key)) == 1
               or sorted(k) == sorted(gold_key)]
        two = [k for k in close if k not in set(one)]  # then two digits changed
        rng.shuffle(one)
        rng.shuffle(two)
        dkeys = (one + two)[:near]
        taken.update(dkeys)
    while len(dkeys) < n - 1:
        kk = str(rng.randrange(100000, 1000000))
        if kk not in taken:
            taken.add(kk)
            dkeys.append(kk)
    rng.shuffle(dkeys)
    if unique:
        distractors = [(int(kk), v) for kk, v in zip(dkeys, dvals)]
    else:
        distractors = [(int(kk), rng.choice(pool)) for kk in dkeys]
    return {"n": n, "seed": seed, "keys": keys, "gold": (int(gold_key), gold_val),
            "distractors": distractors, "unique_values": unique, "near": near, "fmt": fmt}


def dense_order(inst, pos):
    items = list(inst["distractors"])
    items.insert(pos - 1, inst["gold"])
    return items


def build_dense_prompt(inst, pos):
    """User message with the gold record at 1-based position `pos` of n."""
    if inst.get("fmt", "key") == "compact":     # about 9 tokens per record instead of 12
        lines = [f"{k}: {v}" for k, v in dense_order(inst, pos)]
        head = "Below is a list of entries. Each line is a key, a colon, and its value.\n\n"
        ask = f"\n\nQuestion: what is the value of key {inst['gold'][0]}? "
    else:
        lines = [f"Key {k}: {v}." for k, v in dense_order(inst, pos)]
        head = "Below is a list of records. Each record is a key and its value.\n\n"
        ask = f"\n\nQuestion: what is the value of Key {inst['gold'][0]}? "
    return (head + "\n".join(lines) + ask +
            "Reply with only that one word, in plain text with no quotes or formatting.")
