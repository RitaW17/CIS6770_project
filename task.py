"""Synthetic key-value retrieval task (the instance q and the slot operator).

An instance is k items. Each item is one line "Key 483920: lantern." followed by a few
neutral filler sentences. Exactly one item is the gold item; the question at the end asks
for its value. Moving the gold item to slot i removes it and reinserts it at i; all other
items keep their relative order (the distractor order sigma is fixed per instance).

Context length is controlled only by the number of filler sentences per slot, so the
domain [k] is the same at every length.
"""

import hashlib
from dataclasses import dataclass

import numpy as np

# Candidate values: common English nouns. The model backend keeps only those that are a
# single token (with a leading space) for its tokenizer.
NOUNS = """
apple anchor arrow badge banana barrel basket beacon bell belt bench berry blade blanket
bottle bowl bracelet brick bridge broom brush bucket button cabin cable cactus camera
candle canoe canvas carpet carrot castle cello chain chalk cherry chimney circle clock
cloud coat coconut coin collar comet compass cookie copper cotton crayon crown crystal
cup curtain cushion dagger desk diamond dolphin donkey door dragon drum eagle elbow
engine falcon feather fence fiddle flag flute forest fork fountain fox frog garlic gate
glove goat grape guitar hammer harbor helmet honey hook horse island jacket jar jewel
kettle kite ladder lamp lantern lemon lighthouse lion lizard lobster magnet mango map
marble meadow melon mirror monkey moon mountain mug needle nest notebook ocean olive
onion orange orchid otter oven owl paddle palace panda paper parrot peach peanut pearl
pebble pencil pepper piano pillow pine planet plate plum pocket pony potato puzzle
pyramid rabbit radio raven ribbon river robot rocket rope rose saddle sail salmon sandal
scarf scissors shell shield ship shovel silver skate sled snail spider spoon squirrel
star statue stone stove sugar sunflower sword table teapot tent thimble ticket tiger
toast tomato tower tractor train trumpet tulip tunnel turtle umbrella vase velvet
violin wagon wallet walnut whale wheel whistle window wizard wolf yacht zebra
button cabinet canyon carriage cathedral cinnamon clover cobra cradle cricket crystal
dove emerald fern galaxy glacier hamster hazel ivory jasmine kitten lantern leopard
lily maple mitten nickel oak oyster pumpkin quartz reindeer sapphire scooter sparrow
spinach thistle topaz trout velvet walrus willow
""".split()

# Filler: neutral sentences built from templates. Their vocabulary is kept disjoint from
# NOUNS so filler never mentions a candidate value.
_SUBJECTS = ["The committee", "A local group", "The staff", "Most visitors", "The office",
             "Several residents", "The new manager", "A small team", "The council",
             "Some students", "The volunteers", "An old friend", "The organizers",
             "The neighbors", "A few workers", "The board"]
_VERBS = ["discussed", "reviewed", "postponed", "planned", "described", "mentioned",
          "approved", "considered", "summarized", "announced", "revisited", "noted"]
_OBJECTS = ["the schedule", "the budget", "the weekly report", "a minor change",
            "the next meeting", "the annual survey", "the travel plans", "a short memo",
            "the seating chart", "the updated policy", "the delivery times",
            "the parking rules", "the holiday hours", "the training session"]
_TAILS = ["on Tuesday", "after lunch", "last spring", "without much debate",
          "in some detail", "for a while", "earlier that week", "before the deadline",
          "at the end of the day", "during the morning", "once again", "as expected"]

FILLER_WORDS = {w.lower().strip(".,") for part in (_SUBJECTS, _VERBS, _OBJECTS, _TAILS)
                for phrase in part for w in phrase.split()}
NOUNS = sorted(set(n for n in NOUNS if n not in FILLER_WORDS))

INSTRUCTION = ("Below is a list of records. Each record starts with a key and its value, "
               "followed by unrelated notes. Find the value of the requested key.")


def filler_sentence(rng):
    return (f"{rng.choice(_SUBJECTS)} {rng.choice(_VERBS)} {rng.choice(_OBJECTS)} "
            f"{rng.choice(_TAILS)}.")


@dataclass
class Instance:
    seed: int
    k: int
    n_filler: float              # average filler sentences per slot
    keys: list                   # k distinct 6-digit strings
    values: list                 # k distinct nouns
    fillers: list                # k filler strings
    gold: int                    # index (0-based, original order) of the gold item
    key_shared_digits: int = 0

    def cache_key(self):
        """Identifies the instance contents for the query cache."""
        blob = "|".join([str(self.seed), str(self.k), f"{self.n_filler:.4f}",
                         str(self.key_shared_digits), ",".join(self.values)])
        return hashlib.sha1(blob.encode()).hexdigest()[:16]

    @property
    def gold_key(self):
        return self.keys[self.gold]

    @property
    def gold_value(self):
        return self.values[self.gold]

    def order(self, slot):
        """Item indices in context order with the gold item at `slot` (1-indexed)."""
        if not 1 <= slot <= self.k:
            raise ValueError(f"slot {slot} outside 1..{self.k}")
        distractors = [t for t in range(self.k) if t != self.gold]
        return distractors[: slot - 1] + [self.gold] + distractors[slot - 1:]

    def gold_slot_in_original_order(self):
        return self.gold + 1


def make_instance(seed, k, n_filler, nouns, key_shared_digits=0):
    """Generate one instance from a seed.

    nouns: the single-token nouns allowed for this model (need at least k).
    key_shared_digits: if > 0, all keys share their first d digits (harder task).
    """
    if len(nouns) < k:
        raise ValueError(f"need at least {k} single-token nouns, have {len(nouns)}")
    rng = np.random.default_rng(seed)

    keys = set()
    prefix = "".join(str(rng.integers(1, 10)) if i == 0 else str(rng.integers(0, 10))
                     for i in range(key_shared_digits))
    while len(keys) < k:
        rest = "".join(str(rng.integers(0, 10)) for _ in range(6 - key_shared_digits))
        key = prefix + rest
        if key[0] != "0":
            keys.add(key)
    keys = list(keys)
    rng.shuffle(keys)

    values = list(rng.choice(nouns, size=k, replace=False))
    # n_filler may be fractional: each slot gets floor(n) or ceil(n) sentences, so the
    # average is n and the context length can be set finely.
    base, frac = int(np.floor(n_filler)), n_filler - np.floor(n_filler)
    counts = base + (rng.random(k) < frac).astype(int)
    fillers = [" ".join(filler_sentence(rng) for _ in range(c)) for c in counts]
    gold = int(rng.integers(0, k))
    return Instance(seed, k, n_filler, keys, [str(v) for v in values], fillers, gold,
                    key_shared_digits)


def user_content(inst, slot):
    """The user message with the gold item at `slot`."""
    records = []
    for t in inst.order(slot):
        line = f"Key {inst.keys[t]}: {inst.values[t]}."
        if inst.fillers[t]:
            line += " " + inst.fillers[t]
        records.append(line)
    question = f"Question: What is the value of key {inst.gold_key}? Answer with the value only."
    return INSTRUCTION + "\n\n" + "\n\n".join(records) + "\n\n" + question


ASSISTANT_PREFIX = "The value is"
