"""EXPLORATORY (2026-12-07 overnight, QLM-BND-008): generated TRAINING stories that demand binding, for a corpus
mixture (TinyStories + these). Written here; no benchmark text.

Held out from the evaluation probe (v6/comp001.py) by construction: disjoint names, objects, places and verbs, so
transfer to the probe is transfer to new entities and phrasings. No bAbI location word (bathroom, bedroom, garden,
hallway, kitchen, office) appears. Each story is 3 to 4 sentences; the final sentence names one entity and ends with
the word bound to it (possession, location, or a two-hop carry), with optional distractor sentences.
"""
import numpy as np

NAMES = ["bob", "sally", "joe", "kate", "nina", "leo", "zoe", "dan", "pip", "ella", "finn"]
OBJECTS = ["cup", "bell", "shell", "stick", "coin"]
PLACES = ["pond", "shop", "hill", "yard", "barn", "cave", "tent"]
DISTRACT = ["the sun was hot .", "the wind blew .", "a bird sang .", "the sky was blue .", "a dog barked ."]


def story(rng):
    a, b = rng.choice(NAMES, 2, replace=False)
    x, y = rng.choice(OBJECTS, 2, replace=False)
    p, q = rng.choice(PLACES, 2, replace=False)
    kind = rng.integers(3)
    if kind == 0:
        s = [f"{a} got a {x} .", f"{b} got a {y} ."]
        end = f"{a} liked the {x} ."
    elif kind == 1:
        s = [f"{a} walked to the {p} .", f"{b} ran to the {q} ."]
        end = f"{a} was happy at the {p} ."
    else:
        mv = [f"{b} ran to the {q} .", f"{a} walked to the {p} ."]
        s = [f"{a} picked up the {x} ."] + (mv if rng.integers(2) else mv[::-1])
        end = f"the {x} was in the {p} ."
    if kind < 2 and rng.integers(2):
        s = s[::-1]
    if rng.integers(2) and len(s) < 3:
        s.insert(int(rng.integers(len(s) + 1)), str(rng.choice(DISTRACT)))
    return s + [end]


def stories(n, seed=8, index=None):
    """n stories as lists of token-id sentences (END appended), via index (word -> id)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        out.append([[index[w] for w in s.split()] for s in story(rng)])
    return out
