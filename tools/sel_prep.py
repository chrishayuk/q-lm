"""QLM-WORKING-GRAPH-001 rev 2: the selection stories, data-ts-sel/dev.txt.

Whole training stories from sentence 300,000 onward (never in the first n
sentences for n <= 300,000), in corpus order, packed into blocks of exactly
1000, 1000, 1000 and 4500 sentences (fit, candidate fit, scoring, gate only):
each block takes stories in corpus order while 60 or more sentences remain,
then one or two further whole stories whose lengths sum to the remainder. No
story is truncated and every block ends at a story boundary.

    python3 -I tools/sel_prep.py
Prototype status: data preparation; builds the selection stories (data-ts-sel); no qlm engine use.
"""
tr = open("data-ts/train.txt").read().split("\n")[:346098]
ids = [int(x) for x in open("data-ts/train.txt.story")]
spans, i = [], 300000
while ids[i] == ids[i - 1]:
    i += 1
while i < len(ids):
    j = i
    while j < len(ids) and ids[j] == ids[i]:
        j += 1
    spans.append((i, j))
    i = j
spans = spans[:-1]  # the corpus's last story may be cut by the corpus end
out, used, k = [], set(), 0
for size in (1000, 1000, 1000, 4500):
    blk = []
    for si, (a, b) in enumerate(spans):  # in corpus order, until at most 60 sentences remain
        if si in used or len(blk) + (b - a) > size - 60:
            continue
        blk += list(range(a, b))
        used.add(si)
    free = [si for si in range(len(spans)) if si not in used]
    L = lambda si: spans[si][1] - spans[si][0]
    r = size - len(blk)  # the rest from one or two whole unused stories whose lengths sum to it exactly
    pick = next(([x] for x in free if L(x) == r), None) or next(([x, y] for x in free for y in free if x < y and L(x) + L(y) == r), None)
    for si in pick:
        blk += list(range(*spans[si]))
        used.add(si)
    assert len(blk) == size, (size, len(blk))
    out += blk
open("data-ts-sel/dev.txt", "w").write("\n".join(tr[x] for x in out) + "\n")
open("data-ts-sel/dev.txt.story", "w").write("\n".join(str(ids[x]) for x in out) + "\n")
from collections import Counter
full = Counter(ids)
got = Counter(ids[x] for x in out)
assert all(got[s] == full[s] for s in got), "a story is truncated"
print(f"{len(out)} sentences, {len(got)} whole stories, last train sentence used {max(out)}")
