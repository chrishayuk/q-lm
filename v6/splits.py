"""Sealed evaluation splits (QLM-BLOCK-PARITY-001).

confirm5(): the sealed confirm5 sentences, verified against data/ts-c5/SEALED.json (file hashes)
and with the pre-registered exclusion applied (stories whose exact text appears in training or
earlier validation). Returns (sentences, story ids). Call it only at the protocol's confirmation
step. check_confirm5() verifies hashes and counts the admitted sentences from the story-id file
alone, without opening the sentences.
Prototype status: shared utility; sealed evaluation splits (confirm5); no qlm engine use.
"""
import hashlib, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
C5 = os.path.join(HERE, "..", "data/ts-c5")


def _sealed():
    rec = json.load(open(os.path.join(C5, "SEALED.json")))
    for f, h in rec["files"].items():
        p = os.path.join(HERE, "..", "data/ts", "vocab.txt") if f.startswith("vocab.txt") else os.path.join(C5, f)
        assert hashlib.sha256(open(p, "rb").read()).hexdigest() == h, f"{f} does not match its sealed hash"
    return rec


def check_confirm5():
    rec = _sealed()
    excl = set(rec["excluded_exact_duplicate_stories"])
    ids = [int(x) for x in open(os.path.join(C5, "confirm5.txt.story"))]
    kept = sum(1 for i in ids if i not in excl)
    assert len(ids) == rec["sentences"] and len(ids) - kept == rec["excluded_sentences"], (len(ids), kept, rec["excluded_sentences"])
    return {"sentences": len(ids), "excluded": len(ids) - kept, "admitted": kept, "excluded_stories": len(excl)}


def confirm5():
    rec = _sealed()
    excl = set(rec["excluded_exact_duplicate_stories"])
    ids = [int(x) for x in open(os.path.join(C5, "confirm5.txt.story"))]
    sents = [l.split() for l in open(os.path.join(C5, "confirm5.txt"))]
    assert len(sents) == len(ids)
    keep = [k for k, i in enumerate(ids) if i not in excl]
    return [sents[k] for k in keep], [ids[k] for k in keep]


if __name__ == "__main__":
    print(json.dumps(check_confirm5()))
