"""EXPLORATORY (2026-12-06, QLM-COHERENCE-001 / boundary diagnostic): where does information cross the sentence boundary?
On dev stories (lines 1000-2999, 25,865 tokens), every token is classed by what an earlier part of the STORY could tell:
  within   a content word already in the current sentence (attention can read it)
  cross    a content word seen only in earlier sentences (attention cannot; only story memory can carry it)
  new      a content word not seen earlier in the story
  function non-content tokens (punctuation, END, function words by the stop list)
and scored under (a) the sentence model alone (no story memory), (b) with FR-story-open's story memory, for FR's
sentence model (A) and GEN-003's strongest (H2xL+R). Also bits by sentence index and by position in the sentence.
Usage: QLM_REPR=<engine with log_probs_from> python3 v6/coh_boundary.py"""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(os.path.dirname(HERE))
import storygen as sg  # noqa: E402
import gen002_ctx as g2  # noqa: E402

base = sg.Model(sg.FRS + "-open")
import gen003  # noqa: E402

stories = g2.dev_stories(base, 1000, 3000)
vocab = base.vocab
content = np.array([w.isalpha() for w in vocab] + [False])
stop = set(open("data/stopwords.txt").read().split()) if os.path.exists("data/stopwords.txt") else set()
FUNC = {"the", "a", "an", "and", "to", "was", "he", "she", "it", "they", "of", "in", "his", "her", "said", "is", "with",
        "on", "for", "that", "had", "were", "at", "you", "i", "but", "so", "be", "not", "very", "then", "one", "day",
        "their", "them", "we", "me", "my", "up", "all", "too", "could", "would", "did", "do", "saw", "went", "time"} | stop
iscontent = np.array([content[i] and (i >= len(vocab) or vocab[i] not in FUNC) for i in range(len(content))])
out = {}
for arm in ("A", "H2xL+R"):
    lm = gen003.sentence_lm(arm)
    rec = []
    for st in stories:
        s = base.m.story_session(4000)
        story_seen = set()
        for k, sent in enumerate(st):
            Z = lm.sentence(sent)
            sent_seen = set()
            for i, t in enumerate(sent):
                z = np.ascontiguousarray(Z[i], dtype=float)
                lp_story = float(np.asarray(s.log_probs_from(z))[t])
                lp_sent = float(z[t] - np.logaddexp.reduce(z))
                if t < len(iscontent) and iscontent[t]:
                    cls = "within" if t in sent_seen else ("cross" if t in story_seen else "new")
                else:
                    cls = "function"
                rec.append((cls, k, i, lp_sent, lp_story))
                s.push_unscored(t)
                sent_seen.add(t)
                story_seen.add(t)
    cls = np.array([r[0] for r in rec])
    k = np.array([r[1] for r in rec])
    pos = np.array([r[2] for r in rec])
    a = -np.array([r[3] for r in rec]) / np.log(2)
    b = -np.array([r[4] for r in rec]) / np.log(2)
    res = {"tokens": len(rec), "bits": {"sentence_model": float(a.mean()), "with_story_memory": float(b.mean())}, "by_class": {}}
    for c in ("within", "cross", "new", "function"):
        m = cls == c
        res["by_class"][c] = {"tokens": int(m.sum()), "share": float(m.mean()), "sentence_model": float(a[m].mean()),
                              "with_story_memory": float(b[m].mean()), "story_memory_gain": float(a[m].mean() - b[m].mean()),
                              "share_of_total_bits_with_memory": float(b[m].sum() / b.sum())}
    res["by_sentence_index"] = {str(j): {"tokens": int((k == j).sum()), "sentence_model": float(a[k == j].mean()), "with_story_memory": float(b[k == j].mean())}
                                for j in range(0, 8)}
    res["by_position"] = {str(j): {"tokens": int((pos == j).sum()), "sentence_model": float(a[pos == j].mean()), "with_story_memory": float(b[pos == j].mean())}
                          for j in range(0, 12)}
    later = k > 0
    res["later_sentences_first3_positions"] = {"sentence_model": float(a[later & (pos < 3)].mean()), "with_story_memory": float(b[later & (pos < 3)].mean())}
    out[arm] = res
    print(arm, json.dumps({"bits": res["bits"], "by_class": res["by_class"]}, indent=1), flush=True)
json.dump(out, open("docs/tables/explore/coherence-boundary.json", "w"), indent=1)
