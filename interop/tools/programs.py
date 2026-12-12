"""QLM models as declared programs. Operations are architecture-neutral; definitions only group them."""
def s(out, op, *a, **k): return {"let": out.split() if out else [], "op": op, **({"in": list(a)} if a else {}), **k}
def call(out, d, *a, label=None): return s(out, "call", *a, **{"def": d}, **({"as": label} if label else {}))
def const(out, v, dtype="f64"): return s(out, "const", dtype=dtype, value=str(v))
def define(params, body, returns): return {"params": params.split(), "body": body, "returns": returns.split()}

def address(bands, by_query):
    """Bilinear relevance of earlier inputs to the current one, plus a bias by bucketed distance."""
    b = [s("q", "take", "vectors", "current", axis=0), s("k", "take", "vectors", "history", axis=0),
         s("qm", "contract", "q", "m", spec="i,ij->j"), s("content", "contract", "k", "qm", spec="nj,j->n"),
         s("n", "length", "history"), s("at", "range", "n"), s("distance", "sub", "n", "at"),
         s("band", "bucket", "distance", edges=bands), s("bias", "take", "band_bias", "band", axis=0)]
    if not by_query: return define("current history vectors m band_bias", b + [s("scores", "add", "content", "bias")], "scores")
    return define("current history vectors m band_bias band_query", b + [s("near", "add", "content", "bias"), s("offsets", "contract", "band_query", "q", spec="bi,i->b"),
         s("offset", "take", "offsets", "band", axis=0), s("scores", "add", "near", "offset")], "scores")

def softmax_route(temp="1.0"):
    return define("scores", [s("idx", "select", "scores", keep="finite", ties="lowest_index"), s("v", "take", "scores", "idx", axis=0),
        s("top", "reduce", "v", func="max", keep=True), s("d", "sub", "v", "top"), const("temp", temp), s("t", "div", "d", "temp"), s("e", "map", "t", func="exp"),
        s("z", "reduce", "e", func="sum", keep=True), s("w", "div", "e", "z")], "idx w")
def damped_route(k):
    return define("scores", [s("idx", "select", "scores", count=k, keep="positive", ties="lowest_index"), s("v", "take", "scores", "idx", axis=0),
        s("sum", "reduce", "v", func="sum", keep=True), const("one", "1.0"), s("z", "add", "sum", "one"), s("w", "div", "v", "z")], "idx w")
WEIGHTED_READ = define("table history idx w", [s("nodes", "take", "history", "idx", axis=0), s("rows", "take", "table", "nodes", axis=0), s("out", "contract", "w", "rows", spec="i,ij->j")], "out")
HMM_FILTER = define("pred symbol transition emission", [s("e", "take", "emission", "symbol", axis=1), s("joint", "mul", "pred", "e"), s("z", "reduce", "joint", func="sum", keep=True),
        s("post", "div", "joint", "z"), s("next", "contract", "post", "transition", spec="i,ij->j")], "post next")
PROJECT = define("u p mu scale", [s("z", "contract", "u", "p", spec="i,ij->j"), s("c", "sub", "z", "mu"), s("g", "mul", "c", "scale")], "g")
def nearest_memory(k):
    return define("u keys vals tau", [s("d", "sub", "u", "keys"), s("sq", "map", "d", func="square"), s("dist", "reduce", "sq", func="sum"), s("near", "map", "dist", func="neg"),
        s("idx", "select", "near", count=k, keep="finite", ties="lowest_index"), s("v", "take", "near", "idx", axis=0), s("top", "reduce", "v", func="max", keep=True), s("gap", "sub", "v", "top"),
        s("t", "div", "gap", "tau"), s("e", "map", "t", func="exp"), s("z", "reduce", "e", func="sum", keep=True), s("w", "div", "e", "z"),
        s("rows", "take", "vals", "idx", axis=0), s("f", "contract", "w", "rows", spec="i,ij->j")], "idx w f")
READOUT = define("x weights", [const("one", "1.0"), s("bias", "reshape", "one", shape=[1]), s("x1", "concat", "x", "bias"), s("logits", "contract", "x1", "weights", spec="i,ij->j")], "logits")
LOG_SOFTMAX = define("z", [s("top", "reduce", "z", func="max", keep=True), s("d", "sub", "z", "top"), s("e", "map", "d", func="exp"), s("sum", "reduce", "e", func="sum", keep=True),
        s("l", "map", "sum", func="log"), s("logp", "sub", "d", "l")], "logp")

HISTORY = {"dtype": "i64", "shape": [], "growth": "append", "init": "empty", "reset": "sequence"}

def fr(V, K):
    ops = "ein eq1 m bb qb h1_p h1_mu h1_scl k4_table k4_p k4_mu k4_scl w"
    P = define("current history post " + ops, [
        s("e", "take", "ein", "current", axis=0), call("scores", "address", "current", "history", "eq1", "m", "bb", "qb"), call("route_idx route_w", "route", "scores"),
        call("r", "weighted_read", "ein", "history", "route_idx", "route_w", label="read_embedding"), call("g1", "project", "post", "h1_p", "h1_mu", "h1_scl", label="project_h1"),
        call("u_att", "weighted_read", "k4_table", "history", "route_idx", "route_w", label="read_roles"), call("g2", "project", "u_att", "k4_p", "k4_mu", "k4_scl", label="project_k4"),
        s("x", "concat", "e", "r", "g1", "g2"), call("logits", "readout", "x", "w"), call("logp", "log_softmax", "logits")], "logits logp")
    arg = ["@" + o for o in ops.split()]; st = lambda i: {"dtype": "f64", "shape": [K], "growth": "fixed", "init": i, "reset": "sequence"}
    return {"regions": {"history": HISTORY, "occ_pred": st({"operand": "h1_pi"}), "occ_post": st("zeros")},
        "definitions": {"address": address([1, 3, 7], True), "route": softmax_route(), "weighted_read": WEIGHTED_READ, "hmm_filter": HMM_FILTER, "project": PROJECT, "readout": READOUT, "log_softmax": LOG_SOFTMAX, "predict": P},
        "entries": {"begin": {"input": None, "returns": ["logits", "logp"], "body": [const("current", V + 1, "i64"), s("history", "read", region="history"), s("post", "read", region="occ_post"), call("logits logp", "predict", "current", "history", "post", *arg)]},
            "step": {"input": {"name": "token", "below": V + 1}, "returns": ["logits", "logp"], "body": [s("history", "read", region="history"), s("pred", "read", region="occ_pred"),
                call("post next", "hmm_filter", "pred", "token", "@h1_a", "@h1_e"), s("", "write", "next", region="occ_pred"), s("", "write", "post", region="occ_post"),
                call("logits logp", "predict", "token", "history", "post", *arg), s("", "append", "token", region="history")]}},
        "observe": {"u_occ": "post", **{k: f"predict/{k}" for k in "scores route_idx route_w r u_att x logits logp".split()}}}

def f3(V, top, soft):
    ops = "ein eq1 m bb keys vals tau w"
    P = define("current history " + ops, [
        s("e", "take", "ein", "current", axis=0), call("scores", "address", "current", "history", "eq1", "m", "bb"), call("route_idx route_w", "route", "scores"),
        call("r", "weighted_read", "ein", "history", "route_idx", "route_w"), s("u", "concat", "e", "r"), call("mem_idx mem_w f", "nearest_memory", "u", "keys", "vals", "tau"),
        s("x", "concat", "e", "r", "f"), call("logits", "readout", "x", "w"), call("logp", "log_softmax", "logits")], "logits logp")
    arg = ["@" + o for o in ops.split()]
    return {"regions": {"history": HISTORY},
        "definitions": {"address": address([1, 3, 7], False), "route": damped_route(top), "weighted_read": WEIGHTED_READ, "nearest_memory": nearest_memory(soft), "readout": READOUT, "log_softmax": LOG_SOFTMAX, "predict": P},
        "entries": {"begin": {"input": None, "returns": ["logits", "logp"], "body": [const("current", V + 1, "i64"), s("history", "read", region="history"), call("logits logp", "predict", "current", "history", *arg)]},
            "step": {"input": {"name": "token", "below": V + 1}, "returns": ["logits", "logp"], "body": [s("history", "read", region="history"), call("logits logp", "predict", "token", "history", *arg), s("", "append", "token", region="history")]}},
        "observe": {k: f"predict/{k}" for k in "scores route_idx route_w r mem_idx mem_w f x logits logp".split()}}

def story(V, K, p, opening):
    """A two-head block with first-pass contextual values, and story memory over its distribution. p: coefficients (decimal strings)."""
    V1 = V + 1; G = 64
    ops = "ein eq1 m bb qb values context head2_m head2_bb head2_qb head2_values h1_p h1_mu h1_scl k4_table k4_p k4_mu k4_scl w"
    BLOCK = define("current history post earlier " + ops, [
        s("e", "take", "ein", "current", axis=0),
        call("scores", "address", "current", "history", "eq1", "m", "bb", "qb", label="address1"), call("route_idx route_w", "route", "scores", label="route1"),
        call("scores2", "address", "current", "history", "eq1", "head2_m", "head2_bb", "head2_qb", label="address2"), call("route2_idx route2_w", "route", "scores2", label="route2"),
        call("g1", "project", "post", "h1_p", "h1_mu", "h1_scl", label="project_h1"),
        call("u_att", "weighted_read", "k4_table", "history", "route_idx", "route_w", label="read_roles"), call("g2", "project", "u_att", "k4_p", "k4_mu", "k4_scl", label="project_k4"),
        call("r0", "weighted_read", "ein", "history", "route_idx", "route_w", label="read_embedding"), s("first", "concat", "r0", "g1", "g2"),  # what this occurrence itself read
        call("r1", "weighted_read", "values", "history", "route_idx", "route_w", label="read_values"), s("rows", "take", "earlier", "route_idx", axis=0), s("acc", "contract", "route_w", "rows", spec="i,ij->j"),
        s("ctx", "contract", "acc", "context", spec="i,ij->j"), call("r2", "weighted_read", "head2_values", "history", "route2_idx", "route2_w", label="read_values2"),
        s("r12", "add", "r1", "ctx"), s("r", "add", "r12", "r2"), s("x", "concat", "e", "r", "g1", "g2"), call("logits", "readout", "x", "w")], "logits first")
    # mean over the source words of their rows of a sparse table (row, column, value per entry); zero without sources
    MEAN_ROWS = define("sources row col value", [s("on", "take", "sources", "row", axis=0), s("v", "mul", "on", "value"), s("sum", "group", "v", "col", func="sum", size=V1),
        s("n", "reduce", "sources", func="sum", keep=True), const("one", "1.0"), s("d", "max", "n", "one"), s("mean", "div", "sum", "d")], "mean")
    LOG_COUNT = define("n", [const("one", "1.0"), s("m", "add", "n", "one"), s("l", "map", "m", func="log")], "l")
    CLASS_LSE = define("l class", [s("top", "group", "l", "class", func="max", size=G), s("t", "take", "top", "class", axis=0), s("d", "sub", "l", "t"), s("e", "map", "d", func="exp"),
        s("sum", "group", "e", "class", func="sum", size=G), s("ln", "map", "sum", func="log"), s("total", "add", "top", "ln")], "total")
    REDISTRIBUTE = define("l g class", [s("q", "add", "l", "g"), call("before", "class_total", "l", "class", label="before"), call("after", "class_total", "q", "class", label="after"),
        s("shift", "sub", "before", "after"), s("by", "take", "shift", "class", axis=0), s("out", "add", "q", "by")], "out")
    CORRECT = define("z trigger cache signed within class", [const("b_in", p["in_sentence"]), s("z1", "add", "z", "trigger"), s("z2", "add", "z1", "cache"),
        call("seen", "log_count", "within"), s("rep", "mul", "seen", "b_in"), s("z3", "sub", "z2", "rep"), call("l", "log_softmax", "z3"), call("out", "redistribute", "l", "signed", "class")], "out")
    OPEN = define("l delta", [const("weight", opening), s("d", "mul", "delta", "weight"), s("z", "add", "l", "d"), call("out", "log_softmax", "z")], "out")
    arg = ["@" + o for o in ops.split()]; st = lambda shape, i="zeros": {"dtype": "f64", "shape": shape, "growth": "fixed", "init": i, "reset": "sequence"}
    sent = [s("trigger", "read", region="trigger"), s("cache", "read", region="cache"), s("signed", "read", region="signed")]
    cor = lambda within, o="logp": call(o, "correct", "logits", "trigger", "cache", "signed", within, "@story_classes")
    one = [s("at", "reshape", "token", shape=[1]), const("unit", "1.0"), s("u1", "reshape", "unit", shape=[1]), s("hit", "group", "u1", "at", func="sum", size=V1)]
    return {"regions": {"history": HISTORY, "earlier": {"dtype": "f64", "shape": [128], "growth": "append", "init": "empty", "reset": "sequence"}, "occ_pred": st([K], {"operand": "h1_pi"}), "occ_post": st([K]),
            "within": st([V1]), "counts": st([V1]), "trigger": st([V1]), "cache": st([V1]), "signed": st([V1])},
        "definitions": {"address": address([1, 3, 7], True), "route": softmax_route(), "weighted_read": WEIGHTED_READ, "hmm_filter": HMM_FILTER, "project": PROJECT, "readout": READOUT, "log_softmax": LOG_SOFTMAX,
            "block": BLOCK, "mean_rows": MEAN_ROWS, "log_count": LOG_COUNT, "class_total": CLASS_LSE, "redistribute": REDISTRIBUTE, "correct": CORRECT, "opening": OPEN},
        "entries": {"begin": {"input": None, "returns": ["logits", "logp"], "body": [const("current", V + 1, "i64"), s("history", "read", region="history"), s("post", "read", region="occ_post"), s("earlier", "read", region="earlier"), s("within", "read", region="within"),
                *sent, call("logits first", "block", "current", "history", "post", "earlier", *arg), cor("within")]},
            "step": {"input": {"name": "token", "below": V + 1}, "returns": ["logits", "logp"], "body": [s("history", "read", region="history"), s("earlier", "read", region="earlier"), s("pred", "read", region="occ_pred"),
                call("post next", "hmm_filter", "pred", "token", "@h1_a", "@h1_e"), s("", "write", "next", region="occ_pred"), s("", "write", "post", region="occ_post"),
                s("before", "read", region="within"), *one, s("within", "add", "before", "hit"), s("", "write", "within", region="within"), *sent,
                call("logits first", "block", "token", "history", "post", "earlier", *arg), cor("within"), s("", "append", "first", region="earlier"), s("", "append", "token", region="history")]},
            "sentence_end": {"input": {"name": "token", "below": V + 1, "only": V}, "returns": ["logits", "logp"], "body": [
                s("said", "read", region="within"), s("old", "read", region="counts"), s("counts", "add", "old", "said"), s("", "write", "counts", region="counts"),
                const("one", "1.0"), s("last", "min", "said", "one"), s("known", "min", "counts", "one"), s("content", "sub", "one", "@story_stop"),
                s("named", "mul", "known", "content"), call("near", "mean_rows", "named", "@story_trigger_row", "@story_trigger_indices", "@story_trigger_data", label="trigger_rows"), const("bt", p["trigger"]), s("trigger", "mul", "near", "bt"), s("", "write", "trigger", region="trigger"),
                s("function", "mul", "last", "@story_stop"), call("follow", "mean_rows", "function", "@story_signed_row", "@story_signed_indices", "@story_signed_data", label="signed_rows"), const("b2", p["signed"]), s("signed", "mul", "follow", "b2"), s("", "write", "signed", region="signed"),
                const("bc", p["cache_content"]), const("bs", p["cache_stop"]), s("c1", "mul", "content", "bc"), s("c2", "mul", "@story_stop", "bs"), s("c", "add", "c1", "c2"), call("lc", "log_count", "counts"), s("cache", "mul", "lc", "c"), s("", "write", "cache", region="cache"),
                *[s("", "clear", region=r) for r in ("within", "history", "earlier", "occ_pred", "occ_post")],
                const("current", V + 1, "i64"), s("history", "read", region="history"), s("post", "read", region="occ_post"), s("earlier", "read", region="earlier"), s("within", "read", region="within"),
                call("logits first", "block", "current", "history", "post", "earlier", *arg), cor("within", "l"), call("logp", "opening", "l", "@story_opening")]}},
        "observe": {"logp": "logp", "trigger": "trigger", "cache": "cache", "signed": "signed", **{k: f"block/{k}" for k in "scores route_idx route_w r x logits".split()}}}
