"""QLM-VINDEX-003 stage G: DEL1N's slot stage (3c) as declared statements, from the checkpoint's own data and settings.
Generic operations only, plus write_at (rows of a fixed region at indices, the last named wins). Nothing slot-specific enters the form.
Reference: qlm e955b97 slots/{mod,session,read}.rs, compose/{rules,stage}.rs, sections/slots.rs."""
import hashlib
import numpy as np
from programs import s, call, const, define

def eqi(x, c, out):  # integer equality, 0 or 1: bucket of x - c against (-1, 0) is 0, 1 or 2; b(2 - b)
    return [s(f"{out}_d", "sub", x, c), s(f"{out}_b", "bucket", f"{out}_d", edges=[-1, 0]), const(f"{out}_2", 2, "i64"),
            s(f"{out}_t", "sub", f"{out}_2", f"{out}_b"), s(out, "mul", f"{out}_b", f"{out}_t")]
def posi(x, out):  # 1 where the integer is >= 0
    return [s(out, "bucket", x, edges=[-1])]
def anyi(m, out):  # 1 when an integer 0/1 vector holds a 1, as an integer of shape [1]
    return [s(f"{out}_f", "cast", m, to="f64"), s(f"{out}_s", "select", f"{out}_f", count=1, keep="positive", ties="lowest_index"),
            s(f"{out}_n", "length", f"{out}_s"), s(out, "reshape", f"{out}_n", shape=[1])]

def labelled(span, at1, n, label, out):  # 1 where the next token is the label: the lookahead by a clipped take, the last position masked
    return eqi(at1, n, f"{out}_last") + [s(f"{out}_c", "sub", at1, f"{out}_last")] + eqi(span, label, f"{out}_is") + [
        s(f"{out}_nx", "take", f"{out}_is", f"{out}_c", axis=0), const(f"{out}_1", 1, "i64"), s(f"{out}_nl", "sub", f"{out}_1", f"{out}_last"),
        s(out, "mul", f"{out}_nx", f"{out}_nl")]

def find(keys, key, out):  # rows whose key equals key, ascending (the exact memory's equality scan)
    return [s(f"{out}_d", "sub", keys, key), s(f"{out}_r", "cast", f"{out}_d", to="f64"), s(f"{out}_q", "map", f"{out}_r", func="square"),
            s(f"{out}_e", "reduce", f"{out}_q", func="sum"), const(f"{out}_1", "1.0"), s(f"{out}_o", "min", f"{out}_e", f"{out}_1"),
            s(f"{out}_same", "sub", f"{out}_1", f"{out}_o"), s(out, "select", f"{out}_same", keep="positive", ties="lowest_index")]

def build(man, arrays, h_put, V, C, END):
    sc, rules = man["config"]["slots"], man["config"]["composition"]["slot_rules"]
    rd = sc["read"]
    assert sc["version"] == 1 and sc["vocab"] == V and sc["end"] == END and rd["kind"] == "learned" and rd["context"] == 2
    assert float(rd["beta"]) == 0.0 and sc["consume"] is False and sc["carry"] is True and rules["topic"] is True
    assert rules["label"] is not None and rules["question"] is not None and float(sc["recency"]) > 0 and float(sc["rho"]) > 0
    assert rd["n_classes"] == C
    A = lambda n: arrays(f"slots_{n}")
    slot_of = A("slot_of").astype("<i8"); assert slot_of.max() < C and slot_of.min() >= 0 and len(slot_of) == V
    value, addr = A("value").astype("<i8"), A("addressable").astype("<i8")
    pron = np.zeros(V, "<i8"); pron[rules["pronouns"]] = 1
    ops, src = {}, {}
    def op(name, arr, dtype, origin):
        arr = np.ascontiguousarray(arr.astype("<i8" if dtype == "i64" else "<f8"))
        ops["g." + name] = {"dtype": dtype, "shape": list(arr.shape), "payload": h_put(arr.tobytes())}; src["g." + name] = origin
    op("slot_of", slot_of, "i64", "slots_slot_of (u4 as i64)"); op("value", value, "i64", "slots_value (u1 as i64)")
    op("addr", addr, "i64", "slots_addressable (u1 as i64)"); op("pron", pron, "i64", "composition.slot_rules.pronouns as a 0/1 mask")
    for t in ("n", "hit", "lam"):
        op(f"{t}_keys", A(f"{t}_keys"), "i64", f"slots_{t}_keys"); op(t, A(t), "f64", f"slots_{t}")
    ck, cl, cc = A("class_keys"), A("class").astype("<i8"), A("class_count")
    for i in range(1, len(ck)):  # within one (key, condition) the classes ascend: the native sum's order
        if (ck[i] == ck[i - 1]).all(): assert cl[i] > cl[i - 1]
    op("class_keys", ck, "i64", "slots_class_keys"); op("class", cl, "i64", "slots_class (u4 as i64)"); op("class_count", cc, "f64", "slots_class_count")
    pk, pn, pc = A("post_keys"), A("post_next").astype("<i8"), A("post_count")
    for i in range(1, len(pk)):
        if (pk[i] == pk[i - 1]).all(): assert pn[i] > pn[i - 1]
    assert pn.max() < V
    op("post_keys", pk, "i64", "slots_post_keys"); op("post_next", pn, "i64", "slots_post_next (u4 as i64)"); op("post_count", pc, "f64", "slots_post_count")
    op("minus2", np.array([-1, -1]), "i64", "the context key before the start"); op("minus1", np.array([-1]), "i64", "none"); op("minus3", np.array([-1, -1, -1]), "i64", "scratch: none")
    LABEL, QUESTION, REC, RHO = rules["label"], rules["question"], sc["recency"], sc["rho"]
    a_, b_, post_k = rd["a"], rd["b"], rd["post_k"]
    # the settings are operands, passed to the definitions (stage H): a refit or retune changes data only
    for name, v, origin in (("recency", REC, "config.slots.recency"), ("rho", RHO, "config.slots.rho"), ("a", a_, "config.slots.read.a"),
                            ("b", b_, "config.slots.read.b"), ("post_k", post_k, "config.slots.read.post_k")):
        op(name, np.array(float(v)), "f64", origin)

    defs = {}
    # the keys a span addresses (compose/rules.rs focus), as a 0/1 mask over the vocabulary
    defs["g_focus"] = define("span last has addr pron", [
        s("n", "length", "span"), s("at", "range", "n"), const("one_i", 1, "i64"), s("at1", "add", "at", "one_i"),
        const("label", LABEL, "i64")] + labelled("span", "at1", "n", "label", "lab") + [
        s("nl", "sub", "one_i", "lab"), s("nlf", "cast", "nl", to="f64"),
        s("ai", "take", "addr", "span", axis=0), s("af", "cast", "ai", to="f64"), s("hj", "take", "has", "span", axis=0), s("aj", "max", "af", "hj"),
        s("kc", "mul", "nlf", "aj"), s("keyed0", "group", "kc", "span", func="sum", size=V), const("one", "1.0"), s("keyed", "min", "keyed0", "one"),
        s("pi", "take", "pron", "span", axis=0), s("pf", "cast", "pi", to="f64"), s("na", "sub", "one", "aj"), s("pc0", "mul", "nlf", "na"), s("pc", "mul", "pc0", "pf"),
        s("cnt", "reduce", "pc", func="sum", keep=True), s("cnt1", "min", "cnt", "one")] + posi("last", "hasl") + [
        s("ls", "mul", "last", "hasl"), s("hlf", "cast", "hasl", to="f64"), s("oneh", "group", "hlf", "ls", func="sum", size=V),
        s("pm", "mul", "oneh", "cnt1"), s("f0", "add", "keyed", "pm"), s("focus", "min", "f0", "one")], "focus")
    # what the memory holds (contains) and each held slot's decay within its key
    defs["g_held"] = define("tim rec", [
        s("tf", "cast", "tim", to="f64"), s("t2", "reshape", "tf", shape=[V, C]), s("tmax", "reduce", "t2", func="max", keep=True),
        s("age", "sub", "tmax", "t2"), s("a", "pow", "rec", "age"), const("one", "1.0"), s("pres", "min", "t2", "one"),
        s("hk", "reduce", "pres", func="max"), s("wa", "mul", "a", "pres")], "hk wa")
    # the read's weights (slots/mod.rs weights): first hop, second hop rho·a·a2 (the max over first-hop entries of one value is W1),
    # combined by maximum, the focus keys removed. Excluding the first key from its own second hop changes nothing: every focus key is removed.
    defs["g_weights"] = define("fe wa val rho", [
        s("fe2", "reshape", "fe", shape=[V, 1]), s("w1", "mul", "wa", "fe2"), s("w1f", "reshape", "w1", shape=[V * C]),
        s("g1", "group", "w1f", "val", func="max", size=V), const("zero", "0.0"), s("W1", "max", "g1", "zero"),
        s("bm", "mul", "rho", "W1"), s("bm2", "reshape", "bm", shape=[V, 1]), s("w2", "mul", "bm2", "wa"),
        s("w2f", "reshape", "w2", shape=[V * C]), s("g2", "group", "w2f", "val", func="max", size=V), s("W2", "max", "g2", "zero"),
        s("w", "max", "W1", "W2"), const("one", "1.0"), s("keep", "sub", "one", "fe"), s("W", "mul", "w", "keep")], "W")
    # the learned read (slots/read.rs mix): λ, P(class | key, condition), q = (1 - λ) p + λ p_state, floored at 1e-300
    defs["g_mix"] = define("lp W key cond nk n hk hit lk lam ck cl cc slot_of a b", find("nk", "key", "fn") + find("hk", "key", "fh") + find("lk", "key", "fl") + [
        s("nv", "take", "n", "fn", axis=0), s("nn", "reduce", "nv", func="sum", keep=True), s("hv", "take", "hit", "fh", axis=0), s("hh", "reduce", "hv", func="sum", keep=True),
        s("lv", "take", "lam", "fl", axis=0), s("ll", "reduce", "lv", func="sum", keep=True), s("lc", "length", "fl"), s("lc1", "reshape", "lc", shape=[1]), s("haslam", "cast", "lc1", to="f64"),
        s("ha", "add", "hh", "a"), s("na", "add", "nn", "a"), s("nab", "add", "na", "b"), s("rate", "div", "ha", "nab"),
        const("one", "1.0"), s("nol", "sub", "one", "haslam"), s("l1", "mul", "haslam", "ll"), s("l2", "mul", "nol", "rate"), s("lmb", "add", "l1", "l2"),
        s("k3", "concat", "key", "cond"), const("mi", -1, "i64"), s("mi1", "reshape", "mi", shape=[1]), s("k0", "concat", "key", "mi1")]
        + find("ck", "k3", "fc1") + find("ck", "k0", "fc0") + [
        s("c1n", "length", "fc1"), s("c1r", "reshape", "c1n", shape=[1]), s("c1f", "cast", "c1r", to="f64"), s("use1", "min", "c1f", "one"),
        # rows of the condition's group if it has any, else of the condition-free group: two lists, one of them emptied by a zero-length take
        s("cv1", "take", "cc", "fc1", axis=0), s("cl1", "take", "cl", "fc1", axis=0), s("cv0", "take", "cc", "fc0", axis=0), s("cl0", "take", "cl", "fc0", axis=0),
        s("t1", "reduce", "cv1", func="sum", keep=True), s("t0", "reduce", "cv0", func="sum", keep=True), s("nouse", "sub", "one", "use1"),
        s("tt1", "mul", "use1", "t1"), s("tt0", "mul", "nouse", "t0"), s("tot", "add", "tt1", "tt0"),
        s("v1", "group", "cv1", "cl1", func="sum", size=C), s("v0", "group", "cv0", "cl0", func="sum", size=C),
        s("vv1", "mul", "use1", "v1"), s("vv0", "mul", "nouse", "v0"), s("cvec", "add", "vv1", "vv0"),
        s("cv", "take", "cvec", "slot_of", axis=0), const("inv", repr(1.0 / C)), s("ci", "add", "cv", "inv"), s("t1p", "add", "tot", "one"),
        s("frac", "div", "ci", "t1p"), s("ps", "mul", "W", "frac"), s("ssum", "reduce", "ps", func="sum", keep=True),
        s("sel", "select", "W", count=1, keep="positive", ties="lowest_index"), s("an", "length", "sel"), s("ar", "reshape", "an", shape=[1]), s("act", "cast", "ar", to="f64"),
        s("noact", "sub", "one", "act"), s("ssafe", "add", "ssum", "noact"), s("qd", "div", "ps", "ssafe"), s("q", "mul", "lmb", "qd"),
        s("el", "map", "lp", func="exp"), s("oml", "sub", "one", "lmb"), s("pb", "mul", "oml", "el"), s("p", "add", "pb", "q"),
        const("fl3", "1e-300"), s("pf", "max", "p", "fl3"), s("out", "map", "pf", func="log"),
        s("o1", "mul", "act", "out"), s("o2", "mul", "noact", "lp"), s("mixed", "add", "o1", "o2")], "mixed")
    # after a value read from the memory (slots/read.rs post): μ = N / (N + post_k) · (max / N)²
    defs["g_post"] = define("x rkf rkey pk pn pc post_k", find("pk", "rkey", "fp") + [
        s("cv", "take", "pc", "fp", axis=0), s("nx", "take", "pn", "fp", axis=0), s("N", "reduce", "cv", func="sum", keep=True), s("mx0", "reduce", "cv", func="max", keep=True),
        s("hn", "length", "fp"), s("hr", "reshape", "hn", shape=[1]), s("hf", "cast", "hr", to="f64"), const("one", "1.0"), s("hp", "min", "hf", "one"),
        s("ap", "mul", "rkf", "hp"), s("nhp", "sub", "one", "hp"), s("Ns", "add", "N", "nhp"), const("zero", "0.0"), s("mx", "max", "mx0", "zero"),
        s("pmax", "div", "mx", "Ns"), s("den", "add", "Ns", "post_k"), s("r", "div", "Ns", "den"), s("p2", "mul", "pmax", "pmax"), s("mu", "mul", "r", "p2"),
        s("cnt", "group", "cv", "nx", func="sum", size=V), s("mc", "mul", "mu", "cnt"), s("add_", "div", "mc", "Ns"),
        s("ex", "map", "x", func="exp"), s("omu", "sub", "one", "mu"), s("pb", "mul", "omu", "ex"), s("p", "add", "pb", "add_"),
        const("fl3", "1e-300"), s("pf", "max", "p", "fl3"), s("post", "map", "pf", func="log"),
        s("o1", "mul", "ap", "post"), s("nap", "sub", "one", "ap"), s("o2", "mul", "nap", "x"), s("y", "add", "o1", "o2")], "y")

    regions = {
        "g_val": {"dtype": "i64", "shape": [V * C], "growth": "fixed", "init": "zeros", "reset": "sequence"},
        "g_tim": {"dtype": "i64", "shape": [V * C], "growth": "fixed", "init": "zeros", "reset": "sequence"},
        "g_clock": {"dtype": "i64", "shape": [1], "growth": "fixed", "init": "zeros", "reset": "sequence"},
        "g_span": {"dtype": "i64", "shape": [], "growth": "append", "init": "empty", "reset": "sequence"},
        "g_recent": {"dtype": "i64", "shape": [2], "growth": "fixed", "init": {"operand": "g.minus2"}, "reset": "sequence"},
        "g_rkey": {"dtype": "i64", "shape": [2], "growth": "fixed", "init": {"operand": "g.minus2"}, "reset": "sequence"},
        "g_rkf": {"dtype": "f64", "shape": [1], "growth": "fixed", "init": "zeros", "reset": "sequence"},
        "g_last": {"dtype": "i64", "shape": [1], "growth": "fixed", "init": {"operand": "g.minus1"}, "reset": "sequence"},
        "g_cond": {"dtype": "i64", "shape": [1], "growth": "fixed", "init": {"operand": "g.minus1"}, "reset": "sequence"},
        "g_carry": {"dtype": "f64", "shape": [V], "growth": "fixed", "init": "zeros", "reset": "sequence"},
        "g_tmp": {"dtype": "i64", "shape": [3], "growth": "fixed", "init": {"operand": "g.minus3"}, "reset": "sequence"},
        "g_w": {"dtype": "f64", "shape": [V], "growth": "fixed", "init": "zeros", "reset": "sequence"},
    }

    def push(end, controls):
        """SlotSession::push and, for the end token, SlotStage's commit (compose/stage.rs)."""
        b = [s("g_tok", "reshape", "token", shape=[1]), s("g_wprev", "read", region="g_w"), s("g_wt", "take", "g_wprev", "g_tok", axis=0),
             s("g_hs", "select", "g_wt", keep="positive", ties="lowest_index"), s("g_hn", "length", "g_hs"), s("g_hr", "reshape", "g_hn", shape=[1]),
             s("g_hit", "cast", "g_hr", to="f64"), s("", "write", "g_hit", region="g_rkf"),
             s("g_rec", "read", region="g_recent"), s("", "write", "g_rec", region="g_rkey"),
             const("g_i1", 1, "i64"), s("g_i1v", "reshape", "g_i1", shape=[1]), s("g_r1", "take", "g_rec", "g_i1v", axis=0), s("g_rnew", "concat", "g_r1", "g_tok"),
             s("", "write", "g_rnew", region="g_recent")]
        if not end:
            return b + [s("", "append", "token", region="g_span")]
        S = "g_S"
        b += [s(S, "read", region="g_span"), s("g_L", "read", region="g_last"), s("g_clk", "read", region="g_clock"), s("g_tim0", "read", region="g_tim"),
              call("g_hk0 g_wa0", "g_held", "g_tim0", "@g.recency", label="g_held_commit"),
              call("g_carry_new", "g_focus", S, "g_L", "g_hk0", "@g.addr", "@g.pron", label="g_focus_carry"), s("", "write", "g_carry_new", region="g_carry"),
              s("g_n", "length", S), s("g_at", "range", "g_n"), s("g_at1", "add", "g_at", "g_i1"), const("g_m1", -1, "i64"), s("g_m1v", "reshape", "g_m1", shape=[1]),
              const("g_label", LABEL, "i64"), const("g_quest", QUESTION, "i64")]
        b += labelled(S, "g_at1", "g_n", "g_label", "g_labn") + [s("g_nl", "sub", "g_i1", "g_labn")] + eqi(S, "g_label", "g_isl") + eqi(S, "g_quest", "g_isq") + anyi("g_isq", "g_qf")
        b += [s("g_nr", "reshape", "g_n", shape=[1]), s("g_nm1", "sub", "g_nr", "g_i1v")] + posi("g_nm1", "g_ne") + [
              s("g_nq", "sub", "g_i1", "g_qf"), s("g_writes", "mul", "g_ne", "g_nq"),
              # p: the first position after the last label (0 if none); the token there, the first candidate below and the first token, each or -1,
              # through the scratch region (cleared to -1, then write_at of the 0 or 1 selected tokens)
              s("g_islf", "cast", "g_isl", to="f64"), s("g_at1f", "cast", "g_at1", to="f64"), s("g_lsc", "mul", "g_islf", "g_at1f"),
              s("g_L1", "reduce", "g_lsc", func="max", keep=True), s("g_dp", "sub", "g_at1f", "g_L1"), const("g_zf", "0.0"), const("g_onef", "1.0"),
              s("g_dp0", "max", "g_dp", "g_zf"), s("g_after", "min", "g_dp0", "g_onef"),
              s("g_selp", "select", "g_after", count=1, keep="positive", ties="lowest_index"), const("g_z", 0, "i64"), s("g_zv", "reshape", "g_z", shape=[1]),
              s("", "clear", region="g_tmp"), s("g_wpv", "take", S, "g_selp", axis=0), s("g_r0", "mul", "g_selp", "g_z"),
              s("", "write_at", "g_r0", "g_wpv", region="g_tmp", conflict="refuse"),
              s("g_atf", "cast", "g_at", to="f64"), s("g_atm", "min", "g_atf", "g_onef"), s("g_first", "sub", "g_onef", "g_atm"),
              s("g_sel0", "select", "g_first", count=1, keep="positive", ties="lowest_index"), s("g_s0v", "take", S, "g_sel0", axis=0),
              const("g_two", 2, "i64"), s("g_r2a", "mul", "g_sel0", "g_z"), s("g_r2", "add", "g_r2a", "g_two"),
              s("", "write_at", "g_r2", "g_s0v", region="g_tmp", conflict="refuse")]
        b += [s("g_tmpa", "read", region="g_tmp"), s("g_wp", "take", "g_tmpa", "g_zv", axis=0)] + posi("g_wp", "g_vp") + [s("g_wps", "mul", "g_wp", "g_vp"),
              s("g_prw0", "take", "@g.pron", "g_wps", axis=0), s("g_prw", "mul", "g_prw0", "g_vp"), s("g_vlw0", "take", "@g.value", "g_wps", axis=0),
              s("g_vlw", "mul", "g_vlw0", "g_vp")] + posi("g_L", "g_hasl") + [
              s("g_tA", "mul", "g_prw", "g_hasl"), s("g_ntA", "sub", "g_i1", "g_tA"), s("g_tB", "mul", "g_ntA", "g_vlw"),
              # otherwise the first unlabelled entity, or pronoun (giving last)
              s("g_aS", "take", "@g.addr", S, axis=0), s("g_pS", "take", "@g.pron", S, axis=0), s("g_pl", "mul", "g_pS", "g_hasl"),
              s("g_or1", "add", "g_aS", "g_pl"), s("g_or2", "mul", "g_aS", "g_pl"), s("g_or", "sub", "g_or1", "g_or2"), s("g_cand", "mul", "g_nl", "g_or"),
              s("g_candf", "cast", "g_cand", to="f64"), s("g_jf", "select", "g_candf", count=1, keep="positive", ties="lowest_index"),
              s("g_sfv", "take", S, "g_jf", axis=0), s("g_rw1a", "mul", "g_jf", "g_z"), s("g_rw1", "add", "g_rw1a", "g_i1"),
              s("", "write_at", "g_rw1", "g_sfv", region="g_tmp", conflict="refuse"), s("g_tmpb", "read", region="g_tmp"),
              s("g_sf", "take", "g_tmpb", "g_i1v", axis=0)] + posi("g_sf", "g_found") + [
              s("g_sfs", "mul", "g_sf", "g_found"), s("g_af0", "take", "@g.addr", "g_sfs", axis=0), s("g_af", "mul", "g_af0", "g_found"),
              s("g_c1", "mul", "g_af", "g_sf"), s("g_naf", "sub", "g_i1", "g_af"), s("g_c2", "mul", "g_naf", "g_L"), s("g_fsub", "add", "g_c1", "g_c2"),
              s("g_ntB", "sub", "g_i1", "g_tB"), s("g_nAB", "mul", "g_ntA", "g_ntB"), s("g_tC", "mul", "g_nAB", "g_found"), s("g_nf", "sub", "g_i1", "g_found"), s("g_tN", "mul", "g_nAB", "g_nf"),
              s("g_s1", "mul", "g_tA", "g_L"), s("g_s2", "mul", "g_tB", "g_wp"), s("g_s3", "mul", "g_tC", "g_fsub"), s("g_s4", "mul", "g_tN", "g_m1v"),
              s("g_s12", "add", "g_s1", "g_s2"), s("g_s34", "add", "g_s3", "g_s4"), s("g_subj", "add", "g_s12", "g_s34")] + posi("g_subj", "g_hsub") + [
              s("g_do", "mul", "g_writes", "g_hsub"), s("g_clk2", "add", "g_clk", "g_do"), s("", "write", "g_clk2", region="g_clock"),
              # forward writes: the span's values other than the subject, into subject × slot_of[value], in span order (the last wins)
              s("g_vS", "take", "@g.value", S, axis=0)] + eqi(S, "g_subj", "g_eqs") + [s("g_nes", "sub", "g_i1", "g_eqs"), s("g_fm0", "mul", "g_vS", "g_nes"),
              s("g_fm", "mul", "g_fm0", "g_do"), s("g_fmf", "cast", "g_fm", to="f64"), s("g_rows", "select", "g_fmf", keep="positive", ties="lowest_index"),
              s("g_fw", "take", S, "g_rows", axis=0), s("g_fcl", "take", "@g.slot_of", "g_fw", axis=0), s("g_subs", "mul", "g_subj", "g_hsub"),
              const("g_C", C, "i64"), s("g_base", "mul", "g_subs", "g_C"), s("g_cells", "add", "g_base", "g_fcl"), s("g_z0", "mul", "g_fw", "g_z"),
              s("g_ft", "add", "g_z0", "g_clk2"),
              s("", "write_at", "g_cells", "g_fw", region="g_val", conflict=controls.get("conflict", "last")),
              s("", "write_at", "g_cells", "g_ft", region="g_tim", conflict=controls.get("conflict", "last"))]
        if not controls.get("no_reverse"):
            # reverse links: each addressable value gets the subject in slot_of[subject]
            b += [s("g_aw", "take", "@g.addr", S, axis=0), s("g_lm", "mul", "g_fm", "g_aw"), s("g_lmf", "cast", "g_lm", to="f64"),
                  s("g_rows2", "select", "g_lmf", keep="positive", ties="lowest_index"), s("g_o", "take", S, "g_rows2", axis=0),
                  s("g_csub", "take", "@g.slot_of", "g_subs", axis=0), s("g_ob", "mul", "g_o", "g_C"), s("g_cells2", "add", "g_ob", "g_csub"),
                  s("g_oz", "mul", "g_o", "g_z"), s("g_ov", "add", "g_oz", "g_subs"), s("g_ot", "add", "g_oz", "g_clk2"),
                  s("", "write_at", "g_cells2", "g_ov", region="g_val", conflict="last"), s("", "write_at", "g_cells2", "g_ot", region="g_tim", conflict="last")]
        b += [s("g_l1", "mul", "g_do", "g_subj"), s("g_nd", "sub", "g_i1", "g_do"), s("g_l2", "mul", "g_nd", "g_L"), s("g_Lnew", "add", "g_l1", "g_l2"),
              s("", "write", "g_Lnew", region="g_last"),
              # the condition for the next span: a question's token after its last label (its first token when it ends with the label)
              const("g_twoi", 2, "i64"), s("g_twov", "reshape", "g_twoi", shape=[1]), s("g_f0", "take", "g_tmpb", "g_twov", axis=0), s("g_cw1", "mul", "g_vp", "g_wp"), s("g_nvp", "sub", "g_i1", "g_vp"), s("g_cw2", "mul", "g_nvp", "g_f0"),
              s("g_ctok", "add", "g_cw1", "g_cw2"), s("g_cq1", "mul", "g_qf", "g_ctok"), s("g_nqf", "sub", "g_i1", "g_qf"), s("g_cq2", "mul", "g_nqf", "g_m1v"),
              s("g_cnew", "add", "g_cq1", "g_cq2"), s("", "write", "g_cnew", region="g_cond"), s("", "clear", region="g_span")]
        return b

    def apply(lp, controls):
        """SlotStage::apply: the read over the current state, mixed with the distribution below it."""
        cond = "g_condr"
        b = [s("g_span2", "read", region="g_span"), s("g_last2", "read", region="g_last"), s("g_tim2", "read", region="g_tim"), s("g_val2", "read", region="g_val"),
             call("g_hk g_wa", "g_held", "g_tim2", "@g.recency"), call("g_fc", "g_focus", "g_span2", "g_last2", "g_hk", "@g.addr", "@g.pron"),
             s("g_fs", "reduce", "g_fc", func="sum", keep=True), const("g_one", "1.0"), s("g_ne2", "min", "g_fs", "g_one"), s("g_carry2", "read", region="g_carry"),
             s("g_nne", "sub", "g_one", "g_ne2"), s("g_cpart", "mul", "g_nne", "g_carry2"), s("g_fe", "add", "g_fc", "g_cpart")]
        b += [call("g_W", "g_weights", "g_fe", "g_wa", "g_val2", "@g.rho")]  # the no_hop control sets the operand g.rho to 0, see compose_exact.py
        b += [s("", "write", "g_W", region="g_w"), s("g_key", "read", region="g_recent"), s(cond, "read", region="g_cond")]
        if controls.get("no_cond"):
            cond = "@g.minus1"
        b += [call("g_mixed", "g_mix", lp, "g_W", "g_key", cond, "@g.n_keys", "@g.n", "@g.hit_keys", "@g.hit", "@g.lam_keys", "@g.lam",
                   "@g.class_keys", "@g.class", "@g.class_count", "@g.slot_of", "@g.a", "@g.b"),
              s("g_rkf2", "read", region="g_rkf"), s("g_rkey2", "read", region="g_rkey"),
              call("g_out", "g_post", "g_mixed", "g_rkf2", "g_rkey2", "@g.post_keys", "@g.post_next", "@g.post_count", "@g.post_k")]
        return b

    return defs, regions, ops, src, push, apply
