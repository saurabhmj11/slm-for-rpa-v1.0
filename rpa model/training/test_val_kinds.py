"""The stratified per-kind validation set (render_dataset.pick_val -> val_kinds.jsonl, kind_eval.py), its use as SFT
validation (sft_setup.tasks_block) and the lower gold dropout of new renders.
    python test_val_kinds.py     (or pytest)"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ooa_format as F        # noqa: E402
import render_dataset as RD   # noqa: E402
import kind_eval as KE        # noqa: E402
import sft_setup as T         # noqa: E402

CATALOG = os.path.join(HERE, "../data/catalog/catalog.jsonl")
EXTRA = os.path.join(HERE, "../data/extra_sft")
_CACHE = {}


def _norm(t):
    return " ".join(str(t).lower().split())


def _rendered(per_kind=4):
    """A render of a slice of the shipped extra files (+ a chat file with replies and a flow), cached per per_kind."""
    if per_kind in _CACHE:
        return _CACHE[per_kind]
    d = tempfile.mkdtemp()
    src, out = os.path.join(d, "src"), os.path.join(d, "out")
    os.makedirs(src)
    extra = []
    for name, n in (("decomposition_train.jsonl", 400), ("session_train.jsonl", 300), ("wording_train.jsonl", 400)):
        lines = open(os.path.join(EXTRA, name), encoding="utf-8").read().splitlines()
        lines = lines[::max(1, len(lines) // n)][:n]
        p = os.path.join(d, name)
        open(p, "w", encoding="utf-8").write("\n".join(lines) + "\n")
        extra.append(p)
    with open(os.path.join(src, "chat_train.jsonl"), "w", encoding="utf-8") as f:
        for i in range(60):
            f.write(json.dumps({"messages": [{"role": "user", "content": f"what can you do for me number {i}?"},
                                             {"role": "assistant", "content": f"I build automations ({i})."}]}) + "\n")
    keep, RD.VAL_MIN_ROWS = RD.VAL_MIN_ROWS, 20          # a slice of the files: smaller kinds than a real render
    try:
        rep = RD.render(src, out, CATALOG, seed=7, extra=extra, log=lambda *a: None, guard=None,
                        think=["session_train.jsonl"], val_per_kind=per_kind, gold_dropout=F.GOLD_DROPOUT)
    finally:
        RD.VAL_MIN_ROWS = keep
    _CACHE[per_kind] = (d, out, rep)
    return _CACHE[per_kind]


def test_new_renders_use_the_lower_gold_dropout():
    assert F.GOLD_DROPOUT == 0.2 and F.GOLD_DROPOUT_V1 == 0.5 and set(F.GOLD_DROPOUTS_OK) == {0.2, 0.5}
    src = open(os.path.join(HERE, "render_dataset.py"), encoding="utf-8").read()
    assert '"--gold-dropout", type=float, default=F.GOLD_DROPOUT' in src           # the command line's default
    assert '"--val-per-kind", type=int, default=VAL_PER_KIND' in src and RD.VAL_PER_KIND > 0


def test_val_set_covers_every_kind_and_is_never_trained_on():
    _, out, rep = _rendered()
    vk = rep["val_kinds"]
    assert vk["file"] == KE.VAL_FILE
    for kind in ("rewrite", "clarify", "part", "step_builder", "think", "reply"):
        assert vk["per_kind"][kind] >= 1 and vk["rows"].get(kind, 0) >= 1, (kind, vk)
    val = [json.loads(l) for l in open(os.path.join(out, KE.VAL_FILE), encoding="utf-8")]
    assert all(r["ooa_val"]["kind"] in KE.KINDS and r["messages"][-1]["role"] == "assistant" for r in val)
    assert len(val) == sum(vk["rows"].values())
    vreq = {_norm(F.split_user(KE.prompt_of(r))[0]) for r in val}
    vans = {KE.gold_of(r) for r in val}
    for name in os.listdir(out):
        if not name.endswith("_train.jsonl"):
            continue
        for l in open(os.path.join(out, name), encoding="utf-8"):
            r = json.loads(l)
            u = next(m for m in r["messages"] if m["role"] == "user")["content"]
            assert _norm(F.split_user(u)[0]) not in vreq, (name, u[:80])
            ans = r["messages"][-1]["content"]
            fl = F.flow_object(F.parse_answer(ans).get("flow_text") or "") if ans in vans else None
            if fl is not None:                # only a short flow (< VAL_SAME_FLOW_MIN actions) may repeat (or a question)
                assert len(F.actions_of(fl)) < RD.VAL_SAME_FLOW_MIN, ans[:80]
    ex = {_norm(json.loads(l)["request"]) for l in open(os.path.join(out, "examples.jsonl"), encoding="utf-8")}
    assert not vreq & ex                                          # never shown as a similar example either
    think = [r for r in val if r["ooa_val"]["kind"] == "think"]
    assert all(F.parse_answer(KE.gold_of(r)).get("think") for r in think)


def test_val_set_is_small_and_reproducible():
    d, out, rep = _rendered()
    assert all(v <= 4 for v in rep["val_kinds"]["per_kind"].values())
    # at most VAL_MAX_SHARE of a kind: the 60 chat rows give at most 6; a kind under VAL_MIN_ROWS gives none
    assert rep["val_kinds"]["per_kind"]["reply"] <= 60 * RD.VAL_MAX_SHARE
    assert rep["val_kinds"]["per_kind"]["fix"] == 0 and RD.VAL_MIN_ROWS == 50
    again = os.path.join(d, "again")
    keep, RD.VAL_MIN_ROWS = RD.VAL_MIN_ROWS, 20
    RD.render(os.path.join(d, "src"), again, CATALOG, seed=7, log=lambda *a: None, guard=None,
              extra=[os.path.join(d, n) for n in ("decomposition_train.jsonl", "session_train.jsonl",
                                                    "wording_train.jsonl")],
              think=["session_train.jsonl"], val_per_kind=4, gold_dropout=F.GOLD_DROPOUT)
    RD.VAL_MIN_ROWS = keep
    assert open(os.path.join(out, KE.VAL_FILE)).read() == open(os.path.join(again, KE.VAL_FILE)).read()


def test_no_val_set_when_off():
    d, _, _ = _rendered()
    out = os.path.join(d, "off")
    os.makedirs(out)
    open(os.path.join(out, KE.VAL_FILE), "w").write("{}\n")          # an older render's set is not left behind
    rep = RD.render(os.path.join(d, "src"), out, CATALOG, seed=7, log=lambda *a: None, guard=None, val_per_kind=0)
    assert "val_kinds" not in rep and not os.path.exists(os.path.join(out, KE.VAL_FILE))
    assert rep["files"]["chat_train.jsonl"]["rows"] == 60


def test_kind_eval_scores_per_kind():
    _, out, _ = _rendered()
    rows = KE.load(os.path.join(out, KE.VAL_FILE), 2)
    assert rows and all(sum(1 for x in rows if x["ooa_val"]["kind"] == k) <= 2 for k in KE.KINDS)
    gold = iter([KE.gold_of(r) for r in rows])
    res, summ = KE.run(rows, lambda p: next(gold), log=lambda *a: None)
    assert summ["all"]["n"] == len(rows) == summ["all"]["kind_ok"] == summ["all"]["form_ok"]
    assert summ["all"]["exact"] == summ["all"]["flow_rows"]
    res2, summ2 = KE.run(rows, lambda p: "I cannot help with that.", log=lambda *a: None)
    flows = [r for r in res2 if r["gold"] == "flow"]
    assert flows and all(not r["kind_ok"] and r["exact"] is False for r in flows)
    assert "think" in KE.report_text(summ) and "all" in KE.report_text(summ)
    sysrow = {"messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "U"},
                           {"role": "assistant", "content": "A"}]}
    assert KE.prompt_of(sysrow) == "S\n\nU"


def test_sft_validation_reads_the_kinds_set_only_when_the_data_has_it():
    block = T.tasks_block("/d/sft_render", {"v5_train.jsonl": 2.0})
    assert "'/d/sft_render/val.jsonl'" in block and "'/d/sft_render/val_kinds.jsonl'" in block
    assert "_os.path.exists('/d/sft_render/val_kinds.jsonl')" in block
    ns = {"OOADialogues": lambda p, **k: ("D", p), "TaskMixture": lambda ts: ts, "SmolTalk": None,
          "print0": lambda *a: None}
    d = tempfile.mkdtemp()
    try:
        exec(T.tasks_block(d, {}), ns)                              # data rendered before it: val.jsonl only
        assert ns["val_dataset"] == [("D", d + "/val.jsonl")]
        open(os.path.join(d, KE.VAL_FILE), "w").write("")
        exec(T.tasks_block(d, {}), ns)
        assert ns["val_dataset"] == [("D", d + "/val.jsonl"), ("D", d + "/val_kinds.jsonl")]
    finally:
        shutil.rmtree(d)
    assert "val_kinds.jsonl" in T.SKIP                              # never a training file


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except Exception as e:  # noqa: BLE001
                fails += 1
                import traceback
                traceback.print_exc()
                print("FAIL", name, type(e).__name__, e)
    for d, _, _ in _CACHE.values():
        shutil.rmtree(d, ignore_errors=True)
    print("ALL PASS" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)
