"""rl_setup with reward_v4 (notes/ROUND_4_PLAN.md E6): the "v4" hook is opt-in (a gold without the stamp keeps the
old reward), duplicate runs start at 2 actions, the join of the old reward is one-to-one and in part order, keep-best
by the held-out mean R (never join, never bpb), and the patched chat_rl's KL and group-std options (off by default).
No torch needed (the patched script is only compiled).

    python test_rl_setup_v4.py [PLATFORM_REPO] [NANOCHAT_DIR]     (or python -m pytest -q test_rl_setup_v4.py)
PLATFORM_REPO (or env OOA_PLATFORM / OOA_SCHEMA): the flow schema for the tests that compare with the old reward
(skipped without it). NANOCHAT_DIR (or env NANOCHAT_DIR): the pinned nanochat; the patch is checked against it."""
import ast
import copy
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rl_setup as T      # noqa: E402
import ooa_format as F    # noqa: E402
import reward_v4 as V     # noqa: E402

CATALOG = os.path.join(HERE, "../data/catalog/catalog.jsonl")
_args = [a for a in sys.argv[1:] if os.path.isdir(a)]
REPO = next((a for a in _args if os.path.isfile(os.path.join(a, "contracts/flow-schema/flow.v1.json"))),
            os.environ.get("OOA_PLATFORM"))
SCHEMA = os.environ.get("OOA_SCHEMA") or (os.path.join(REPO, "contracts/flow-schema/flow.v1.json") if REPO else None)
NANOCHAT = next((a for a in _args if os.path.isfile(os.path.join(a, "scripts/chat_rl.py"))), None) \
    or os.environ.get("NANOCHAT_DIR")
HAVE_SCHEMA = bool(SCHEMA and os.path.isfile(SCHEMA))


def _setup():
    if HAVE_SCHEMA:
        return T.configure(CATALOG, SCHEMA)
    cat = {}                         # the v4 path needs only the catalog (the old reward's checker needs the schema)
    for line in open(CATALOG, encoding="utf-8"):
        if line.strip():
            e = json.loads(line)
            cat[e["id"]] = e
    T._CAT, T._CAT_PATH, T._V4 = cat, CATALOG, None
    return cat


CAT = _setup()


def _skip(why):
    if "pytest" in sys.modules:              # under pytest: a clean skip; as a script: a note, the test returns
        sys.modules["pytest"].skip(why)
    print("  skipped:", why)
    return True


def st(i, action, args=None, out=None, **kw):
    s = {"id": f"s{i}", "action": action, "args": args or {}}
    if out:
        s["out"] = out
    s.update(kw)
    return s


# two jobs joined by a glue edge: list the PDFs and copy each to a backup folder; write the list, zip and mail it
FLOW = {"kind": "TaskBot", "id": "backup", "name": "Backup", "description": "Backup",
        "variables": [{"name": "in_folder", "type": "String", "direction": "input", "required": True},
                      {"name": "files", "type": "List", "direction": "local"},
                      {"name": "f", "type": "Any", "direction": "local"},
                      {"name": "zip_path", "type": "String", "direction": "local"}],
        "steps": [st(1, "ooa.file/list", {"folder": "$in_folder", "pattern": "*.pdf"}, {"files": "files"}),
                  st(2, "core/loop", {"iterator": "list", "over": "$files", "as": "f"},
                     children=[st(3, "ooa.file/copy", {"source": "$f", "target": "D:\\backup"})]),
                  st(4, "ooa.file/write_text", {"path": "D:\\out\\list.txt", "text": "$files"}),
                  st(5, "ooa.file/zip", {"source": "D:\\backup", "target": "D:\\out\\backup.zip"}, {"path": "zip_path"}),
                  st(6, "ooa.email/send", {"to": "boss@example.com", "subject": "Backup ready", "body": "$zip_path"})]}
REQUEST = ("Copy the PDF files of my in folder to D:\\backup and write their list to D:\\out\\list.txt, "
           "then zip D:\\backup to D:\\out\\backup.zip and mail it to boss@example.com")
PARTS = [["ooa.file/list", "ooa.file/copy"], ["ooa.file/write_text", "ooa.file/zip", "ooa.email/send"]]
REC = {"kind": "flow", "request": REQUEST, "flow": FLOW, "source": "wired:x",
       "gold": {"parts": PARTS, "glue_edges": [{"from": "s1", "to": "s4"}]}}


def answer(flow):
    return F.render_flow_answer(flow, CAT, F.ANSWER_COMPACT)


def v4_gold():
    g, ans = T.gold_of(REC, CAT, v4=True)
    assert g is not None
    return g, ans


def test_v4_gold_keeps_what_reward_v4_reads():
    g, ans = v4_gold()
    assert g["reward"] == "v4" and g["flow"]["steps"] and g["parts"] == PARTS and g["glue_edges"]
    plain, ans2 = T.gold_of(REC, CAT)                   # not asked for: the gold of before, no flow, no stamp
    assert "flow" not in plain and "reward" not in plain and "glue_edges" not in plain and ans2 == ans
    q, _ = T.gold_of({"kind": "clarify", "request": "automate my invoices", "question": "Which folder holds them?",
                      "missing": ["folder"]}, CAT, v4=True)
    assert q["kind"] == "question" and q["question"] == "Which folder holds them?" and q["reward"] == "v4"


def test_v4_hook_scores_the_gold_and_fills_the_watch_fields():
    g, ans = v4_gold()
    r = T.reward(g, ans, True, g["tokens"])
    assert r["reward"] == "v4" and r["total"] >= 0.95 and r["solved"] and r["valid"], r
    assert r["join"] == 1.0 and r["actions"] == r["gold_actions"] == 5 and r["miss_first"] == r["miss_second"] == 0
    assert r["label"] == "ok" and r["depth"] == 2
    # a dropped second job: the miss sits in the second half, the label names it
    half = copy.deepcopy(FLOW)
    half["steps"] = half["steps"][:3]
    h = T.reward(g, answer(half), True, g["tokens"])
    assert h["total"] < r["total"] - 0.25 and not h["solved"] and h["miss_second"] > h["miss_first"], h
    assert h["label"] == "drop_job" and h["join"] < 0.5
    # a reply or an unreadable answer is a wrong answer, never a crash
    assert T.reward(g, "Sure, I can help.", True, 5)["total"] == 0.0
    assert T.reward(g, "Plan:\n1. x\nFlow:\n{not json", False, 900)["total"] <= 0.45


def test_v4_is_opt_in():
    g, ans = v4_gold()
    old_gold = {k: v for k, v in g.items() if k != "reward"}
    assert T.reward(g, ans, True, g["tokens"]).get("reward") == "v4"
    if not HAVE_SCHEMA and _skip("no flow schema: the old reward's checker is not configured"):
        return
    old = T.reward(old_gold, ans, True, g["tokens"])
    assert "reward" not in old and "precision" in old and "coverage" in old        # the round 3 reward's breakdown
    # a padded answer: the old reward forgives the extra steps far more than v4
    pad = copy.deepcopy(FLOW)
    pad["steps"] += [st(7, "ooa.file/copy", {"source": "D:\\out\\list.txt", "target": "D:\\x"}),
                     st(8, "ooa.file/copy", {"source": "D:\\out\\list.txt", "target": "D:\\y"}),
                     st(9, "ooa.file/copy", {"source": "D:\\out\\list.txt", "target": "D:\\z"})]
    o = T.reward(old_gold, answer(pad), True, g["tokens"])["total"]
    n = T.reward(g, answer(pad), True, g["tokens"])["total"]
    assert n < o, (n, o)


def test_dup_min_run_two_for_v4():
    assert T.DUP_MIN_RUN == 3 and T.DUP_MIN_RUN_V4 == 2 == V.DUP_MIN_RUN
    g, ans = v4_gold()
    T._reward_v4()                                       # the hook checks reward_v4 uses the same run length
    dup = copy.deepcopy(FLOW)                            # zip + send written twice: a run of 2
    dup["steps"] += [st(7, "ooa.file/zip", {"source": "D:\\backup", "target": "D:\\out\\backup.zip"}, {"path": "zip_path"}),
                     st(8, "ooa.email/send", {"to": "boss@example.com", "subject": "Backup ready", "body": "$zip_path"})]
    r = T.reward(g, answer(dup), True, g["tokens"])
    assert r["duplicates"] >= 2 and r["total"] <= T.reward(g, ans, True, g["tokens"])["total"] - 0.3, r
    assert T.duplicate_actions(list("abxab"), list("ab")) == 0                 # the old reward: runs of 3 only


def test_join_recall_one_to_one_and_in_order():
    parts = [["a", "b"], ["x", "y"]]
    assert T.join_recall(["a", "b", "x", "y"], parts) == 1.0
    assert T.join_recall(["x", "y", "a", "b"], parts) == 0.0         # swapped jobs: one alignment keeps one job
    assert T.join_recall(["x", "y", "a", "b"], parts, one_to_one=False) == 1.0          # the pushed join
    same = [["a", "b"], ["a", "b"]]                                   # two similar jobs written once
    assert T.join_recall(["a", "b"], same) == 0.0 and T.join_recall(["a", "b"], same, one_to_one=False) == 1.0
    assert T.join_recall(["a", "b", "a", "b"], same) == 1.0
    assert T.join_recall(["a"], []) is None and T.join_recall([], [["a"]]) == 0.0


def test_v1_rows_keep_the_pushed_join():
    if not HAVE_SCHEMA and _skip("no flow schema"):
        return
    g, _ = T.gold_of(dict(REC, gold={"parts": [PARTS[0], PARTS[0]]}), CAT)
    if g is None or not g.get("parts"):                   # the parts must add up to the flow: build a real one
        g = {"kind": "flow", "actions": ["ooa.file/list", "core/loop", "ooa.file/copy"], "request": REQUEST,
             "tokens": 120, "parts": [PARTS[0], PARTS[0]]}
    one = copy.deepcopy(FLOW)
    one["steps"] = one["steps"][:2]
    txt = answer(one)
    assert T.reward(dict(g, reward="v1"), txt, True, g["tokens"])["join"] == 1.0
    assert T.reward(dict(g, reward="v2"), txt, True, g["tokens"])["join"] == 0.0


def test_build_pool_and_heldout_rows_stamp():
    recs = [dict(REC, request=REQUEST + f" (copy {i})") for i in range(6)]
    leak = T.LeakCheck(set(), [])
    tr, va, rep = T.build_pool(recs, lambda r: r, CAT, leak, 4, n_val=1, mix="tiers", reward_version="v4")
    assert tr and all(x["gold"]["reward"] == "v4" and x["gold"].get("flow") for x in tr + va)
    g = tr[0]["gold"]
    assert T.reward(g, tr[0]["messages"][1]["content"], True, g["tokens"])["total"] >= 0.95
    for mix, want in (("tiers", "v2"), ("legacy", "v1")):     # not asked for: the reward of before, stamped
        tr2, _, _ = T.build_pool(recs, lambda r: r, CAT, leak, 4, n_val=0, mix=mix)
        assert tr2 and all(x["gold"]["reward"] == want and "flow" not in x["gold"] for x in tr2), mix
    rows = [{"prompt": REQUEST, "depth": 2, "gold": {"flow": FLOW, "parts": PARTS,
                                                    "glue_edges": [{"from": "s1", "to": "s4"}]}},
            {"prompt": "list the PDFs of D:\\in", "must": ["ooa.file/list"], "area": "short_heldout"}]
    val, _ = T.heldout_rows(rows, lambda r: r, CAT, reward_version="v4", log=lambda *a: None)
    assert [x["gold"]["tier"] for x in val] == ["depth2", "short"] and all(x["gold"]["reward"] == "v4" for x in val)
    assert val[0]["gold"]["flow"] and val[0]["gold"]["glue_edges"]
    val2, _ = T.heldout_rows(rows, lambda r: r, CAT, log=lambda *a: None)
    assert all(x["gold"]["reward"] == "v2" and "flow" not in x["gold"] for x in val2)


def _keep_best_fn(best_by, tmp, floor=2):
    """ooa_keep_best from the patch text, run with stand-ins for chat_rl's names."""
    src = T.BATCH_NEW[T.BATCH_NEW.index("def ooa_keep_best"):]
    saved = []

    class A:
        best_floor = floor
    ns = {"args": A, "BEST_STATE": os.path.join(tmp, "rl_best.json"), "BEST_DIR": os.path.join(tmp, "best"),
          "BEST_BY": best_by, "os": os, "_json": json, "_glob": __import__("glob"), "print0": lambda *a: None,
          "save_checkpoint": lambda d, step, *a, **k: saved.append((step, a[-1]["kept_by"])),
          "model": type("M", (), {"state_dict": lambda self: {}, "config": type("C", (), {})()})(),
          "WINDOW": 4096, "SFT_ID": {}, "_sft_meta": {}, "user_config": {}, "_OOA_CARRY": {}}
    exec(compile(src, "keep_best", "exec"), ns)
    return ns["ooa_keep_best"], saved


def _ev(reward, join, short_solved=10):
    return {"reward": reward, "heldout_join": join, "tiers": {"short": {"solved_n": short_solved, "n": 20},
                                                              "depth2": {"join": join}}}


def test_keep_best_by_mean_reward():
    import tempfile
    for by, want in (("reward", [(25, "heldout_reward")]), ("join", [(50, "heldout_join")])):
        tmp = tempfile.mkdtemp()
        kb, saved = _keep_best_fn(by, tmp)
        kb(0, _ev(0.50, 0.50))                            # the start model
        kb(25, _ev(0.70, 0.40))                           # mean R up, join down
        kb(50, _ev(0.60, 0.60))                           # join up, mean R below the best so far
        kb(75, _ev(0.90, 0.30, short_solved=7))           # under the short-set floor: never kept
        assert saved == want, (by, saved)
    # the patch decides: auto is reward for a v4 held-out set, join otherwise
    assert 'BEST_BY = args.best_by if args.best_by != "auto" else ("reward" if VAL_V4 else "join")' in T.BATCH_NEW
    assert 'parser.add_argument("--best-floor", type=int, default=-1' in T.ARGS_NEW


def test_rl_args_new_options_only_when_set():
    base = T.rl_args("t", "v", 5)
    assert not any(a.startswith(("--best-by", "--kl-coef", "--adv-std")) for a in base)
    a = T.rl_args("t", "v", 5, best_by="reward", kl_coef=0.02, adv_std=True)
    assert "--best-by=reward" in a and "--kl-coef=0.02" in a and "--adv-std=1" in a
    assert '"--kl-coef", type=float, default=0.0' in T.ARGS_NEW and '"--adv-std", type=int, default=0' in T.ARGS_NEW


def test_patch_with_kl_and_std():
    if not NANOCHAT and _skip("no NANOCHAT_DIR: the patch against chat_rl.py is not checked"):
        return
    s = open(os.path.join(NANOCHAT, "scripts/chat_rl.py"), encoding="utf-8").read()
    assert T.missing_anchors(s) == []
    p = T.patch_chat_rl(s)
    compile(p, "chat_rl.py", "exec")
    i_loss, i_kl, i_back = p.index("loss = -pg_obj"), p.index("loss = loss + args.kl_coef * _kl"), \
        p.index("scaler.scale(loss).backward()")
    assert i_loss < i_kl < i_back                       # the KL joins the loss before the backward pass
    assert "advantages / (rewards.std() + 1e-4)" in p and "REF_MODEL.requires_grad_(False)" in p
    assert p.index("def _ooa_set_window") < p.index("_ooa_set_window(REF_MODEL)")
    tree = ast.parse(p)
    defined = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    defined |= {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    defined |= {(a.asname or a.name).split(".")[0] for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
                for a in n.names}
    defined |= {a.arg for n in ast.walk(tree) if isinstance(n, ast.arguments) for a in n.args + n.kwonlyargs}
    import builtins
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    assert not (used - defined - set(dir(builtins)) - {"__file__"}), used - defined


def test_kl_estimate_matches_the_formula():
    try:
        import torch
    except ImportError:
        if _skip("no torch"):
            return
    logp = torch.tensor([[-1.0, -2.0, 0.0]])
    ref = torch.tensor([[-1.5, -1.0, 0.0]])
    targets = torch.tensor([[5, 6, -1]])
    valid = (targets >= 0).float()
    d = ((ref - logp) * valid).clamp(-20.0, 20.0)
    kl = ((torch.exp(d) - d - 1.0) * valid).sum()
    want = sum(__import__("math").exp(x) - x - 1 for x in (-0.5, 1.0))
    assert abs(kl.item() - want) < 1e-5 and kl.item() >= 0


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for n, f in tests:
        try:
            f()
            print("ok  ", n)
        except Exception as e:                     # noqa: BLE001
            failed += 1
            import traceback
            traceback.print_exc()
            print("FAIL", n, e)
    print(f"{len(tests) - failed}/{len(tests)} passed" if not failed else f"{failed} FAILED")
    sys.exit(1 if failed else 0)
