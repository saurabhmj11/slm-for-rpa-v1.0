"""Recipe 4jobs (round 3 stage 3b; notes/ROUND_4_PLAN.md A and E item 11): the plan's row shares (G1 28, G3 15, G2 10,
G4 8, base short singles 32 with synth_train left out, 3jobs job rows 4, second-job pair drills 2, replay 1 (3 without the drill file)), the oracle-split shares (G1 24,
G2 18), the views a real-sized round gets, the mix file, plan-lite answers (ids only, 35% of the base rows kept in
the old format), the validation files, train_pc's run shape and marks, and make_round3_data's 4jobs helpers (counts,
held-out cut by process, base plan-lite in place and back, the done marker of a script that ends with sys.exit(0)).
Standard library only (ooa_format for the parse check), no torch.
Run: python test_recipe_4jobs.py   (or python -m pytest training/test_recipe_4jobs.py)"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "local"))
import sft_setup as T             # noqa: E402
import ooa_format as F            # noqa: E402
import train_pc as P              # noqa: E402
import make_round3_data as M      # noqa: E402

G_FILES = ("wired_jobs_train.jsonl", "state_train.jsonl", "grammar_split_train.jsonl", "own_fix_train.jsonl")
# a real-sized round: ~75k rows of the new files and the 3jobs files, the base SFT files, the big old round files
STATS = {"wired_jobs_train.jsonl": (21000, 1150), "state_train.jsonl": (11000, 1450),
         "grammar_split_train.jsonl": (7500, 130), "own_fix_train.jsonl": (5600, 1500),
         "jobs_train.jsonl": (12000, 1100), "split_train.jsonl": (12000, 300), "synth_train.jsonl": (28381, 1100),
         "natural_train.jsonl": (5484, 1100), "core_train.jsonl": (1015, 900), "chains_train.jsonl": (832, 1050),
         "combos_train.jsonl": (2048, 1100), "tools_train.jsonl": (1497, 1000), "notask_train.jsonl": (359, 250),
         "scenarios_train.jsonl": (474, 1450), "targeted_train.jsonl": (4000, 900), "v5_train.jsonl": (50000, 900),
         "beginner_train.jsonl": (20000, 800), "session_train.jsonl": (3000, 1000), "wording_train.jsonl": (1600, 900),
         "clarify_train.jsonl": (900, 700), "fix_train.jsonl": (6000, 1500), "train_flows.jsonl": (93, 1700),
         "train_catalog.jsonl": (2550, 60), "synth_pattern.jsonl": (7533, 1700),
         "dataflow_big_train.jsonl": (149400, 1960), "compose_train.jsonl": (60000, 2600)}
LOOP_FLOW = {"steps": [{"action": "ooa.excel/open", "args": {"path": "$book$"}, "out": {"workbook": "wb"}},
                       {"action": "core/loop", "args": {"over": "$files$", "as": "f"},
                        "children": [{"action": "ooa.file/copy", "args": {"source": "$f$", "destination": "D:\\out"}}]}]}


# ---------------------------------------------------------------------------------------------- shares
def test_plan_shares_sum_to_one_and_hold_the_plan_table():
    s = T.refine4_shares()
    assert abs(sum(s.values()) + T.REFINE4_REPLAY - 1.0) < 1e-5
    assert s["wired_jobs_train.jsonl"] == 0.28                                       # G1
    assert abs(s["state_train.jsonl"] - 0.15) < 1e-5                                 # G3
    assert abs(s["grammar_split_train.jsonl"] + s["split_train.jsonl"] - 0.10) < 1e-9   # G2
    assert abs(s["own_fix_train.jsonl"] - 0.08) < 1e-5                               # G4
    assert abs(s["jobs_train.jsonl"] - 0.04) < 1e-5                                  # 3jobs job rows
    assert abs(sum(s[n] for n in T.REFINE4_BASE) - 0.32) < 1e-4                      # base short singles
    assert abs(s["pairdrill_train.jsonl"] - 0.02) < 1e-9                             # second-job drills
    assert T.REFINE4_REPLAY == 0.01 and T.REFINE4_REPLAY + s["pairdrill_train.jsonl"] == 0.03   # from the replay
    assert T.refine4_replay(STATS) == 0.03                                            # no drill file: 3% as before
    assert T.refine4_replay(dict(STATS, **{"pairdrill_train.jsonl": (1500, 900)})) == 0.01


def test_the_drills_are_a_small_share_of_a_round_taken_from_the_replay():
    b = T.budget(P.RECIPES["4jobs"]["steps"], P.TOKENS_PER_STEP)
    st4 = dict(STATS, **{"pairdrill_train.jsonl": (1500, 900)})
    v, st = T.plan_refine4(st4, b)
    seen = {n: v[n] * st[n][0] for n in v}
    share = seen["pairdrill_train.jsonl"] / sum(seen.values())
    assert 0.01 <= share <= 0.04, share
    v0, st0 = T.plan_refine4(STATS, b)                     # the other parts keep their shares with or without it
    s0 = {n: v0[n] * st0[n][0] for n in v0}
    w_with, w_without = seen["wired_jobs_train.jsonl"] / sum(seen.values()), s0["wired_jobs_train.jsonl"] / sum(s0.values())
    assert abs(w_with - w_without) < 0.02
    r = T.refine4rft_shares()                              # 4rft replays it inside its 40% 4jobs part
    assert 0 < r["pairdrill_train.jsonl"] < 0.02 and "pairdrill_train.jsonl" not in T.RECIPE_NEEDS["4jobs"]


def test_no_synth_train_anywhere_in_the_round():
    assert "synth_train.jsonl" not in T.refine4_shares() and "synth_train.jsonl" not in T.REFINE4_BASE
    assert set(T.REFINE4_BASE) == set(T.REFINE3_BASE) - {"synth_train.jsonl"}
    b = T.budget(P.RECIPES["4jobs"]["steps"], P.TOKENS_PER_STEP)
    v, st = T.plan_refine4(STATS, b)
    assert "synth_train.jsonl" not in v and "synth_train.jsonl" not in st          # not even in the replay
    assert "dataflow_big_train.jsonl" in v                                          # the replay reads the rest


def test_oracle_advice_moves_g1_and_g2_and_keeps_the_sum():
    s = T.refine4_shares(0.24, 0.18)
    assert s["wired_jobs_train.jsonl"] == 0.24
    assert abs(s["grammar_split_train.jsonl"] + s["split_train.jsonl"] - 0.18) < 1e-9
    assert abs(sum(s.values()) + T.REFINE4_REPLAY - 1.0) < 1e-4
    assert s["state_train.jsonl"] < 0.15 and sum(s[n] for n in T.REFINE4_BASE) < 0.32   # the rest gave way


def test_a_real_sized_round_gets_the_row_shares_within_the_view_cap():
    b = T.budget(P.RECIPES["4jobs"]["steps"], P.TOKENS_PER_STEP)
    v, st = T.plan_refine4(STATS, b)
    seen = {n: v[n] * st[n][0] for n in v}                     # rows read (views x rows)
    tok = {n: v[n] * st[n][0] * st[n][1] for n in v}
    total_rows, total_tok = sum(seen.values()), sum(tok.values())
    assert abs(total_tok - b) / b < 0.02
    assert all(v[n] <= T.FILE_MAX_VIEWS.get(n, T.REFINE2B_MAX_VIEWS) + 1e-9 for n in v)
    share = {n: seen[n] / total_rows for n in seen}
    assert 0.24 <= share["wired_jobs_train.jsonl"] <= 0.32, share["wired_jobs_train.jsonl"]
    assert 0.12 <= share["state_train.jsonl"] <= 0.18
    assert 0.06 <= share["own_fix_train.jsonl"] <= 0.10
    assert 0.07 <= share["grammar_split_train.jsonl"] + share["split_train.jsonl"] <= 0.13
    assert 0.25 <= sum(share[n] for n in T.REFINE4_BASE if n in share) <= 0.38
    # about two epochs of the new files (plan C3: 2 epochs of the ~75k-row mix)
    assert 1.3 <= v["wired_jobs_train.jsonl"] <= 2.0 + 1e-9


def test_plan_for_local_reads_the_mix_file_and_names_missing_files():
    with tempfile.TemporaryDirectory() as d:
        for n in ("wired_jobs_train.jsonl", "state_train.jsonl", "v5_train.jsonl", "synth_train.jsonl"):
            Path(d, n).write_text('{"messages": []}\n' * 20, encoding="utf-8")
        v, st, _b, lines = T.plan_for_local(d, "refine", 40, 32768, recipe="4jobs")
        assert "synth_train.jsonl" not in v
        assert T.recipe_missing(st, "4jobs") == ["grammar_split_train.jsonl", "own_fix_train.jsonl",
                                                 "jobs_train.jsonl", "split_train.jsonl"]
        assert any(l.startswith("! recipe 4jobs") for l in lines)
        assert T.read_mix4(d) == {}
        Path(d, T.MIX4_FILE).write_text(json.dumps({"G1": 0.24, "G2": 0.18, "plan_lite": True}), encoding="utf-8")
        assert T.read_mix4(d) == {"G1": 0.24, "G2": 0.18}
        Path(d, T.MIX4_FILE).write_text("not json", encoding="utf-8")
        assert T.read_mix4(d) == {}


def test_4jobs_needs_its_files_and_validates_on_held_out_rows_only_when_asked():
    assert set(G_FILES) <= set(T.RECIPE_NEEDS["4jobs"]) and T.RECIPE_NEEDS["4jobsprobe"] == T.RECIPE_NEEDS["4jobs"]
    assert {v[1] for v in M.FILES4.values()} == set(G_FILES) | set(T.VAL_4JOBS_FILES) | set(T.REFINE4_PAIRDRILL)
    block = T.tasks_block("/d", {"wired_jobs_train.jsonl": 1.0})
    for v in T.VAL_4JOBS_FILES:
        assert f"'/d/{v}'" in block
    assert block.count("OOA_VAL_4JOBS") == len(T.VAL_4JOBS_FILES)
    compile(block, "tasks_block", "exec")
    assert all(f.startswith("val") for f in T.VAL_4JOBS_FILES)        # file_stats never trains on them


# ---------------------------------------------------------------------------------------------- plan-lite
def test_plan_lite_line_is_ids_only():
    assert T.plan_lite_line(LOOP_FLOW["steps"]) == "1. excel/open > 2. loop files: file/copy"
    nested = [{"action": "core/loop", "args": {"over": "${rows}"}, "children": [
        {"action": "core/if", "children": [{"action": "ooa.email/send"}], "else": [{"action": "core/log"}]}]}]
    assert T.plan_lite_line(nested) == "1. loop rows: (if: email/send; else: log)"
    tryc = [{"action": "core/try", "children": [{"action": "ooa.file/move"}],
             "catch": [{"children": [{"action": "ooa.email/send"}]}]}]
    assert T.plan_lite_line(tryc) == "1. try: file/move; on error: email/send"


def test_plan_lite_answer_keeps_the_flow_and_parses():
    full = F.render_flow_answer(LOOP_FLOW, None, F.ANSWER_COMPACT, clear="Copy the files.")
    lite = T.plan_lite_answer(full)
    assert lite.startswith("Clear request: Copy the files.\nPlan:\n1. excel/open > 2. loop files: file/copy\nFlow:\n")
    assert lite.split("\nFlow:\n", 1)[1] == full.split("\nFlow:\n", 1)[1]
    p = F.parse_answer(lite)
    assert p["kind"] == "flow" and json.loads(p["flow_text"])["steps"] == LOOP_FLOW["steps"]
    assert T.plan_lite_answer(lite) == lite                                          # idempotent
    for other in ("All parts done.", "Jobs:\n1. a\n2. b", "Question: which folder?", "Plan:\n1. x\nFlow:\n{bad"):
        assert T.plan_lite_answer(other) == other


def test_plan_lite_rows_keep_35_percent_of_base_rows_in_the_old_format():
    ans = F.render_flow_answer(LOOP_FLOW, None, F.ANSWER_COMPACT)
    lines = [json.dumps({"messages": [{"role": "user", "content": f"copy the files {i}"},
                                      {"role": "assistant", "content": ans}]}) + "\n" for i in range(2000)]
    out = [T.plan_lite_row(l, T.PLAN_LITE_KEEP) for l in lines]
    kept = sum(o == l for o, l in zip(out, lines))
    assert 0.31 <= kept / len(lines) <= 0.39, kept
    assert out == [T.plan_lite_row(l, T.PLAN_LITE_KEEP) for l in lines]             # the same rows every run
    assert all(T.plan_lite_row(l) != l for l in lines)                               # keep 0: every row
    assert all(o.endswith("\n") for o in out)
    assert T.plan_lite_row("not json\n") == "not json\n"


# ---------------------------------------------------------------------------------------------- train_pc
def test_4jobs_run_shape_and_marks():
    r = P.RECIPES["4jobs"]
    b = T.budget(r["steps"], P.TOKENS_PER_STEP)
    assert 120e6 <= b <= 160e6                                       # about 140M tokens (2 epochs of ~75k rows)
    assert r["chunks"] >= 4 and r["lr"] == P.RECIPES["2e2"]["lr"]   # the round-2 lr
    assert not r["keep_best"]          # plan D: never pick a chunk by bpb (the last chunk; the suite and gates judge)
    pr = P.RECIPES["4jobsprobe"]
    assert 0.15 <= pr["steps"] / r["steps"] / 0.5 <= 0.25            # about 20% of the data, once
    assert "--stage 4jobs" in P.RECIPE_DATA["4jobs"]
    m = P.mark_split_task({}, "4jobs")["ooa_local"]
    assert m == {"recipe": "4jobs", "split_task": True, "step_task": True}
    assert P.mark_split_task({}, "3jobs")["ooa_local"] == {"recipe": "3jobs", "split_task": True}


# ---------------------------------------------------------------------------------------------- make_round3_data
def test_counts_follow_the_row_shares_and_the_oracle_advice():
    assert M.counts4(75000, {}) == {"wired": 21000, "grammar": 7500, "state": 11250, "fix": 6000, "pairdrill": 1500}
    assert M.counts4(75000, {"G1": 0.24, "G2": 0.18}) == {"wired": 18000, "grammar": 13500, "state": 11250,
                                                          "fix": 6000, "pairdrill": 1500}
    cmds = M.records4_cmds("s", Path("t"), "c", "x", 3, M.counts4(75000, {}))
    pd = cmds[3]
    assert pd[1].endswith("pair2_drills.py") and pd[pd.index("--n") + 1] == "1500"
    assert pd[2].endswith(M.FILES4["pairdrill"][0])
    with tempfile.TemporaryDirectory() as d:
        f = Path(d, "summary.json")
        assert M.oracle_mix(f) == {}
        f.write_text(json.dumps({"splitter_error_dominates": False, "recommend_mix": None}), encoding="utf-8")
        assert M.oracle_mix(f) == {}
        f.write_text(json.dumps({"splitter_error_dominates": True, "recommend_mix": {"G2": 0.18, "G1": 0.24}}),
                     encoding="utf-8")
        assert M.oracle_mix(f) == {"G1": 0.24, "G2": 0.18}


def test_held_out_rows_are_cut_by_process():
    rows = [{"request": f"job {i}", "process_request": f"p{i // 3}"} for i in range(30)]
    a, b = M.by_process(rows, "process_request", 10)
    assert len(a) <= 10 and len(a) + len(b) == 30
    pa, pb = {r["process_request"] for r in a}, {r["process_request"] for r in b}
    assert not (pa & pb)                                              # a process never in both
    assert M.by_process(rows, "process_request", 10) == (a, b)


def test_noseq_rows_drop_sequence_words_and_training_requests():
    pool = [{"request": "save the files to D:\\in and zip them", "jobs": ["save the files to D:\\in", "zip them"]},
            {"request": "save the files, then zip them", "jobs": ["save the files", "zip them"]},
            {"request": "copy x to y", "jobs": ["copy x to y"]}]
    out = M.noseq_split_rows(pool, ["copy x to y"])
    assert [r["request"] for r in out] == ["save the files to D:\\in and zip them"]


def test_base_plan_lite_in_place_and_back():
    ans = F.render_flow_answer(LOOP_FLOW, None, F.ANSWER_COMPACT)
    text = "".join(json.dumps({"messages": [{"role": "user", "content": f"r{i}"},
                                            {"role": "assistant", "content": ans}]}) + "\n" for i in range(200))
    with tempfile.TemporaryDirectory() as d:
        sft = Path(d)
        (sft / "v5_train.jsonl").write_text(text, encoding="utf-8")
        got = M.base_plan_lite(sft, True)
        assert 100 <= got["v5_train.jsonl"] <= 160
        lite = (sft / "v5_train.jsonl").read_text(encoding="utf-8")
        assert lite != text and (sft / M.PLAN_BACKUP / "v5_train.jsonl").read_text(encoding="utf-8") == text
        assert M.base_plan_lite(sft, True) == got                          # done once: the stamp skips it
        assert (sft / "v5_train.jsonl").read_text(encoding="utf-8") == lite
        assert "v5_train.jsonl" in T.file_stats(str(sft)) and len(T.file_stats(str(sft))) == 1   # backup not read
        M.base_plan_lite(sft, False)
        assert (sft / "v5_train.jsonl").read_text(encoding="utf-8") == text
        assert not (sft / M.PLAN_BACKUP / "v5_train.jsonl").exists()
        # a file rendered again while plan-lite was on is a new original: off leaves it as it is
        M.base_plan_lite(sft, True)
        (sft / "v5_train.jsonl").write_text(text + text, encoding="utf-8")
        M.base_plan_lite(sft, False)
        assert (sft / "v5_train.jsonl").read_text(encoding="utf-8") == text + text


def test_done_marker_after_a_script_that_ends_with_sys_exit_zero():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        ok, bad = d / "ok.py", d / "bad.py"
        ok.write_text("import sys\nsys.exit(0)\n", encoding="utf-8")
        bad.write_text("import sys\nsys.exit(3)\n", encoding="utf-8")
        (d / "a").mkdir()
        (d / "b").mkdir()
        (cmd_a, _), (cmd_b, _) = M.done_wrapped([(d / "a", [str(ok)], None), (d / "b", [str(bad)], None)])
        assert subprocess.run(cmd_a).returncode == 0 and (d / "a" / "done").exists()
        assert subprocess.run(cmd_b).returncode == 3 and not (d / "b" / "done").exists()


def test_state_shards_render_with_make_state_rows():
    cmd = M.render_cmd("state", "s.jsonl", "sft", "od", "ex.jsonl", "ix.jsonl")
    assert cmd[0].endswith("make_state_rows.py") and "--render" in cmd and "--base-examples" in cmd
    cmd = M.render_cmd("flow", "s.jsonl", "sft", "od", "ex.jsonl", "ix.jsonl")
    assert cmd[0].endswith("render_dataflow.py") and "--index-records" in cmd


# ---------------------------------------------------------------------------------------------- recipe 4rft (3c)
RFT_STATS = dict(STATS, **{"rft_train.jsonl": (2400, 900)})


def _row_shares(v, st):
    seen = {n: v[n] * st[n][0] for n in v}
    tot = sum(seen.values())
    return {n: x / tot for n, x in seen.items()}


def test_4rft_is_the_plans_c4_mix():
    s = T.refine4rft_shares()
    assert abs(sum(s.values()) + T.refine4rft_replay() - 1.0) < 1e-5
    assert s["rft_train.jsonl"] == 0.40 and s["own_fix_train.jsonl"] == 0.20                  # kept 40, own fix 20
    four = sum(v for n, v in s.items() if n not in ("rft_train.jsonl", "own_fix_train.jsonl"))
    assert abs(four - 0.40) < 1e-5 and T.refine4rft_replay() == 0.0                             # 4jobs replay 40
    base4 = T.refine4_shares()
    ratio = s["wired_jobs_train.jsonl"] / base4["wired_jobs_train.jsonl"]
    assert abs(s["state_train.jsonl"] / base4["state_train.jsonl"] - ratio) < 1e-3              # 4jobs' own proportions
    assert "synth_train.jsonl" not in s and not set(T.REFINE4_DROP) & set(s)
    s2 = T.refine4rft_shares(0.24, 0.18)                                                        # the oracle advice
    assert s2["wired_jobs_train.jsonl"] < s["wired_jobs_train.jsonl"] and s2["rft_train.jsonl"] == 0.40


def test_4rft_reads_each_kept_row_once_and_never_synth_train():
    steps = T.epoch_steps(RFT_STATS, P.TOKENS_PER_STEP)
    assert T.EPOCH_MIN_STEPS <= steps <= T.EPOCH_MAX_STEPS
    v, st = T.plan_refine4rft(RFT_STATS, T.budget(steps, P.TOKENS_PER_STEP))
    assert "synth_train.jsonl" not in v and "synth_train.jsonl" not in st                     # not even in the replay
    assert "dataflow_big_train.jsonl" not in v and set(v) <= set(T.refine4rft_shares())         # only the C4 files
    assert 1.0 <= v["rft_train.jsonl"] <= T.MARGIN + 0.05, v["rft_train.jsonl"]               # one epoch (+ the margin)
    sh = _row_shares(v, st)
    assert 0.38 <= sh["rft_train.jsonl"] <= 0.42 and 0.19 <= sh["own_fix_train.jsonl"] <= 0.21, sh
    assert 0.38 <= 1 - sh["rft_train.jsonl"] - sh["own_fix_train.jsonl"] <= 0.42                 # the 4jobs replay
    assert T.epoch_steps({"v5_train.jsonl": (10, 10)}, P.TOKENS_PER_STEP) is None             # no kept rows yet
    more = dict(RFT_STATS, **{"rft_train.jsonl": (4800, 900)})
    assert T.epoch_steps(more, P.TOKENS_PER_STEP) > steps                                      # twice the rows: longer
    huge = dict(RFT_STATS, **{"rft_train.jsonl": (12000, 2000)})                               # carried rows (3c2)
    assert T.EPOCH_MAX_STEPS == 600 and T.epoch_steps(huge, P.TOKENS_PER_STEP) == 600          # RECURSIVE_PLAN cap
    assert T.epoch_steps({"rft_train.jsonl": (5, 10), "own_fix_train.jsonl": (5, 10)}, P.TOKENS_PER_STEP) == \
        T.EPOCH_MIN_STEPS


def test_4rft_plan_for_local_needs_its_files_and_train_pc_marks_split_and_step():
    with tempfile.TemporaryDirectory() as d:
        for n in ("wired_jobs_train.jsonl", "state_train.jsonl", "v5_train.jsonl", "synth_train.jsonl"):
            Path(d, n).write_text('{"messages": []}\n' * 20, encoding="utf-8")
        v, st, _b, lines = T.plan_for_local(d, "refine", 200, 32768, recipe="4rft")
        assert "synth_train.jsonl" not in v
        assert {"rft_train.jsonl", "own_fix_train.jsonl"} <= set(T.recipe_missing(st, "4rft"))
        assert any(l.startswith("! recipe 4rft") for l in lines)
    r = P.RECIPES["4rft"]
    assert r["epoch"] and not r["keep_best"] and r["lr"] == P.RECIPES["rft"]["lr"]
    assert "4rft" in T.SPLIT_RECIPES and "4rft" in T.STEP_RECIPES and "4rft" in T.REFINE4RFT_RECIPES
    m = P.mark_split_task({}, "4rft")["ooa_local"]
    assert m == {"recipe": "4rft", "split_task": True, "step_task": True}
    assert P.mark_split_task({}, "rft")["ooa_local"] == {"recipe": "rft"}                     # the old recipe as before
    import make_rft_data as R
    rs = R.retrain_shares()
    assert R.RETRAIN_RECIPE == "4rft" and rs["rft_train.jsonl"] == T.refine4rft_shares()["rft_train.jsonl"]
    assert rs["own_fix_train.jsonl"] == T.refine4rft_shares()["own_fix_train.jsonl"] and rs["4jobs replay"] == 0.40


def test_train_pc_counts_4rft_steps_from_the_data():
    src = (HERE / "local" / "train_pc.py").read_text(encoding="utf-8")
    assert 'if rcp.get("epoch") and not a.steps and data.is_dir():' in src
    assert "T.epoch_steps(T.file_stats(str(data)), a.tokens_per_step, T.read_mix4(str(data)))" in src
    assert "T.REFINE4_RECIPES + T.REFINE4RFT_RECIPES" in src                 # 4rft validates on the 4jobs held-out rows


# ---------------------------------------------------------------------------------------------- 3c state samples
def test_stage4_passes_the_samples_to_the_generators():
    cmds = M.records4_cmds("src.jsonl", Path("tmp"), "cat", "schema", 3, {"wired": 1, "grammar": 1, "state": 5},
                           "fail.jsonl", "state_samples.jsonl")
    st = cmds[1]
    assert st[1].endswith("make_state_rows.py") and st[st.index("--from-samples") + 1] == "state_samples.jsonl"
    assert "--from-samples" not in M.records4_cmds("s", Path("t"), "c", "x", 3, {"wired": 1, "grammar": 1,
                                                                               "state": 5})[1]
    import argparse
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        got = []

        class Stop(Exception):
            pass

        def fake_parallel(jobs, workers, what):
            got.extend(c for c, _log in jobs)
            raise Stop()
        a = argparse.Namespace(oracle_summary=str(d / "none.json"), rows4=1000, seed=3, samples=str(d / "f.jsonl"),
                               state_samples=str(d / "ss.jsonl"), plan_lite=False,
                               **{f"n_{k}4": 0 for k in ("wired", "grammar", "state", "fix")})
        old = M.MB.run_parallel
        M.MB.run_parallel = fake_parallel
        try:
            M.stage4(a, d, d / "sft", d / "work", d / "src.jsonl", d / "cat.jsonl", d / "schema.json", None, None, {},
                     1, "ctx-v2")
        except Stop:
            pass
        finally:
            M.MB.run_parallel = old
        st = next(c for c in got if str(c[1]).endswith("make_state_rows.py"))
        assert st[st.index("--from-samples") + 1] == str(d / "ss.jsonl")


def test_make_round3_data_help_works():
    r = subprocess.run([sys.executable, str(HERE / "local" / "make_round3_data.py"), "--help"], capture_output=True,
                       text=True, timeout=120)
    assert r.returncode == 0 and "35%" in r.stdout, r.stderr[-400:]


def test_a_probe_that_kills_g1_drops_only_the_wired_job_rows():
    """plan D probe gate: kill G1 leaves the wired job rows out (G1 share 0, not even in the replay); G2-G4 and the
    base replay are still trained, in 3b (4jobs) and in 3c (4rft)."""
    with tempfile.TemporaryDirectory() as d:
        Path(d, T.MIX4_FILE).write_text(json.dumps({"G1": 0.0, "G2": 0.10, "no_g1": True}), encoding="utf-8")
        assert T.read_mix4(d) == {"G1": 0.0, "G2": 0.10}
        Path(d, T.MIX4_FILE).write_text(json.dumps({"G1": 0.0, "G2": 0.0}), encoding="utf-8")
        assert T.read_mix4(d) == {"G1": 0.0}                       # G2 0 is not a share (the plan's then)
    b = T.budget(P.RECIPES["4jobs"]["steps"], P.TOKENS_PER_STEP)
    v, st = T.plan_refine4(STATS, b, {"G1": 0.0})
    assert "wired_jobs_train.jsonl" not in v and "wired_jobs_train.jsonl" not in st
    for n in ("grammar_split_train.jsonl", "state_train.jsonl", "own_fix_train.jsonl", "split_train.jsonl"):
        assert v.get(n, 0) > 0, n
    tok = sum(v[n] * st[n][0] * st[n][1] for n in v)
    assert abs(tok - b) / b < 0.02                                  # the same budget, spread over G2-G4 and the base
    v0, st0 = T.plan_refine4(STATS, b)
    assert v["state_train.jsonl"] >= v0["state_train.jsonl"]
    steps = T.epoch_steps(RFT_STATS, P.TOKENS_PER_STEP, {"G1": 0.0})
    vr, str_ = T.plan_refine4rft(RFT_STATS, T.budget(steps, P.TOKENS_PER_STEP), {"G1": 0.0})
    assert "wired_jobs_train.jsonl" not in vr and vr.get("rft_train.jsonl", 0) >= 1.0 and vr.get("state_train.jsonl")
    # make_round3_data --no-g1 writes the G1 share 0 into the mix file (its parser takes the flag)
    src = (HERE / "local" / "make_round3_data.py").read_text(encoding="utf-8")
    assert '"--no-g1"' in src and 'g["G1"] = 0.0' in src and "no_g1=no_g1" in src


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
            print("ok", name)
    print(f"{n} tests passed")
