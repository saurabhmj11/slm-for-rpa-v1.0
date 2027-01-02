"""Measure what v7 action tokens / structure tokens save on real rendered rows (DESIGN_V7.md section 4/5).

    python training/v7/measure_tokens.py --tokenizer <dir with tokenizer.pkl> --catalog data/catalog/catalog.jsonl \
        --rows <jsonl with "messages"> [<jsonl> ...] [--think samples.json]

Exact counts: the v6 tiktoken encoding is rebuilt with the extra strings registered as special tokens, the ids /
structure strings in the text are swapped for those specials and the row is encoded again (BPE is otherwise unchanged).
Prints JSON. Needs tiktoken only (no torch).
"""
import argparse, json, pickle, re, sys
from collections import Counter

import tiktoken

ID_RE = re.compile(r"(?<![\w./-])([a-z][a-z0-9_]*(?:\.[a-z0-9_]+)*/[a-z0-9_]+)(?![\w/])")
STRUCT = ['{"steps":[', '{"action":"', '","args":{', '"out":{', '"children":[', '"else":[', '"finally":[',
          '"catch":[', '"variables":[', '"outputs":[', '"condition":', '{"expr":"', '"iterator":', '}},', '}}]']


def load_rows(paths, think):
    rows = []
    for p in paths:
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            m = r.get("messages")
            if m and len(m) >= 2:
                rows.append((p.rsplit("/", 1)[-1], m[0]["content"], m[-1]["content"]))
    for p in think or []:
        for src, user, ans in json.load(open(p, encoding="utf-8")):
            rows.append(("think:" + src, user, ans))
    return rows


def build(enc, extra):
    sp = dict(enc._special_tokens)
    n = enc.n_vocab
    for i, s in enumerate(extra):
        sp[s] = n + i
    return tiktoken.Encoding(name="v7probe", pat_str=enc._pat_str, mergeable_ranks=enc._mergeable_ranks, special_tokens=sp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--catalog", nargs="+", required=True)
    ap.add_argument("--rows", nargs="+", default=[])
    ap.add_argument("--think", nargs="*")
    ap.add_argument("--struct", nargs="*", help="structure strings to test (default: STRUCT)")
    a = ap.parse_args()
    global STRUCT
    if a.struct is not None:
        STRUCT = a.struct
    enc = pickle.load(open(a.tokenizer + "/tokenizer.pkl", "rb"))
    ids = set()
    for p in a.catalog:
        for line in open(p, encoding="utf-8"):
            ids.add(json.loads(line)["id"])
    ids = sorted(ids)
    tok = {i: "<|a:%s|>" % i for i in ids}
    enc_a = build(enc, list(tok.values()))
    enc_s = build(enc, list(tok.values()) + STRUCT)
    id_len = {i: len(enc.encode_ordinary(i)) for i in ids}
    rows = load_rows(a.rows, a.think)

    def sub_ids(t, used):
        def f(m):
            s = m.group(1)
            if s in tok:
                used[s] += 1
                return tok[s]
            return s
        return ID_RE.sub(f, t)

    tot = Counter()
    per_src = {}
    struct_hits = Counter()
    used = Counter()
    unknown = Counter()
    for src, user, ans in rows:
        for m in ID_RE.finditer(user + "\n" + ans):
            if m.group(1) not in tok and "/" in m.group(1) and not m.group(1).startswith(("http", "$")):
                unknown[m.group(1)] += 1
        for part, text in (("user", user), ("ans", ans)):
            b = len(enc.encode(text, disallowed_special=()))
            ta = sub_ids(text, used)
            na = len(enc_a.encode(ta, allowed_special="all"))
            ts = ta
            for s in STRUCT:
                struct_hits[s] += ts.count(s) if part == "ans" else 0
            ns = len(enc_s.encode(ts, allowed_special="all"))
            for k, v in (("base", b), ("act", na), ("act+struct", ns)):
                tot[part + "_" + k] += v
                d = per_src.setdefault(src.split(":")[0] if not src.startswith("think") else "think", Counter())
                d[part + "_" + k] += v
            tot[part + "_chars"] += len(text)
    out = {"rows": len(rows), "catalog_ids": len(ids),
           "id_tokens_mean": round(sum(id_len.values()) / len(ids), 2),
           "id_tokens_mean_weighted_by_use": round(sum(id_len[k] * v for k, v in used.items()) / max(1, sum(used.values())), 2),
           "id_occurrences": sum(used.values()), "distinct_ids_used": len(used),
           "unknown_id_like_strings_top": unknown.most_common(8), "totals": dict(tot)}
    for part in ("user", "ans"):
        b = tot[part + "_base"]
        out[part + "_saving_act_pct"] = round(100 * (b - tot[part + "_act"]) / b, 1)
        out[part + "_saving_act+struct_pct"] = round(100 * (b - tot[part + "_act+struct"]) / b, 1)
        out[part + "_chars_per_token"] = [round(tot[part + "_chars"] / tot[part + k], 2) for k in ("_base", "_act", "_act+struct")]
    out["per_source_ans_pct_act/act+struct"] = {
        k: [round(100 * (v["ans_base"] - v["ans_act"]) / v["ans_base"], 1), round(100 * (v["ans_base"] - v["ans_act+struct"]) / v["ans_base"], 1), v["ans_base"]]
        for k, v in sorted(per_src.items())}
    out["struct_strings"] = STRUCT
    out["struct_count_in_answers_and_upper_bound_saving"] = {s: [struct_hits[s], struct_hits[s] * (len(enc.encode_ordinary(s)) - 1)] for s in STRUCT}
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
