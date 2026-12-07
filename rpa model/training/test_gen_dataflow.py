"""StrictCheck must reject the mistakes the complex-task test found (26 Nov 2026) and pass the correct shape.
Run: python test_gen_dataflow.py   (from training/)"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_dataflow as G   # noqa: E402

ROOT = HERE.parent
SCHEMA = os.environ.get("OOA_SCHEMA") or str(ROOT / "platform" / "contracts" / "flow-schema" / "flow.v1.json")
CAT = G.Checker(str(ROOT / "data" / "catalog" / "catalog.jsonl"), SCHEMA).cat
CHECK = G.StrictCheck(CAT)


def probs(req, build):
    b = G.StrictBuilder(CAT)
    flow = build(b)
    return CHECK.problems(req, flow, b)


def expect(name, req, build, needle):
    p = probs(req, build)
    hit = [x for x in p if needle in x] if needle else p
    ok = bool(hit) if needle else not p
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  -> {p}"))
    return ok


def good(b):
    f = b.inp("logs_folder", "Logs")
    z = b.s("ooa.file/zip", "zip", {"source": f, "target": b.inp("zip_path", "zip")}, {"path": "zip_file"})
    d = b.s("ooa.file/delete", "del", {"path": f, "pattern": "*.log", "older_than_days": 30}, {"deleted": "deleted"})
    return b.flow("ok", [z, d, b.log("${zip_file} ${deleted}")])


def delete_the_zip(b):
    f = b.inp("logs_folder", "Logs")
    z = b.s("ooa.file/zip", "zip", {"source": f, "target": b.inp("zip_path", "zip")}, {"path": "zip_file"})
    return b.flow("bad", [z, b.s("ooa.file/delete", "del", {"path": "$zip_file"})])


def loop_over_input(b):
    body = [b.s("ooa.pdf/extract_text", "read", {"path": "$server"}, {"text": "text"}), b.log("${text}")]
    return b.flow("bad", [b.loop(b.inp("print_servers", "x"), "server", body, "each")])


def unused_item(b):
    lst = b.s("ooa.file/list", "list", {"folder": b.inp("folder", "f"), "pattern": "*.pdf"}, {"files": "files"})
    body = [b.s("ooa.pdf/extract_text", "read", {"path": b.inp("pdf_path", "p")}, {"text": "text"}), b.log("${text}")]
    return b.flow("bad", [lst, b.loop("$files", "file", body, "each", "String")])


def xlsx_as_text(b):
    rd = b.s("ooa.file/read_text", "read", {"path": b.inp("orders_path", "orders", ext="xlsx")}, {"text": "text"})
    return b.flow("bad", [rd, b.log("${text}")])


def unwired_filter(b):
    rd = b.s("ooa.csv/read", "read", {"path": b.inp("csv_path", "c", ext="csv")}, {"table": "rows"})
    flt = b.s("ooa.datatable/filter", "f", {"table": "$table", "column": "Status", "operator": "eq", "value": "Unpaid"},
              {"table": "unpaid"})
    return b.flow("bad", [rd, flt, b.s("ooa.csv/write", "w", {"table": "$unpaid", "path": b.inp("out", "o")})])


def list_into_filter(b):
    rd = b.s("ooa.csv/read", "read", {"path": b.inp("csv_path", "c", ext="csv")}, {"table": "rows"})
    rec = b.s("ooa.datatable/to_records", "r", {"table": "$rows"}, {"records": "recs"})
    flt = b.s("ooa.datatable/filter", "f", {"table": "$recs", "column": "Status", "operator": "eq", "value": "Unpaid"},
              {"table": "unpaid"})
    return b.flow("bad", [rd, rec, flt, b.s("ooa.csv/write", "w", {"table": "$unpaid", "path": b.inp("out", "o")})])


def garbage_literal(b):
    rd = b.s("ooa.csv/read", "read", {"path": b.inp("csv_path", "c", ext="csv")}, {"table": "rows"})
    flt = b.s("ooa.datatable/filter", "f", {"table": "$rows", "column": "firststop", "operator": "eq", "value": "Unpaid"},
              {"table": "unpaid"})
    return b.flow("bad", [rd, flt, b.s("ooa.csv/write", "w", {"table": "$unpaid", "path": b.inp("out", "o")})])


def dead_output(b):
    rd = b.s("ooa.csv/read", "read", {"path": b.inp("csv_path", "c", ext="csv")}, {"table": "rows", "row_count": "n"})
    return b.flow("bad", [rd, b.s("ooa.csv/write", "w", {"table": "$rows", "path": b.inp("out", "o")})])


def delete_bak(b):
    f = b.inp("audit_folder", "Audit")
    lst = b.s("ooa.file/list", "list", {"folder": f, "pattern": "*.bak", "older_than_days": 180}, {"files": "old_files"})
    body = [b.s("ooa.file/delete", "del", {"path": "$file"})]
    return b.flow("x", [lst, b.loop("$old_files", "file", body, "each", "String")])


def flow_of(build):
    b = G.StrictBuilder(CAT)
    return build(b)


def scope_widened():
    """the post-repair guard: a fixer that widens a delete's pattern changes scope_of"""
    f = flow_of(delete_bak)
    before = G.scope_of(f)
    f["steps"][0]["args"]["pattern"] = "*"
    ok = before is not None and G.scope_of(f) != before and G.scope_of(flow_of(lambda b: b.flow("n", [b.log("hi")]))) is None
    print(("PASS " if ok else "FAIL ") + "grounding fix widening a delete pattern is detected")
    return ok


R_ZIP = "Zip the Logs folder to a backup, then delete .log files in Logs older than 30 days"
R_CSV = "Read the orders CSV, keep only rows where Status is Unpaid and save them to a new CSV"
ok = all([
    expect("correct zip + delete passes", R_ZIP, good, None),
    expect("delete aimed at the new zip", R_ZIP, delete_the_zip, "just made"),
    expect("loop over an unrelated input", "For each PDF read the text and log it", loop_over_input, "no earlier step produced"),
    expect("loop item never used", "For each PDF read the text and log it", unused_item, "never used"),
    expect(".xlsx read with file/read_text", "Read orders.xlsx and log it", xlsx_as_text, "reads a .xlsx"),
    expect("filter reads an unwired table", R_CSV, unwired_filter, "undeclared reads"),
    expect("List fed into filter", R_CSV, list_into_filter, "needs a Table"),
    expect("garbage column name", R_CSV, garbage_literal, "not in the request"),
    expect("unused output", R_CSV, dead_output, "never used"),
    expect("delete not asked for", "Zip the Logs folder to a backup", good, "does not ask"),
    expect("delete *.bak when the request only says backup files", "Clean up Audit: remove backup files more than 180 days old",
           delete_bak, "never names .bak"),
    expect("delete *.bak when the request names .bak files", "Clean up Audit: remove backup (.bak) files more than 180 days old",
           delete_bak, None),
    scope_widened(),
])
sys.exit(0 if ok else 1)
