"""companion_hints: glue actions people do not say are offered; plain requests get none.
Run: python test_companion_hints.py (or pytest)."""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import companion_hints as CH

CAT = {}
for line in open(os.path.join(HERE, "../data/catalog/catalog.jsonl"), encoding="utf-8"):
    e = json.loads(line)
    CAT[e["id"]] = e


def test_each_row_of_a_table_offers_to_records():
    h = CH.hints("Read the CSV and for each customer send a reminder", ["ooa.csv/read", "ooa.email/send"], CAT)
    assert "ooa.datatable/to_records" in h


def test_no_table_no_to_records():
    assert "ooa.datatable/to_records" not in CH.hints("For each file in a list, move it", ["ooa.file/move"], CAT)


def test_dates_offer_now_parse_and_difference():
    h = CH.hints("Mark every quote whose valid-until date is older than today as expired", [], CAT)
    assert {"ooa.datetime/now", "ooa.datetime/parse", "ooa.datetime/difference"} <= set(h)


def test_working_days():
    h = CH.hints("Each phase ends a number of working days after kickoff: add 5 working days to the start date", [], CAT)
    assert "ooa.datetime/add_working_days" in h


def test_mailbox_and_database_connect():
    assert "ooa.email/connect" in CH.hints("Go through the unread emails in the AP inbox", ["ooa.email/list"], CAT)
    assert "ooa.database/connect" in CH.hints("Update each payment in the payments database",
                                              ["ooa.database/execute"], CAT)


def test_plain_requests_get_nothing_and_shown_ones_are_not_repeated():
    assert CH.hints("Create a Word document and add a paragraph to it", ["ooa.word/create_document"], CAT) == []
    assert CH.hints("Go through the unread emails", ["ooa.email/connect"], CAT) == []


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_")]
    for t in tests:
        t()
    print(f"ALL {len(tests)} COMPANION HINT TESTS PASSED")
