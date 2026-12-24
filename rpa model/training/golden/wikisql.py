"""WikiSQL (Salesforce, BSD-3-Clause): crowd workers' questions and the SQL they were written for.

The official release (data.tar.bz2) is read in memory: nothing is unpacked or run. Its queries are index triples
(selected column, aggregate, conditions); here they become SQL with quoted column names, and each one is run with
sqlite3 against its own table. A row is kept only when the query returns something, every condition value is said in
the question, the question's wording agrees with the aggregate, and nothing suggests the table or the question is
about named people (the repository takes no personal names).
"""
import collections
import json
import re
import sqlite3
import tarfile

AGG = ["", "MAX", "MIN", "COUNT", "SUM", "AVG"]
OPS = ["=", ">", "<"]

# a column about people, so its values (or the question's) are likely personal names
PERSON_HEADER = re.compile(
    r"player|name|driver|rider|winn|champion|runner|coach|captain|manager|artist|actor|actress|direct|writ|author|"
    r"candidate|incumbent|member|president|governor|minister|mayor|senator|represent|leader|host|judge|jockey|"
    r"trainer|pilot|golfer|boxer|opponent|athlete|swimmer|skater|wrestler|perform|sing|compos|produc|design|present|"
    r"contestant|guest|star\b|character|cast|voice|develop|owner|bishop|king|queen|monarch|success|predecessor|"
    r"officer|referee|umpire|music|band\b|who|scorer|narrator|editor|anchor|partner|recipient|nominee|skipper|"
    r"lead|skip\b|second|third|fourth|couple|celebrity|professional|mvp|person|people\b|head\b|chair|deputy|"
    r"rikishi|elector|victim|accused|inventor|architect|founder|holder|nickname|surname|horse|sire|dam\b|"
    r"delegate|ticket|sponsor|replaced|eliminat|remix|vacator|block [a-z]\b|"
    r"high (?:points|rebounds)|leading|\((?:D|R|I)\)|^(?:democrat|republican):|"
    r"rec\b|assist|wicket|bowler|batsman|goalie|goaltender|pitcher|quarterback|fighter|model|host|dancer|"
    r"choreograph|painter|photograph|interview|peer|regent|prince|princess|emperor|ruler|consort|spouse|wife|"
    r"husband|father|mother|son\b|daughter|child|heir|title holder|defeated|loser|mc\b|crew|pick\b|result\b", re.I)
# tables whose headers or cells are people's names (surnames as column titles, brackets of competitors), found by reading
# the built rows; listed by id so no name is written here
PEOPLE_TABLES = frozenset("""1-25390694-2 2-15684434-4 1-1818471-1 2-10073937-1 2-1775854-1 2-11447995-2 2-14653751-2
1-13608101-1 1-1733457-1 2-15124982-1 2-11934531-3 2-15638491-1 2-11934531-7 1-2803106-1 1-17538810-10 1-159614-2
1-19681738-1 1-19398910-4""".split())
PITCHER_HEADER = re.compile(r"(?:winning |losing )?(?:loss|win|save|decision|loser|opponents?|pitcher)s?", re.I)
# columns whose cells are people, and columns whose cells are places or teams: what the tables themselves say a word is
PEOPLE_CELLS = re.compile(r"player|driver|rider|actor|actress|artist|coach|jockey|golfer|winner|captain|director|"
                          r"writer|candidate|incumbent|champion|manager|athlete|president|name", re.I)
PLACE_CELLS = re.compile(r"venue|city|location|country|team|nation|stadium|school|college|state|district|county|club|"
                         r"event|tournament|circuit|track|language|province|town|region|ground|arena|course", re.I)
OTHER_NAME = re.compile(r"(?:film|team|school|station|ship|class|course|circuit|venue|episode|album|song|track|stadium|"
                        r"event|tournament|series|show|game|club|constructor|model|park)\s*name|name of (?:the )?"
                        r"(?:film|team|school|station|ship|event|episode)", re.I)
COMPARE = {1: r"\b(?:more|greater|larger|bigger|over|above|after|higher|exceed\w*|later|at least)\b|>",
           2: r"\b(?:less|fewer|smaller|under|below|before|lower|earlier|shorter|prior)\b|<"}
# "5 or more" is >=, which the release has no operator for, so its > or < does not answer the question
INCLUSIVE = re.compile(r"\bor (?:more|less|fewer|higher|lower|greater|larger|smaller|above|below|over|under)\b|[<>]=|"
                       r"\b(?:no|not) (?:more|less|fewer) than\b|\b(?:at least|at most) \d|\band (?:above|over|under|below)\b", re.I)
WORD = re.compile(r"[A-Za-z]{3,}")
CAP_PAIR = re.compile(r"\b[A-Z][a-z'’-]+\.?\s+(?:(?:[A-Z]\.|de|van|von|da|del|di|le|la)\s+)?[A-Z][a-z'’-]+")
INITIAL = re.compile(r"\b[A-Z]\.\s*[A-Z][a-z]")
AGG_WORDS = {
    1: r"\b(?:highest|most|max\w*|larg\w*|latest|biggest|top|greatest|best|last|newest)\b",
    2: r"\b(?:lowest|least|small\w*|fewest|min\w*|earliest|first|bottom|oldest|worst)\b",
    3: r"\b(?:how many|number of|count|total number|amount of)\b",
    4: r"\b(?:sum|total|combined|altogether|how many|how much)\b",
    5: r"\b(?:average|avg|mean)\b",
}
ANY_AGG = re.compile(r"\b(?:average|avg|sum of|total number|number of|how many|highest|lowest|fewest|most|least|"
                     r"maximum|minimum)\b", re.I)
NUMBER = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?")


def quote(name):
    return '"' + str(name).replace('"', '""') + '"'


def table_name(table_id):
    return "table_" + str(table_id).replace("-", "_")      # the name the official .db files use


def number(v):
    """v as int / float when it is one plain number ('1,234' too), else None."""
    if isinstance(v, (int, float)):
        f = float(v)
    else:
        s = str(v).strip()
        if not NUMBER.fullmatch(s):
            return None
        f = float(s.replace(",", ""))
    return int(f) if f.is_integer() and abs(f) < 1e15 else f


def literal(v):
    return str(v) if isinstance(v, (int, float)) else "'" + v.replace("'", "''") + "'"


def squash(s):
    return " ".join(str(s).split()).casefold()


def said(value, question):
    return re.search(r"(?<![\w.])" + re.escape(squash(value)) + r"(?![\w]|\.\d)", squash(question)) is not None


def connect(table):
    """An in-memory database holding one table, or None when its header cannot name columns."""
    header = table["header"]
    low = [h.casefold() for h in header]
    if len(set(low)) != len(low) or any(not h.strip() or h != " ".join(h.split()) for h in header):
        return None
    types = ["REAL" if t == "real" else "TEXT" for t in table["types"]]
    db = sqlite3.connect(":memory:")
    name = quote(table_name(table["id"]))
    db.execute(f"CREATE TABLE {name} ({', '.join(f'{quote(h)} {t}' for h, t in zip(header, types))})")
    rows = [[number(v) if t == "REAL" and number(v) is not None else v for v, t in zip(r, types)]
            for r in table["rows"] if len(r) == len(header)]
    db.executemany(f"INSERT INTO {name} VALUES ({', '.join('?' * len(header))})", rows)
    return db


def name_words(tables, questions):
    """Words (casefold) that the tables use mostly for people; ordinary lowercase words of the questions left out."""
    people, places, plain = collections.Counter(), collections.Counter(), collections.Counter()
    for t in tables:
        for j, h in enumerate(t["header"]):
            into = people if PEOPLE_CELLS.search(h) and not OTHER_NAME.search(h) else \
                places if PLACE_CELLS.search(h) else None
            if into is not None:
                for r in t["rows"]:
                    if len(r) > j and isinstance(r[j], str):
                        into.update(w.casefold() for w in WORD.findall(r[j]) if w[0].isupper())
    for q in questions:
        plain.update(w for w in WORD.findall(q) if w.islower())
    return {w for w, n in people.items() if n >= 3 and n > places[w] and plain[w] < 20}


def build(question, query, table, db, names=frozenset()):
    """(SQL, "") for a row that passes, else (None, why)."""
    header, types = table["header"], table["types"]
    if table["id"] in PEOPLE_TABLES:
        return None, "about_people"
    q = " ".join(question.split())
    sel, agg, conds = query["sel"], query["agg"], query["conds"]
    if not 5 <= len(q.split()) <= 40 or not q.isascii():
        return None, "question_shape"
    if not conds or len({c[0] for c in conds}) != len(conds):
        return None, "conditions"
    used = [header[sel]] + [header[c[0]] for c in conds]
    if any(PERSON_HEADER.search(h) for h in used) or re.search(r"\bwho(?:se|m)?\b", q, re.I):
        return None, "about_people"
    if any(PITCHER_HEADER.fullmatch(h.strip()) for h in used):
        return None, "about_people"
    said_words = q.casefold()
    for h in header:
        said_words = said_words.replace(h.casefold(), " ")
    if names and any(w in names for w in WORD.findall(said_words + " " + " ".join(
            c[2].casefold() for c in conds if isinstance(c[2], str)))):
        return None, "name_word"
    body = q.split(" ", 1)[1]
    for h in sorted(header, key=len, reverse=True):
        body = re.sub(re.escape(h), " ", body, flags=re.I)
    if CAP_PAIR.search(body) or INITIAL.search(q) or \
            any(isinstance(c[2], str) and (CAP_PAIR.search(c[2].title() if c[2].isupper() else c[2])
                                           or INITIAL.search(c[2])) for c in conds):
        return None, "possible_name"
    if agg and not re.search(AGG_WORDS[agg], q, re.I):
        return None, "aggregate_wording"
    if not agg and ANY_AGG.search(body if q.split()[0].lower() != "how" else q) and \
            not ANY_AGG.search(" ".join(used)):
        return None, "aggregate_wording"
    if agg == 3 and types[sel] == "real":
        return None, "count_of_a_number"
    if any(op in COMPARE and not re.search(COMPARE[op], q, re.I) for _, op, _ in conds):
        return None, "comparison_wording"
    if any(op in COMPARE for _, op, _ in conds) and INCLUSIVE.search(q):
        return None, "comparison_wording"
    if agg in (1, 2, 4, 5) and types[sel] != "real":
        return None, "aggregate_on_text"
    stems = [w[:4] for w in re.findall(r"[a-z0-9]+", header[sel].casefold()) if len(w) > 2]
    if agg != 3 and not any(re.search(r"\b" + re.escape(s), q, re.I) for s in stems):
        return None, "selected_column_not_said"
    where = []
    for col, op, value in conds:
        if op > 2 or not said(value, q):
            return None, "value_not_said"
        h = header[col]
        if types[col] == "real":
            v = number(value)
            if v is None:
                return None, "value_not_a_number"
        else:
            if op:
                return None, "order_on_text"
            cells = [str(r[col]) for r in table["rows"] if squash(r[col]) == squash(value)]
            if not cells:
                return None, "value_not_in_table"
            v = cells[0]                                    # the table's own spelling, so the query finds it
            if CAP_PAIR.search(v) or INITIAL.search(v):     # a lowercase question hides a name; the table does not
                return None, "possible_name"
        where.append(f"{quote(h)} {OPS[op]} {literal(v)}")
    what = quote(header[sel])
    if agg:
        what = f"{AGG[agg]}({what})"
    sql = f"SELECT {what} FROM {quote(table_name(table['id']))} WHERE {' AND '.join(where)}"
    try:
        got = db.execute(sql).fetchall()
    except sqlite3.Error:
        return None, "sql_fails"
    if not got or all(x[0] in (None, "") for x in got) or (agg == 3 and got[0][0] == 0):
        return None, "empty_result"
    return sql, ""


def records(path, split="train"):
    """(line number, question, table id, SQL or None, why) for each row of one split of the release."""
    with tarfile.open(path, "r:bz2") as tar:
        def lines(name):
            member = tar.getmember(name)
            if not member.isfile():
                raise ValueError(f"{name} is not a file")
            return [json.loads(x) for x in tar.extractfile(member).read().decode("utf-8").splitlines() if x.strip()]
        rows = lines(f"data/{split}.jsonl")
        tables = {t["id"]: t for t in lines(f"data/{split}.tables.jsonl")}
    names = name_words(tables.values(), [r["question"] for r in rows])
    dbs = {}
    for i, r in enumerate(rows):
        tid = r["table_id"]
        t = tables[tid]
        if tid not in dbs:
            dbs[tid] = connect(t)
        if dbs[tid] is None:
            yield i, r["question"], tid, None, "bad_header"
            continue
        sql, why = build(r["question"], r["sql"], t, dbs[tid], names)
        yield i, r["question"], tid, sql, why
