"""Web, REST and database sources: data that comes from a URL, a web page, an API or a SQL database, read with the right
reader, filtered / summed / grouped, written to a file and sent on.

Teaches: a download's output path feeds the reader that fits its type (csv/read, excel/open + get_all_cells,
pdf/extract_tables); a web value read with a selector named in the request lands in the named cell; a SQL query built
from the request ("yesterday", "last 7 days", "only Unpaid", with the table, date column and status column named) whose
row_count decides between "write + email" and an "email a no-data note"; loops over query results / API records with a
real test on a field; retries (step retry, or a times-loop with try / set a flag / break / delay, then a branch on the
flag), polling an export job until it is ready, waiting for a file, and checking a host before downloading."""
import re

from gen_targeted import pick, style, snake, PEOPLE
from dataflow_families import format_phrases as FP   # OOA_DISJOINT_FORMATS (off: not read)

# ------------------------------------------------------------------------------------------------------------- slots

HOSTS = ["reports.northwind.local", "portal.acme-supply.com", "data.contoso.in", "files.globex.net", "erp.initech.co",
         "exports.fabrikam.com", "intranet.mycompany.com", "bi.tailspin.io", "share.vertex-labs.com", "mis.sunrisetraders.in"]
DL_DIRS = ["exports", "reports", "downloads", "feeds", "api/v1/export", "files", "shared/data", "reports/daily"]
# items, singular, id column, numeric column, group column, status column, status words, thresholds, table, date column,
# who usually gets the report
DATA = [
    dict(items="orders", one="order", id="Order No", num="Amount", grp="Region", st="Status", words=["Pending", "Shipped", "Cancelled", "On Hold"],
         th=[500, 1000, 2500, 5000, 10000], tbl="orders", date="order_date",
         to=["the sales team", "the operations lead", "my manager", "Priya", "John"]),
    dict(items="invoices", one="invoice", id="Invoice No", num="Balance", grp="Customer", st="Status", words=["Unpaid", "Overdue", "Disputed", "Paid"],
         th=[1000, 5000, 20000, 50000], tbl="invoices", date="invoice_date",
         to=["the accounts team", "the finance team", "the auditors", "Rahul", "my manager"]),
    dict(items="stock items", one="stock item", id="SKU", num="Quantity", grp="Warehouse", st="Stock Status", words=["Low", "Out of Stock", "Reorder"],
         th=[10, 20, 50, 100], tbl="inventory", date="updated_at",
         to=["procurement", "the operations lead", "John", "my manager"]),
    dict(items="tickets", one="ticket", id="Ticket ID", num="Hours Open", grp="Assignee", st="Priority", words=["High", "Critical", "Escalated"],
         th=[24, 48, 72], tbl="tickets", date="created_at",
         to=["the IT helpdesk", "the operations lead", "my manager", "Rahul"]),
    dict(items="expenses", one="expense", id="Claim No", num="Amount", grp="Department", st="Approval", words=["Rejected", "Pending", "Approved"],
         th=[200, 500, 1500, 3000], tbl="expenses", date="expense_date",
         to=["the finance team", "the accounts team", "the auditors", "my manager", "the HR team"]),
    dict(items="payments", one="payment", id="Payment ID", num="Amount", grp="Bank", st="Result", words=["Failed", "Pending", "Reversed"],
         th=[1000, 10000, 25000], tbl="payments", date="payment_date",
         to=["the finance team", "the accounts team", "my boss", "Priya"]),
    dict(items="leads", one="lead", id="Lead ID", num="Deal Value", grp="Owner", st="Stage", words=["New", "Hot", "Qualified"],
         th=[5000, 15000, 50000], tbl="leads", date="created_on",
         to=["the sales team", "my boss", "my manager", "John"]),
    dict(items="shipments", one="shipment", id="Tracking No", num="Weight", grp="Carrier", st="Delivery Status", words=["Delayed", "Lost", "Returned"],
         th=[50, 100, 500], tbl="shipments", date="ship_date",
         to=["the operations lead", "the client", "my manager", "Priya"]),
]
DB_KINDS = [("sqlserver", ["our SQL Server", "the SQL Server database", "the MSSQL db"]),
            ("mysql", ["the MySQL database", "our MySQL db"]),
            ("postgresql", ["the Postgres database", "our PostgreSQL db"]),
            ("oracle", ["the Oracle database", "our Oracle DB"])]
OUT_FOLDERS = ["Reports", "Exports", "Month End", "Shared", "Processed", "Daily Reports", "Finance"]
_PEOPLE = dict(PEOPLE)


def _who(rng, names):
    """A recipient that fits the data: (text for the request, input name, input description)."""
    p = rng.choice(names)
    return p, snake(p.replace("the ", "").replace("my ", "")) + "_email", _PEOPLE.get(p, f"Email address of {p}.")


def _vocab():
    v = set(OUT_FOLDERS) | {"MySQL", "PostgreSQL", "Postgres", "SQL Server", "MSSQL", "Oracle", "Priya", "Rahul", "John",
                            "Excel", "CSV", "PDF", "API"}
    for d in DATA:
        v |= {d["num"], d["grp"], d["st"], d["id"], d["items"].title(), *d["words"]}
    return v


_VOCAB = _vocab()


def _style(core, rng, hing, lits=()):
    """style() with the literals (columns, status words, sheets, folders, cells, database names) kept exactly as written:
    they are swapped for placeholders, so neither the lowercase register nor a typo can touch them."""
    words = sorted(_VOCAB | {x for x in lits if isinstance(x, str) and x}, key=len, reverse=True)
    pat = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(re.escape(w) for w in words) + r")(?![A-Za-z0-9_])")
    keep = []

    def rep(m):
        keep.append(m.group(0))
        return f"§{len(keep) - 1}§"
    r = style(pat.sub(rep, core), rng, [pat.sub(rep, h) for h in hing])
    r = re.sub(r"§(\d+)§", lambda m: keep[int(m.group(1))], r)
    if r.endswith(", every morning"):            # the flows build no schedule
        r = r[:-len(", every morning")]
    return r


def fld(col, var="row"):
    """A record field in a condition: $row.Amount, or $row['Hours Open'] when the name has a space."""
    return f"${var}." + col if " " not in col else f"${var}['" + col + "']"


def tpl(col, var="row"):
    """A record field inside text: ${row.Amount}, or ${row['Hours Open']}."""
    return "${" + var + "." + col + "}" if " " not in col else "${" + var + "['" + col + "']}"


def _url(rng, ext, d):
    """A download address whose file name says what is in it (orders_daily.csv holds orders)."""
    t = d["tbl"]
    name = rng.choice([t, f"{t}_daily", f"{t}_latest", f"{t}_export", f"{t}_report", f"all_{t}"])
    return f"https://{rng.choice(HOSTS)}/{rng.choice(DL_DIRS)}/{name}.{ext}"


def _site_url(rng, page=None):
    return f"https://{rng.choice(HOSTS)}/" + (page if page is not None else rng.choice(
        ["", "dashboard", "rates", "status", "live", "markets", "home", "inventory", "tracking", "board"]))


def _mail(b, to, subject, attach=None, body=None, desc=None):
    a = {"to": to, "subject": subject}
    if attach:
        a["attachments"] = attach
    if body:
        a["body"] = body
    return b.s("ooa.email/send", desc or "Send the email", a)


def _db_connect(b, kind):
    return b.s("ooa.database/connect", "Connect to the database",
               {"database_type": kind, "server": b.inp("db_server", "Database server."), "database": b.inp("db_name", "Database name."),
                "user": b.inp("db_user", "Database user."), "password": b.inp("db_password", "Database password.", "Credential")})


def _read_by_type(b, rng, ext, path, d, label="the file"):
    """Steps that turn a file of this type into the table 'data'; returns (steps, note for the request, sheet)."""
    if ext == "csv":
        return [b.s("ooa.csv/read", f"Read {label}", {"path": path}, {"table": "data"})], "", None
    if ext == "xlsx":
        sheet = rng.choice([None, None, "Sheet1", "Data", d["items"].title(), "Export"])
        ga = {"sheet": sheet} if sheet else {}
        st = [b.s("ooa.excel/open", f"Open {label}", {"path": path, "read_only": True}),
              b.s("ooa.excel/get_all_cells", "Read the sheet as a table", ga, {"table": "data"}),
              b.s("ooa.excel/close", "Close the workbook", {"save": False})]
        return st, (f" (sheet {sheet})" if sheet else ""), sheet
    return [b.s("ooa.pdf/extract_tables", f"Read the table in {label}", {"path": path, "merge_across_pages": True}, {"table": "data"})], "", None


def _lits(d, *more):
    return [d["num"], d["st"], d["grp"], d["id"], *d["words"], *[m for m in more if isinstance(m, str)]]


# ---------------------------------------------------------------------------------- 1. download -> read -> email

def f_download_process_email(B, rng):
    b = B()
    d = rng.choice(DATA)
    ext = rng.choices(["csv", "xlsx", "pdf"], [5, 3, 3])[0]
    url = _url(rng, ext, d)
    who, var, desc = _who(rng, d["to"])
    b.inp(var, desc)
    save = b.inp("download_path", f"Where to save the downloaded .{ext} file.", ext=ext)
    use_rest = rng.random() < 0.55
    token = use_rest and rng.random() < 0.4
    if use_rest:
        a = {"url": url, "path": save, "overwrite": True}
        if token:
            a["bearer_token"] = b.inp("api_token", "API token.", "Credential")
        dl = b.s("ooa.rest/download_file", "Download the file", a, {"path": "report_file"}, ext=ext)
    else:
        dl = b.s("ooa.browser/download_url", "Download the file", {"url": url, "save_to": save, "overwrite": True},
                 {"path": "report_file"}, ext=ext)
    retry = rng.random() < 0.35
    tries = rng.choice([2, 3, 5])
    if retry:
        b.retry(dl, tries, rng.choice([30000, 60000, 120000]))
    steps = [dl]
    rd, sheet_note, sheet = _read_by_type(b, rng, ext, "$report_file", d, "the downloaded file")
    steps += rd
    op = rng.choice(["over", "status", "group", "sort"])
    count_var = None
    if op == "over":
        th = rng.choice(d["th"])
        steps.append(b.s("ooa.datatable/filter", f"Keep {d['items']} with {d['num']} over {th}",
                         {"table": "$data", "column": d["num"], "operator": "gt", "value": th}, {"table": "result", "count": "matches"}))
        count_var = "matches"
        what = rng.choice([f"keep only the rows where {d['num']} is more than {th}", f"filter it to {d['items']} with {d['num']} above {th}",
                           f"pick out the {d['items']} whose {d['num']} is over {th}"])
        subj = rng.choice([f"{d['items'].capitalize()} over {th}", f"{d['items'].capitalize()} above {th} {d['num']}"])
    elif op == "status":
        w = rng.choice(d["words"])
        steps.append(b.s("ooa.datatable/filter", f"Keep the {w} {d['items']}",
                         {"table": "$data", "column": d["st"], "operator": "eq", "value": w}, {"table": "result", "count": "matches"}))
        count_var = "matches"
        what = rng.choice([f"keep only the rows where {d['st']} is {w}", f"filter out everything except {d['st']} = {w}",
                           f"pull just the {w} {d['items']} (the {d['st']} column)"])
        subj = rng.choice([f"{w} {d['items']}", f"{d['items'].capitalize()} - {w}"])
    elif op == "group":
        with_count = rng.random() < 0.4
        summ = {"Total": f"sum:{d['num']}"}
        if with_count:
            summ["Count"] = "count"
            what = rng.choice([f"make a summary of {d['num']} per {d['grp']} with a count", f"total {d['num']} by {d['grp']} and count the rows in each"])
        else:
            what = rng.choice([f"total the {d['num']} by {d['grp']}", f"group it by {d['grp']} and sum {d['num']}"])
        steps.append(b.s("ooa.datatable/aggregate", f"Total {d['num']} per {d['grp']}",
                         {"table": "$data", "group_by": [d["grp"]], "summaries": summ}, {"table": "result"}))
        subj = rng.choice([f"{d['num']} by {d['grp']}", f"{d['items'].capitalize()} summary per {d['grp']}"])
    else:
        steps.append(b.s("ooa.datatable/sort", f"Sort by {d['num']}, largest first",
                         {"table": "$data", "column": d["num"], "descending": True}, {"table": "result"}))
        what = rng.choice([f"sort it by {d['num']} from highest to lowest", f"order the rows by {d['num']} descending"])
        subj = rng.choice([f"{d['items'].capitalize()} by {d['num']}", f"{d['items'].capitalize()} report"])
    wout = rng.choice(["csv", "csv", "xlsx"])
    folder = rng.choice(OUT_FOLDERS)
    if wout == "csv":
        out = b.inp("output_path", f"The CSV file to write in {folder}.", ext="csv")
        steps.append(b.s("ooa.csv/write", "Write the result to CSV", {"table": "$result", "path": out}))
        if FP.on():
            wtxt = FP.csv_write(rng, "the result")[0] + f" in the {folder} folder"
        else:
            wtxt = rng.choice([f"save that as a CSV in {folder}", f"write the result to a csv file in the {folder} folder"])
    else:
        out = b.inp("output_path", f"The Excel file to create in {folder}.", ext="xlsx")
        steps += [b.s("ooa.excel/create_workbook", "Create the workbook", {"path": out, "overwrite": True}),
                  b.s("ooa.excel/write_table", "Write the result to the sheet", {"table": "$result"}),
                  b.s("ooa.excel/save", "Save the workbook", {}), b.s("ooa.excel/close", "Close the workbook", {})]
        wtxt = rng.choice([f"put the result in a new Excel workbook in {folder}", f"save it as an xlsx in {folder}"])
    body = f"Attached: {d['items']} from {url}" + (", ${" + count_var + "} rows." if count_var else ".")
    steps.append(_mail(b, "$" + var, subj, [out], body, f"Email the file to {who}"))
    kind = {"csv": "CSV", "xlsx": "Excel file", "pdf": "PDF"}[ext]
    rtxt = (f" (retry up to {tries} times if the download fails)" if retry else "")
    src = rng.choice([f"download the {d['items']} {kind} from {url}", f"grab the {d['items']} {kind} at {url}",
                      f"fetch the {d['items']} file {url}"])
    tokh = ""
    if token:
        src += rng.choice([" using our API token", " with the bearer token"])
        tokh = rng.choice([" (API token ke saath)", " bearer token laga ke"])
    src += rtxt                   # the retry clause sits right after the download it is about
    if ext == "pdf":
        src += rng.choice([", read the table inside the PDF", ", pull the table out of it"])
    core = pick(rng, [f"{src}{sheet_note}, {what}, {wtxt} and email it to {who}",
                      f"{src}{sheet_note}; then {what}; {wtxt}; finally mail it to {who} as an attachment",
                      f"{src}{sheet_note}, {what}, {wtxt}, and send that file to {who}"])
    hing = [f"{url} se {d['items']} ka {kind}{tokh} download karo{rtxt}{sheet_note}, {what}, {wtxt} aur {who} ko email kar do"]
    return _style(core, rng, hing, _lits(d, sheet)), b.flow(f"Download {d['items']} and email", steps)


# ------------------------------------------------------------------------------- 2. web value -> Excel cell

# what, selector, page, thresholds (None: text), alert direction, sheets, who to alert, words to look for in a text value
WEB_VALUES = [
    dict(what="USD to INR rate", sel="#usd-inr", page="rates", th=[83, 84, 85, 86], dir="both", sheets=["Rates", "FX"],
         to=["the finance team", "the accounts team", "my manager"]),
    dict(what="gold price", sel=".gold-price", page="markets", th=[6000, 6500, 7000, 7500], dir="both", sheets=["Prices", "Rates"],
         to=["the finance team", "my boss"]),
    dict(what="stock count", sel="#stock-count", page="inventory", th=[10, 25, 50, 100], dir="below", sheets=["Stock", "Tracker"],
         to=["procurement", "the operations lead"]),
    dict(what="queue length", sel="#queue-length", page="status", th=[50, 100, 200, 500], dir="above", sheets=["Queue", "Monitor", "Log"],
         to=["the IT helpdesk", "the operations lead"]),
    dict(what="fuel price", sel="#petrol-price", page="rates", th=[95, 100, 105, 110], dir="above", sheets=["Prices", "Daily"],
         to=["the finance team", "the operations lead"]),
    dict(what="open ticket count", sel="#open-tickets", page="board", th=[20, 50, 100, 200], dir="above", sheets=["Tickets", "Dashboard"],
         to=["the IT helpdesk", "my manager"]),
    dict(what="EUR rate", sel="td.eur-rate", page="rates", th=[88, 90, 92, 95], dir="both", sheets=["Rates", "FX"],
         to=["the finance team", "the accounts team"]),
    dict(what="index value", sel=".index-value", page="markets", th=[22000, 24000, 25000], dir="both", sheets=["Markets", "Daily"],
         to=["my boss", "the finance team"]),
    dict(what="order status", sel="span.order-status", page="tracking", th=None, sheets=["Tracker", "Orders"],
         to=["the sales team", "the client", "my manager"], words=["Delayed", "Cancelled", "On Hold"]),
    dict(what="server status", sel="div.status-text", page="status", th=None, sheets=["Monitor", "Log"],
         to=["the IT helpdesk", "the operations lead"], words=["Down", "Degraded", "Maintenance"]),
    dict(what="shipment ETA", sel="#eta", page="tracking", th=None, sheets=["Tracker", "Shipments"],
         to=["the client", "the operations lead"], words=["Delayed", "Unknown"]),
    dict(what="latest headline", sel="h1.headline", page="home", th=None, sheets=["News", "Daily"], to=["my boss"], words=None),
]
CELLS = ["B2", "C3", "D5", "B4", "E2", "C10", "F1", "B7"]


def f_web_value_to_excel(B, rng):
    b = B()
    v = rng.choice(WEB_VALUES)
    what, sel = v["what"], v["sel"]
    url = _site_url(rng, v["page"])
    cell = rng.choice(CELLS)
    sheet = rng.choice([None] + v["sheets"])
    wb = rng.choice([f"{what} log.xlsx", "daily tracker.xlsx", "dashboard.xlsx", "monitor.xlsx", f"{v['sheets'][0].lower()}.xlsx"])
    steps = [b.s("ooa.browser/open", "Open the page", {"url": url})]
    wait = rng.random() < 0.4
    if wait:
        steps.append(b.s("ooa.browser/wait_for", f"Wait for {sel} to show", {"selector": sel, "state": "visible", "timeout_ms": 30000}))
    steps.append(b.s("ooa.browser/get_text", f"Read the {what}", {"selector": sel}, {"text": "value_text"}))
    val = "$value_text"
    alert = None
    as_num = False
    if v["th"] and rng.random() < 0.5:
        # to_number only when an alert compares the value: a plain copy keeps the page text as it is
        steps.append(b.s("ooa.string/to_number", "Turn the text into a number", {"text": "$value_text", "ignore_currency": True},
                         {"result": "value"}))
        val = "$value"
        th = rng.choice(v["th"])
        who, var, desc = _who(rng, v["to"])
        b.inp(var, desc)
        above = v["dir"] == "above" or (v["dir"] == "both" and rng.random() < 0.5)
        word = "above" if above else "below"
        cond = rng.choice([f"$value {'>' if above else '<'} {th}",
                           {"condition": "ooa.number/compare", "args": {"value": "$value", "operator": "greater" if above else "less", "other": th}}])
        alert = (cond, who, var, f"if it is {word} {th}", f"{what[0].upper() + what[1:]} is {word} {th}",
                 f"The {what} on {url} is now ${{value}}.", f"If the {what} is {word} {th}")
    elif v["th"] and rng.random() < 0.3:
        as_num = True             # the request says to store it as a number
        steps.append(b.s("ooa.string/to_number", "Turn the text into a number", {"text": "$value_text", "ignore_currency": True},
                         {"result": "value"}))
        val = "$value"
    elif v["th"] is None and v.get("words") and rng.random() < 0.55:
        w = rng.choice(v["words"])
        who, var, desc = _who(rng, v["to"])
        b.inp(var, desc)
        cond = rng.choice([{"condition": "ooa.string/contains", "args": {"text": "$value_text", "find": w, "ignore_case": True}},
                           f"contains(lower($value_text), '{w.lower()}')"])
        alert = (cond, who, var, f"if it says {w}", f"{what[0].upper() + what[1:]}: {w}", f"The {what} on {url} says: ${{value_text}}",
                 f"If the {what} says {w}")
    sa = {"cell": cell, "value": val}
    if sheet:
        sa["sheet"] = sheet
    steps.append(b.s("ooa.excel/open", f"Open {wb}", {"path": b.inp("workbook_path", f"The {wb} workbook.", ext="xlsx")}))
    steps.append(b.s("ooa.excel/set_cell", f"Write the {what} in {cell}", sa))
    stamp = rng.random() < 0.4
    if stamp:
        nxt = chr(ord(cell[0]) + 1) + cell[1:]
        sb = {"cell": nxt, "value": "${sys.date}"}
        if sheet:
            sb["sheet"] = sheet
        steps.append(b.s("ooa.excel/set_cell", f"Write today's date in {nxt}", sb))
    steps += [b.s("ooa.excel/save", "Save the workbook", {}), b.s("ooa.excel/close", "Close the workbook", {})]
    if alert:
        cond, who, var, atxt, subj, body, cdesc = alert
        steps.append(b.if_(cond, [_mail(b, "$" + var, subj, body=body, desc=f"Alert {who}")], cdesc))
    steps.append(b.s("ooa.browser/close", "Close the browser", {}))
    where = f"cell {cell}" + (f" of the {sheet} sheet" if sheet else "") + f" in {wb}"
    where_h = where + (" me number ke roop me" if as_num else " me")
    if as_num:
        where += rng.choice([" as a number", " (stored as a number, not text)"])
    extra = ""
    if stamp:
        extra += f", put today's date in the cell next to it ({nxt})"
    if alert:
        extra += f", and {alert[3]} email {alert[1]}"
    w_ = " (wait for it to load)" if wait else ""
    core = pick(rng, [f"open {url}, read the {what} from the element {sel}{w_} and write it into {where}{extra}",
                      f"go to {url}, get the text of {sel} (the {what}){w_}, put it in {where}{extra}; save and close the workbook",
                      f"copy the {what} shown at {sel} on {url}{w_} into {where}{extra}, then close the browser"])
    hing = [f"{url} kholo, {sel} se {what} padho{w_} aur {where_h} likh do{extra}"]
    return _style(core, rng, hing, [cell, sheet, sel, nxt if stamp else None, *(v.get("words") or [])]), b.flow(f"Copy {what} to Excel", steps)


# ------------------------------------------------------------------------- 3. database period report

def f_db_period_report(B, rng):
    b = B()
    d = rng.choice(DATA)
    kind, names = rng.choice(DB_KINDS)
    dbname = rng.choice(names)
    who, var, desc = _who(rng, d["to"])
    b.inp(var, desc)
    period = rng.choice(["yesterday", "yesterday", "last 7 days", "last 30 days", "today"])
    # datetime/now is UTC and start_of only truncates it, so "today" must be built from the runner's LOCAL date:
    # format now as a local yyyy-MM-dd, then read that back as a zone-less midnight (the DB binds a wall-clock time)
    steps = [_db_connect(b, kind), b.s("ooa.datetime/now", "Get the current date and time", {}, {"value": "now"}),
             b.s("ooa.datetime/format", "Today's date where the robot runs",
                 {"value": "$now", "standard": "ISO_LOCAL_DATE", "time_zone": "local"}, {"text": "today_text"}),
             b.s("ooa.datetime/parse", "Midnight at the start of today (local time)",
                 {"text": "$today_text", "standard": "ISO_LOCAL_DATE", "time_zone": "UTC"}, {"value": "today_start"})]
    col = d["date"]
    if period == "yesterday":
        steps.append(b.s("ooa.datetime/subtract", "Go back one day", {"value": "$today_start", "amount": 1, "unit": "days"}, {"result": "since"}))
        where, params = f"{col} >= ? AND {col} < ?", ["$since", "$today_start"]
    elif period == "today":
        where, params = f"{col} >= ?", ["$today_start"]
    else:
        n = 7 if "7" in period else 30
        steps.append(b.s("ooa.datetime/subtract", f"Go back {n} days", {"value": "$today_start", "amount": n, "unit": "days"}, {"result": "since"}))
        where, params = f"{col} >= ?", ["$since"]
    status = rng.choice([None, None] + d["words"])
    stcol = snake(d["st"])
    if status:
        where += f" AND {stcol} = '{status}'"
    sql = f"SELECT * FROM {d['tbl']} WHERE {where}"
    ptxt = {"yesterday": "yesterday's", "today": "today's", "last 7 days": "the last 7 days of", "last 30 days": "the last 30 days of"}[period]
    pfor = {"yesterday": "yesterday", "today": "today", "last 7 days": "the last 7 days", "last 30 days": "the last 30 days"}[period]
    q = b.s("ooa.database/query", f"Read {ptxt} {d['items']}", {"sql": sql, "parameters": params}, {"table": "rows", "row_count": "row_count"})
    steps.append(q)
    folder = rng.choice(OUT_FOLDERS)
    rp = b.inp("report_path", f"The Excel report to create in {folder}.", ext="xlsx")
    total = rng.random() < 0.4
    numcol = snake(d["num"])          # a DB result has the table's own column names (hours_open, not Hours Open)
    yes = []
    if total:
        yes.append(b.s("ooa.datatable/sum_column", f"Add up {numcol}", {"table": "$rows", "column": numcol}, {"total": "total"}))
    yes += [b.s("ooa.excel/create_workbook", "Create the report workbook", {"path": rp, "overwrite": True}),
            b.s("ooa.excel/write_table", "Write the rows", {"table": "$rows"}),
            b.s("ooa.excel/save", "Save the workbook", {}), b.s("ooa.excel/close", "Close the workbook", {})]
    st = f"{status} " if status else ""
    body = f"{period.capitalize()}: ${{row_count}} {st}{d['items']}" + (f", total {numcol} ${{total}}." if total else ".")
    subj = rng.choice([f"{st}{d['items'].capitalize()} - {period}", f"{d['items'].capitalize()} report ({period})",
                       f"{ptxt[0].upper() + ptxt[1:]} {st}{d['items']}"])
    yes.append(_mail(b, "$" + var, subj, [rp], body, f"Email the report to {who}"))
    no = [_mail(b, "$" + var, f"No {st}{d['items']} - {period}", body=f"There were no {st}{d['items']} for {pfor}.",
                desc=f"Tell {who} there was no data")]
    nolog = rng.random() < 0.4
    if nolog:
        no.insert(0, b.log(f"No {d['items']} found for {pfor}", "Log that there is no data"))
    cond = rng.choice(["$row_count > 0", {"condition": "ooa.number/compare", "args": {"value": "$row_count", "operator": "greater", "other": 0}}])
    node = b.if_(cond, yes, "If the query returned rows", no)
    guard = rng.random() < 0.3
    if guard:
        steps.remove(q)
        steps.append(b.try_([q, node], [b.log("Report failed: ${error_message}", "Log the error", "error"),
                                        _mail(b, "$" + var, f"{d['items'].capitalize()} report failed", body="The query failed: ${error_message}",
                                              desc=f"Tell {who} it failed")], "Run the report, catch errors"))
    else:
        steps.append(node)
    steps.append(b.s("ooa.database/disconnect", "Disconnect from the database", {}))
    stxt = f" where {stcol} is {status}" if status else ""
    src = rng.choice([f"from the {d['tbl']} table (by {col})", f"from the {d['tbl']} table using the {col} column",
                      f"out of the {d['tbl']} table, going by {col}"])
    tt = (f" with the total {numcol} in the mail" if total else "") + (f" (and if the query errors out, log the error and email {who} about it)" if guard else "")
    lg = "log it and " if nolog else ""
    core = pick(rng, [f"connect to {dbname}, pull {ptxt} {d['items']} {src}{stxt}, and if there are any put them in an Excel file in {folder} and email it to {who}{tt}; if there are none just {lg}email {who} that there was no data",
                      f"query {dbname} for {ptxt} {d['items']} {src}{stxt}; when rows come back write them to an xlsx in {folder} and mail it to {who}{tt}, otherwise {lg}send {who} a short no-data note",
                      f"get {ptxt} {d['items']} out of {dbname} ({d['tbl']} table, date column {col}){stxt}. If the query returns rows, save them to Excel in {folder} and send that to {who}{tt}. If nothing came back, {lg}email {who} saying so. Close the connection at the end"])
    hing = [f"{dbname} ke {d['tbl']} table se {ptxt} {d['items']} nikaalo ({col} ke hisaab se){stxt}, agar rows mile to Excel me daal ke {who} ko bhejo{tt}, warna {'log karo aur ' if nolog else ''}{who} ko bata do ki data nahi hai"]
    return _style(core, rng, hing, _lits(d, status, d["tbl"], col, numcol)), b.flow(f"{period.capitalize()} {d['items']} report", steps)


# ------------------------------------------------------------------------------ 4. web table -> CSV

def _table_sels(d):
    """Selectors that either name the data (table.orders for orders) or are neutral, never another entity."""
    t = d["tbl"].replace("_", "-")
    return [f"table.{t}", f"#{t}-table", f"table#{t}", "#results table", "table.data-grid", "div.report table", "#main-grid"]


def f_web_table_to_csv(B, rng):
    b = B()
    d = rng.choice(DATA)
    url = _site_url(rng)
    sel = rng.choice(_table_sels(d))
    folder = rng.choice(OUT_FOLDERS)
    steps = [b.s("ooa.browser/open", "Open the page", {"url": url})]
    wait = rng.random() < 0.35
    if wait:
        steps.append(b.s("ooa.browser/wait_for", "Wait for the table to load", {"selector": sel, "state": "visible", "timeout_ms": 30000}))
    ex = b.s("ooa.browser/extract_table", f"Read the {d['items']} table ({sel})", {"selector": sel}, {"table": "web_table"})
    retry = rng.random() < 0.3
    if retry:
        b.retry(ex, 3, 10000)
    steps.append(ex)
    steps.append(b.s("ooa.browser/close", "Close the browser", {}))
    cur, pre, post = "$web_table", [], []
    lit = []
    if rng.random() < 0.4:
        steps.append(b.s("ooa.datatable/remove_empty_rows", "Drop the empty rows", {"table": cur}, {"table": "clean"}))
        cur = "$clean"
        pre.append("drop blank rows")
    proc = rng.choice([None, "filter", "contains", "sort"])
    if proc == "filter":
        th = rng.choice(d["th"])
        steps.append(b.s("ooa.datatable/filter", f"Keep {d['num']} of at least {th}",
                         {"table": cur, "column": d["num"], "operator": "ge", "value": th}, {"table": "kept"}))
        cur = "$kept"
        pre.append(f"keep only rows with {d['num']} of {th} or more")
    elif proc == "contains":
        w = rng.choice(d["words"])
        steps.append(b.s("ooa.datatable/filter", f"Keep rows whose {d['st']} mentions {w}",
                         {"table": cur, "column": d["st"], "operator": "contains", "value": w}, {"table": "kept"}))
        cur = "$kept"
        pre.append(f"only keep rows where {d['st']} contains {w}")
    elif proc == "sort":
        steps.append(b.s("ooa.datatable/sort", f"Sort by {d['grp']}", {"table": cur, "column": d["grp"]}, {"table": "sorted"}))
        cur = "$sorted"
        pre.append(f"sort by {d['grp']}")
    out = b.inp("csv_path", f"The CSV file to write in {folder}.", ext="csv")
    steps.append(b.s("ooa.csv/write", "Write the CSV", {"table": cur, "path": out, "header": True}))
    r_ = rng.random()
    if r_ < 0.35:
        steps.append(b.s("ooa.datatable/row_count", "Count the rows", {"table": cur}, {"count": "n"}))
        steps.append(b.log("Saved ${n} rows to " + "${csv_path}", "Log how many rows were saved"))
        post.append(rng.choice(["log how many rows were saved", "write the row count to the log"]))
    elif r_ < 0.6:
        who, var, desc = _who(rng, d["to"])
        b.inp(var, desc)
        steps.append(_mail(b, "$" + var, rng.choice([f"{d['items'].capitalize()} from the website", f"{d['items'].capitalize()} table"]),
                           ["$csv_path"], desc=f"Email the CSV to {who}"))
        post.append(f"email the csv to {who}")
    pre_t = (", " + ", ".join(pre)) if pre else ""
    post_t = (", then " + " and ".join(post)) if post else ""
    w = ", wait until it loads" if wait else ""
    r = " (try again up to 3 times if the table isn't there)" if retry else ""
    core = pick(rng, [f"open {url}{w}, scrape the {d['items']} table (selector {sel}){r}{pre_t}, save it as a CSV in {folder}{post_t}",
                      f"go to {url} and extract the {d['items']} table ({sel}){r}{w}{pre_t}; write it to a csv file in {folder}{post_t}",
                      f"copy the HTML table of {d['items']} at selector {sel} from {url}{w}{r}{pre_t}, and save it into a CSV in the {folder} folder{post_t}"])
    hing = [f"{url} kholo{w}, {d['items']} wala table ({sel}) utha ke{r}{pre_t.replace(',', '', 1) if pre_t else ''}, {folder} me CSV bana do{post_t}"]
    return _style(core, rng, hing, _lits(d, sel)), b.flow("Web table to CSV", steps)


# -------------------------------------------------------------------------------- 5. REST API -> records

API_PATHS = ["api/v2/", "api/", "v1/", "api/v1/", "rest/", "odata/"]


def f_api_to_file(B, rng):
    b = B()
    d = rng.choice(DATA)
    host = rng.choice(HOSTS)
    url = f"https://{host}/{rng.choice(API_PATHS)}{snake(d['items'])}"
    key = rng.choice(["items", "data", "results", "records"])
    who, var, desc = _who(rng, d["to"])
    b.inp(var, desc)
    w = rng.choice(d["words"])
    stq = snake(d["st"])
    token = rng.random() < 0.6
    tok = rng.choice([" with our API token", " using the bearer token", " (auth with our token)"]) if token else ""
    mode = rng.choices(["get_filter", "get_query", "post_search"], [3, 2, 2])[0]
    a = {"url": url, "method": "GET"}
    if mode == "get_query":
        a["query"] = {stq: w}
    elif mode == "post_search":
        a["url"] = url + "/search"
        a["method"] = "POST"
        a["json"] = {stq: w}
    if token:
        a["bearer_token"] = b.inp("api_token", "API token.", "Credential")
    req = b.s("ooa.rest/request", f"Get the {d['items']} from the API", a, {"json": "response"})
    retry = rng.random() < 0.3
    if retry:
        b.retry(req, 3, 60000)
    r = " (retry 3 times, a minute apart, if the call fails)" if retry else ""
    tok += r                      # the retry clause sits right after the call it is about
    steps = [req]
    if mode == "get_filter":
        steps += [b.s("ooa.json/to_table", f"Turn the {key} list into a table", {"value": "$response", "path": key}, {"table": "api_rows"}),
                  b.s("ooa.datatable/filter", f"Keep the {w} ones", {"table": "$api_rows", "column": d["st"], "operator": "eq", "value": w},
                      {"table": "picked", "count": "picked_count"})]
        fetch = rng.choice([f"call the API at {url}{tok}, take the {key} list from the response and keep only the {d['items']} where {d['st']} is {w}",
                            f"GET {url}{tok}, turn the {key} array into a table and filter it to {d['st']} = {w}",
                            f"pull {d['items']} from {url}{tok} (they are under {key}) and keep the ones whose {d['st']} is {w}"])
        hfetch = f"{url} API se {d['items']} lao{tok} ({key} list), sirf {d['st']} = {w} wale rakho"
    else:
        steps += [b.s("ooa.json/to_table", f"Turn the {key} list into a table", {"value": "$response", "path": key}, {"table": "picked"}),
                  b.s("ooa.datatable/row_count", "Count them", {"table": "$picked"}, {"count": "picked_count"})]
        if mode == "get_query":
            fetch = rng.choice([f"call {url}{tok} asking only for {d['items']} with {d['st']} {w} (query parameter {stq}={w}), the rows are under {key}",
                                f"GET {url}?{stq}={w}{tok} so the API returns only the {w} {d['items']}; take the {key} list"])
            hfetch = f"{url} API ko {stq}={w} ke saath call karo{tok}, {key} list me {w} {d['items']} milenge"
        else:
            fetch = rng.choice([f"POST to {url}/search{tok} with a JSON body asking for {stq} = {w}, and take the {key} list from the reply",
                                f"search the {d['items']} API: send a POST to {url}/search{tok} with {stq} set to {w} in the JSON body; the matches are under {key}"])
            hfetch = f"{url}/search pe POST karo{tok} JSON body me {stq} = {w}, jawab me {key} list aayegi"
    folder = rng.choice(OUT_FOLDERS)
    shape = rng.choice(["csv", "xlsx", "loop", "push"])
    if shape in ("loop", "push"):
        th = rng.choice(d["th"])
        recs = b.s("ooa.datatable/to_records", "Turn the rows into records", {"table": "$picked"}, {"records": "recs"})
        if shape == "loop":
            hit = b.log(f"{d['one'].capitalize()} {tpl(d['id'], 'rec')} has {d['num']} {tpl(d['num'], 'rec')}", f"Log the big {d['one']}", "warning")
            act = f"log a warning with its {d['id']} and {d['num']}"
        else:
            hook = f"{url}/flag"
            ha = {"url": hook, "method": "POST", "json": {"id": tpl(d["id"], "rec")}}
            if token:
                ha["bearer_token"] = "$api_token"
            hit = b.s("ooa.rest/request", f"Flag the {d['one']} through the API", ha)
            act = f"POST its {d['id']} to {hook} as the id field to flag it"
        body = [b.if_(f"{fld(d['num'], 'rec')} > {th}", [hit], f"If {d['num']} is over {th}")]
        lp = b.loop("$recs", "rec", body, f"For each {w} {d['one']}", "Dictionary")
        mail = _mail(b, "$" + var, rng.choice([f"{w} {d['items']}", f"{w} {d['items']} count", f"API check: {w} {d['items']}"]),
                     body=f"${{picked_count}} {w} {d['items']} in the API.", desc=f"Tell {who} the count")
        steps += [recs, lp, mail]
        tail = f"for each one whose {d['num']} is over {th}, {act}, and email {who} how many {w} {d['items']} there were"
    else:
        if shape == "csv":
            out = b.inp("output_path", f"The CSV file in {folder}.", ext="csv")
            wr = [b.s("ooa.csv/write", "Write the CSV", {"table": "$picked", "path": out})]
            ftxt = "a CSV"
        else:
            out = b.inp("output_path", f"The Excel file in {folder}.", ext="xlsx")
            wr = [b.s("ooa.excel/create_workbook", "Create the workbook", {"path": out, "overwrite": True}),
                  b.s("ooa.excel/write_table", "Write the rows", {"table": "$picked"}),
                  b.s("ooa.excel/save", "Save the workbook", {}), b.s("ooa.excel/close", "Close the workbook", {})]
            ftxt = "an Excel file"
        wr.append(_mail(b, "$" + var, rng.choice([f"{w} {d['items']}", f"{d['items'].capitalize()} from the API", f"{w} {d['items']} export"]),
                        [out], f"${{picked_count}} {w} {d['items']} attached.", f"Email it to {who}"))
        els = [b.log(f"No {w} {d['items']} in the API", "Log that there were none")]
        if rng.random() < 0.5:
            cond = "$picked_count > 0"
        else:
            cond = {"condition": "ooa.datatable/is_empty", "args": {"table": "$picked"}}
            wr, els = els, wr
        steps.append(b.if_(cond, wr, "If any rows matched" if isinstance(cond, str) else "If nothing matched", els))
        tail = f"if there are any, save them as {ftxt} in {folder} and email it to {who}, otherwise just log that there were none"
    core = pick(rng, [f"{fetch}; {tail}", f"{fetch}, then {tail}"])
    hing = [f"{hfetch}, {tail}"]
    return _style(core, rng, hing, _lits(d, "GET", "POST")), b.flow(f"{w} {d['items']} from the API", steps)


# ------------------------------------------------------------------- 6. download with retry loop / poll / wait for file

def f_download_retry(B, rng):
    b = B()
    d = rng.choice(DATA)
    who, var, desc = _who(rng, d["to"] + ["the IT helpdesk"])
    b.inp(var, desc)
    shape = rng.choice(["loop", "loop", "poll", "wait"])
    ext = rng.choice(["csv", "csv", "xlsx"]) if shape != "wait" else "csv"
    url = _url(rng, ext, d)
    host = url.split("/")[2]
    kind = {"csv": "CSV", "xlsx": "Excel file"}[ext]
    steps = []
    if shape == "loop":
        save = b.inp("download_path", f"Where to save the {kind}.", ext=ext)
        n = rng.choice([3, 4, 5])
        secs, stxt = rng.choice([(30, "30 seconds"), (60, "a minute"), (120, "2 minutes"), (300, "5 minutes")])
        b.local("attempt", "Number")
        b.local("downloaded", "Boolean")
        steps.append(b.s("core/set", "Nothing downloaded yet", {"variable": "downloaded", "value": False}))
        dl = b.s("ooa.rest/download_file", "Download the file", {"url": url, "path": save, "overwrite": True})
        tr = b.try_([dl, b.s("core/set", "Remember that it worked", {"variable": "downloaded", "value": True}),
                     b.s("core/break", "Stop retrying", {})],
                    [b.log("Download failed: ${error_message}", "Log the failure", "warning"),
                     b.if_(f"$attempt < {n - 1}", [b.s("core/delay", f"Wait {stxt}", {"seconds": secs})],
                           "If tries are left (attempt counts from 0)")], "Try the download")
        steps.append({"id": "", "action": "core/loop", "description": f"Try up to {n} times",
                      "args": {"iterator": "times", "count": n, "index": "attempt"}, "children": [tr]})
        got = "$downloaded"
        src = "$download_path"
        pre_yes = []
        how = rng.choice([f"try to download the {d['items']} {kind} from {url} up to {n} times, logging each failure and waiting {stxt} between tries",
                          f"download {url} (the {d['items']} {kind}); if it fails log a warning, wait {stxt} and try again, max {n} attempts"])
    elif shape == "poll":
        n = rng.choice([5, 10, 12])
        secs, stxt, etxt = rng.choice([(30, "30 seconds", "30 seconds"), (60, "a minute", "minute"), (120, "2 minutes", "2 minutes")])
        stkey = rng.choice(["status", "state"])
        word = rng.choice(["ready", "done", "completed"])
        status_url = url.rsplit("/", 1)[0] + "/export-status"
        b.local("ready", "Boolean")
        steps.append(b.s("core/set", "Not ready yet", {"variable": "ready", "value": False}))
        b.local("check", "Number")
        chk = [b.if_("$check > 0", [b.s("core/delay", f"Wait {stxt} before checking again", {"seconds": secs})],
                     "From the second check on, wait first"),
               b.s("ooa.rest/request", "Ask for the export status", {"url": status_url, "method": "GET"}, {"json": "status_reply"}),
               b.s("ooa.json/get_node", f"Read the {stkey} field", {"value": "$status_reply", "path": stkey}, {"result": "job_state"}),
               b.if_(f"$job_state == '{word}'", [b.s("core/set", "Mark it ready", {"variable": "ready", "value": True}),
                                                 b.s("core/break", "Stop polling", {})],
                     f"If the export is {word}")]
        steps.append({"id": "", "action": "core/loop", "description": f"Check up to {n} times",
                      "args": {"iterator": "times", "count": n, "index": "check"}, "children": chk})
        got = "$ready"
        save = b.inp("download_path", f"Where to save the {kind}.", ext=ext)
        pre_yes = [b.s("ooa.rest/download_file", "Download the export", {"url": url, "path": save, "overwrite": True},
                       {"path": "export_file"}, ext=ext)]
        src = "$export_file"
        how = rng.choice([f"check {status_url} every {etxt} (up to {n} times) until its {stkey} says {word}, then download the {d['items']} {kind} from {url}",
                          f"poll {status_url} until the {stkey} field is {word} (check at most {n} times, {stxt} apart); once it is, download {url}"])
    else:
        n = None
        start = url.rsplit("/", 1)[0] + "/start-export"
        steps.append(b.s("ooa.rest/request", "Ask the server to start the export", {"url": start, "method": "POST"}))
        mins = rng.choice([5, 10, 15])
        steps.append(b.s("ooa.file/wait_for_file", "Wait for the export file",
                         {"path": b.inp("export_path", "Where the export file lands.", ext="csv"), "timeout_seconds": mins * 60,
                          "fail_on_timeout": False}, {"path": "export_file", "found": "found"}, ext="csv"))
        got = "$found"
        src = "$export_file"
        pre_yes = []
        how = rng.choice([f"send a POST to {start} to kick off the {d['items']} export, then wait up to {mins} minutes for the export CSV to show up",
                          f"trigger the {d['items']} export at {start} and wait (max {mins} min) until the file appears"])
    check_host = rng.random() < 0.3
    rd, sheet_note, sheet = _read_by_type(b, rng, ext, src, d, f"the {kind}")
    op = rng.choice(["over", "status"])
    if op == "over":
        th = rng.choice(d["th"])
        flt = b.s("ooa.datatable/filter", f"Keep {d['num']} over {th}", {"table": "$data", "column": d["num"], "operator": "gt", "value": th},
                  {"table": "picked", "count": "picked_count"})
        ftxt = rng.choice([f"keep only {d['items']} with {d['num']} above {th}", f"filter the {d['items']} to {d['num']} greater than {th}"])
        subj = f"{d['items'].capitalize()} over {th}"
        mbody = f"${{picked_count}} {d['items']} have {d['num']} over {th}."
        hf = f"{d['num']} {th} se upar wale {d['items']}"
    else:
        wd = rng.choice(d["words"])
        flt = b.s("ooa.datatable/filter", f"Keep the {wd} rows", {"table": "$data", "column": d["st"], "operator": "eq", "value": wd},
                  {"table": "picked", "count": "picked_count"})
        ftxt = rng.choice([f"keep only the rows where {d['st']} is {wd}", f"filter it to {d['st']} = {wd}"])
        subj = f"{wd} {d['items']}"
        mbody = f"${{picked_count}} {wd} {d['items']} in the file."
        hf = f"{d['st']} = {wd} wale {d['items']}"
    yes = pre_yes + rd + [flt,
                          b.s("ooa.csv/write", "Save the filtered rows", {"table": "$picked", "path": b.inp("output_path", "The filtered CSV.", ext="csv")}),
                          _mail(b, "$" + var, subj, ["$output_path"], mbody, f"Email the result to {who}")]
    if shape == "poll":
        no_txt = rng.choice([f"If the export is never {word}, email {who} that it did not finish", f"if it never becomes {word}, tell {who}"])
        no = [_mail(b, "$" + var, f"{d['items'].capitalize()} export not ready", body=f"The {d['items']} export never became {word}.",
                    desc=f"Tell {who} the export did not finish")]
    else:
        no_txt = rng.choice([f"If the file never comes, email {who} that it is missing", f"if it could not be fetched, tell {who}"])
        no = [_mail(b, "$" + var, rng.choice([f"{d['items'].capitalize()} file missing", f"No {d['items']} file"]),
                    body=f"The {d['items']} file could not be fetched.", desc=f"Tell {who} the file never came")]
    nolog = rng.random() < 0.4
    if nolog:
        no.insert(0, b.log(f"The {d['items']} file was not fetched", "Log the failure", "error"))
        no_txt = no_txt.replace("email ", "log an error and email ", 1).replace("tell ", "log an error and tell ", 1)
    steps.append(b.if_(got, yes, "If the file was fetched" if shape != "poll" else f"If the export was {word}", no))
    if check_host:
        pre_msg = _mail(b, "$" + var, f"{host} is not reachable", body=f"Could not reach {host}, the {d['items']} file was not fetched.",
                        desc=f"Tell {who} the server is down")
        steps = [b.if_({"condition": "ooa.network/host_reachable", "args": {"host": host}}, steps, f"If {host} answers", [pre_msg])]
        how = f"first check that {host} is reachable (if not, email {who} that the server is down); then " + how
    core = pick(rng, [f"{how}. Once the file is there read it{sheet_note}, {ftxt}, save that as a new csv and email it to {who}. {no_txt[0].upper() + no_txt[1:]}",
                      f"{how}; when it's there, read it{sheet_note}, {ftxt}, write them to a CSV and mail it to {who}; {no_txt[0].lower() + no_txt[1:]}"])
    hing = [f"{how}. file aa jaye to{sheet_note} {hf} CSV me daal ke {who} ko bhejo, nahi to {'error log karo aur ' if nolog else ''}{who} ko bata do"]
    return _style(core, rng, hing, _lits(d, sheet)), b.flow(f"Fetch {d['items']} with retries", steps)


# ------------------------------------------------------------------- 7. database rows -> per-row action

def f_db_rows_loop(B, rng):
    b = B()
    kind, names = rng.choice(DB_KINDS)
    dbname = rng.choice(names)
    case = rng.choice([
        # the mail text only uses columns the request names (the email column and the tested column)
        dict(items="customers", tbl="invoices", col="balance", email="email", st="Unpaid", th=[1000, 5000, 10000],
             subj=["Payment reminder", "Your unpaid balance"], body="Hello, your balance of ${row.balance} is still unpaid. Please arrange payment.",
             flag="reminder_sent", act="send a payment reminder", desc="Send the payment reminder"),
        dict(items="employees", tbl="timesheets", col="hours", email="email", st="Pending", th=[40, 45, 50],
             subj=["Timesheet check", "Please confirm your hours"], body="Hi, your timesheet shows ${row.hours} hours, please confirm.",
             flag="checked", act="ask them to confirm the hours", desc="Ask them to confirm their hours"),
        dict(items="vendors", tbl="purchase_orders", col="amount", email="contact_email", st="Open", th=[5000, 25000, 100000],
             subj=["PO follow-up", "Open purchase order"], body="Hello, your purchase order for ${row.amount} is still open.",
             flag="followed_up", act="send a follow-up", desc="Send the follow-up email"),
        dict(items="members", tbl="subscriptions", col="days_overdue", email="email", st="Expired", th=[7, 15, 30],
             subj=["Renewal reminder", "Your subscription has expired"], body="Hi, your subscription expired ${row.days_overdue} days ago. Please renew.",
             flag="notified", act="send a renewal reminder", desc="Send the renewal reminder"),
    ])
    th = rng.choice(case["th"])
    in_sql = rng.random() < 0.5
    sql = f"SELECT * FROM {case['tbl']} WHERE status = '{case['st']}'" + (f" AND {case['col']} > {th}" if in_sql else "")
    steps = [_db_connect(b, kind),
             b.s("ooa.database/query", f"Read the {case['st']} rows", {"sql": sql}, {"table": "rows"}),
             b.s("ooa.datatable/to_records", "Turn the rows into records", {"table": "$rows"}, {"records": "records"})]
    mail = b.s("ooa.email/send", case["desc"], {"to": f"$row.{case['email']}", "subject": rng.choice(case["subj"]), "body": case["body"]})
    body = [mail]
    mark = rng.random() < 0.5
    if mark:
        body.append(b.s("ooa.database/execute", "Mark the row as done",
                        {"sql": f"UPDATE {case['tbl']} SET {case['flag']} = 1 WHERE id = ?", "parameters": ["$row.id"]}))
    logged = rng.random() < 0.4
    if logged:
        body.append(b.log(f"Emailed ${{row.{case['email']}}}", "Log who was emailed"))
    if not in_sql:
        body = [b.if_(f"{fld(case['col'])} > {th}", body, f"If {case['col']} is over {th}")]
    steps.append(b.loop("$records", "row", body, f"For each {case['st']} row", "Dictionary"))
    steps.append(b.s("ooa.database/disconnect", "Disconnect from the database", {}))
    mtxt = f" and set {case['flag']} to 1 for that row (match it on the id column)" if mark else ""
    ltxt = f", log each address you emailed" if logged else ""
    if in_sql:   # both conditions stated together: they go in the WHERE
        core = pick(rng, [f"go through every record in {case['tbl']} ({dbname}) with status {case['st']} and {case['col']} over {th}, {case['act']} by email to the address in the {case['email']} column{mtxt}{ltxt}",
                          f"connect to {dbname}, select the rows of {case['tbl']} where status is {case['st']} and {case['col']} is more than {th}, then for each row {case['act']} to its {case['email']}{mtxt}{ltxt}. Disconnect at the end"])
        hing = [f"{dbname} me {case['tbl']} table se status {case['st']} aur {case['col']} {th} se zyada wali rows nikalo, har row ke {case['email']} pe email karo{mtxt}{ltxt}"]
    else:        # the threshold is a per-row test
        core = pick(rng, [f"connect to {dbname}, get the rows from the {case['tbl']} table where status is {case['st']}, and for each one where {case['col']} is more than {th}, email the person at the {case['email']} column to {case['act']}{mtxt}{ltxt}",
                          f"query {case['tbl']} in {dbname} for status {case['st']}; loop through the rows and, only if {case['col']} is above {th}, {case['act']} to their {case['email']}{mtxt}{ltxt}. Disconnect at the end"])
        hing = [f"{dbname} me {case['tbl']} table se status {case['st']} wali rows nikalo, jinka {case['col']} {th} se zyada hai unko {case['email']} pe email karo{mtxt}{ltxt}"]
    return _style(core, rng, hing, [case["st"], case["tbl"], case["col"], case["email"], case["flag"]]), b.flow(f"{case['subj'][0]} from the database", steps)


# ------------------------------------------------------------------- 8. downloaded CSV -> database table

def f_download_to_db(B, rng):
    b = B()
    d = rng.choice(DATA)
    kind, names = rng.choice(DB_KINDS)
    dbname = rng.choice(names)
    url = _url(rng, "csv", d)
    target = rng.choice([f"stg_{snake(d['items'])}", f"{d['tbl']}_import", f"staging_{d['tbl']}"])
    save = b.inp("download_path", "Where to save the CSV.", ext="csv")
    dl = b.s("ooa.rest/download_file", "Download the CSV", {"url": url, "path": save, "overwrite": True}, {"path": "csv_file"}, ext="csv")
    retry = rng.random() < 0.3
    if retry:
        b.retry(dl, 3, 60000)
    cur, extra = "$data", []
    dedupe, drop = rng.random() < 0.5, rng.random() < 0.4
    rout = {"table": "data"} if (dedupe or drop) else {"table": "data", "row_count": "to_load"}
    steps = [dl, b.s("ooa.csv/read", "Read the CSV", {"path": "$csv_file"}, rout)]
    if dedupe:
        steps.append(b.s("ooa.datatable/remove_duplicates", "Remove duplicate rows", {"table": cur}, {"table": "unique"}))
        cur = "$unique"
        extra.append("remove duplicate rows")
    if drop:
        w = rng.choice(d["words"])
        steps.append(b.s("ooa.datatable/filter", f"Drop the {w} rows", {"table": cur, "column": d["st"], "operator": "eq", "value": w,
                                                                     "keep": "not_matching"}, {"table": "kept"}))
        cur = "$kept"
        extra.append(f"leave out rows where {d['st']} is {w}")
    if extra:
        steps.append(b.s("ooa.datatable/row_count", "Count the rows left to load", {"table": cur}, {"count": "to_load"}))
    clear = rng.random() < 0.4
    # connect (and empty the table, when asked) whatever the row count: only the insert itself is skipped when empty
    steps.append(_db_connect(b, kind))
    if clear:
        steps.append(b.s("ooa.database/execute", f"Empty {target}", {"sql": f"TRUNCATE TABLE {target}"}))
    load = [b.s("ooa.database/bulk_insert", f"Insert the rows into {target}", {"table": target, "data": cur}, {"rows_inserted": "inserted"}),
            b.log(f"Loaded ${{inserted}} of ${{to_load}} rows into {target}", "Log the counts")]
    if rng.random() < 0.5:
        steps.append(b.if_(rng.choice(["$to_load > 0", {"condition": "ooa.number/compare", "args": {"value": "$to_load", "operator": "greater", "other": 0}}]),
                           load, "If there are rows to load",
                           [b.log(f"Nothing to load into {target}: ${{to_load}} rows", "Log that nothing was loaded", "warning")]))
        etxt = " (skip only the insert if no rows are left)" if extra else " (skip the insert if the file is empty)"
    else:
        steps += load
        etxt = ""
    steps.append(b.s("ooa.database/disconnect", "Disconnect from the database", {}))
    mid = (", " + ", ".join(extra)) if extra else ""
    c = f"empty the {target} table first, then " if clear else ""
    r = " (retry 3 times if the download fails)" if retry else ""
    core = pick(rng, [f"download the {d['items']} CSV from {url}{r}{mid}, then {c}bulk insert it into the {target} table in {dbname}{etxt} and log how many rows went in",
                      f"fetch the {d['items']} file {url}{r}, read it as CSV{mid}, connect to {dbname} and {c}load the rows into {target}{etxt}; log the count",
                      f"pull the {d['items']} CSV from {url}{r}{mid}, {c}push the rows into {dbname} ({target} table){etxt} and log the count"])
    hing = [f"{url} se {d['items']} ki CSV download karo{r}{mid}, phir " + (f"{target} table khaali karke " if clear else "")
            + f"{dbname} ke {target} table me daal do{etxt} aur count log karo"]
    return _style(core, rng, hing, _lits(d, target)), b.flow(f"Load {d['items']} into the database", steps)


# ------------------------------------------------- 9. download report -> sum per group -> Excel -> email attachment

def f_download_group_email(B, rng):
    b = B()
    d = rng.choice(DATA)
    ext = rng.choice(["csv", "csv", "xlsx"])
    url = _url(rng, ext, d)
    kind = {"csv": "CSV", "xlsx": "Excel file"}[ext]
    who, var, desc = _who(rng, d["to"])
    b.inp(var, desc)
    save = b.inp("download_path", f"Where to save the downloaded .{ext} file.", ext=ext)
    if rng.random() < 0.5:
        dl = b.s("ooa.rest/download_file", "Download the report", {"url": url, "path": save, "overwrite": True},
                 {"path": "report_file"}, ext=ext)
    else:
        dl = b.s("ooa.browser/download_url", "Download the report", {"url": url, "save_to": save, "overwrite": True},
                 {"path": "report_file"}, ext=ext)
    retry = rng.random() < 0.3
    tries = rng.choice([2, 3, 4])
    if retry:
        b.retry(dl, tries, rng.choice([30000, 60000]))
    rd, sheet_note, sheet = _read_by_type(b, rng, ext, "$report_file", d, "the report")
    steps = [dl] + rd
    cur, ftxt, hf = "$data", "", ""
    w = None
    if rng.random() < 0.35:
        w = rng.choice(d["words"])
        steps.append(b.s("ooa.datatable/filter", f"Keep the {w} rows", {"table": cur, "column": d["st"], "operator": "eq", "value": w},
                         {"table": "picked"}))
        cur = "$picked"
        ftxt = rng.choice([f", keep only the rows where {d['st']} is {w}", f", filter it to {d['st']} = {w}"])
        hf = f", sirf {d['st']} = {w} wali rows rakho"
    tot = rng.choice(["Total", f"Total {d['num']}", f"{d['num']} Total"])
    summ = {tot: f"sum:{d['num']}"}
    with_count = rng.random() < 0.35
    if with_count:
        summ["Rows"] = "count"
    gcount = rng.random() < 0.4
    aout = {"table": "summary"}
    if gcount:
        aout["count"] = "groups"
    agg = b.s("ooa.datatable/aggregate", f"Sum {d['num']} per {d['grp']}", {"table": cur, "group_by": [d["grp"]], "summaries": summ}, aout)
    work = [agg]
    res = "$summary"
    sort = rng.random() < 0.4
    if sort:
        work.append(b.s("ooa.datatable/sort", f"Biggest {tot} first", {"table": "$summary", "column": tot, "descending": True},
                        {"table": "ranked"}))
        res = "$ranked"
    folder = rng.choice(OUT_FOLDERS)
    out = b.inp("summary_path", f"The Excel summary to create in {folder}.", ext="xlsx")
    osheet = rng.choice([None, None, "Summary", f"By {d['grp']}", "Totals"])
    cw = {"path": out, "overwrite": True}
    if osheet:
        cw["sheet"] = osheet
    work += [b.s("ooa.excel/create_workbook", "Create the summary workbook", cw),
             b.s("ooa.excel/write_table", "Write the summary", {"table": res})]
    if rng.random() < 0.5:
        work += [b.s("ooa.excel/save", "Save the workbook", {}), b.s("ooa.excel/close", "Close the workbook", {})]
    else:
        work.append(b.s("ooa.excel/close", "Save and close the workbook", {"save": True}))
    subj = rng.choice([f"{d['num']} by {d['grp']}", f"{d['items'].capitalize()} total per {d['grp']}",
                       f"{w + ' ' + d['items'] if w else d['items'].capitalize()} summary by {d['grp']}"])
    mbody = f"Attached: total {d['num']} per {d['grp']}" + (" for ${groups} groups." if gcount else ".")
    work.append(_mail(b, "$" + var, subj, [out], mbody, f"Email the summary to {who}"))
    empty = rng.random() < 0.25
    if empty:
        none = [_mail(b, "$" + var, f"No {(w + ' ') if w else ''}{d['items']} in the report",
                      body=f"The {d['items']} report from {url} had no {(w + ' ') if w else ''}rows, so there is no summary.",
                      desc=f"Tell {who} there was nothing to sum")]
        steps.append(b.if_({"condition": "ooa.datatable/is_empty", "args": {"table": cur}}, none, "If there are no rows", work))
    else:
        steps += work
    # request
    rtxt = f" (retry up to {tries} times if the download fails)" if retry else ""
    src = rng.choice([f"download the {d['items']} {kind} from {url}", f"grab the {d['items']} report ({kind}) at {url}",
                      f"fetch {url} (the {d['items']} export)"])
    grp = rng.choice([f"total the {d['num']} per {d['grp']}", f"sum {d['num']} grouped by {d['grp']}",
                      f"work out the sum of {d['num']} for each {d['grp']}"])
    grp += f" (call the sum column {tot})"
    if with_count:
        grp += rng.choice([" and count the rows in each (as Rows)", ", plus a Rows column with the count per group"])
    if sort:
        grp += rng.choice([f", sorted by {tot} from highest to lowest", f", biggest {tot} first"])
    stx = f" on a sheet called {osheet}" if osheet else ""
    wtxt = rng.choice([f"put that summary in a new Excel workbook in {folder}{stx}", f"save the totals as an xlsx in {folder}{stx}",
                       f"write it to a new workbook{stx} in the {folder} folder"])
    mtxt = rng.choice([f"email it to {who} as an attachment", f"attach it to an email to {who}", f"send the workbook to {who}"])
    if gcount:
        mtxt += " with the number of groups in the mail"
    etxt = ""
    if empty:
        etxt = rng.choice([f". If there are no rows{' left' if w else ''}, just email {who} that there was nothing to sum",
                           f"; if the report has no {(w + ' ') if w else ''}rows, tell {who} by email instead"])
    core = pick(rng, [f"{src}{rtxt}, read it{sheet_note}{ftxt}, {grp}, {wtxt} and {mtxt}{etxt}",
                      f"{src}{sheet_note}{rtxt}{ftxt}; {grp}; {wtxt}; then {mtxt}{etxt}"])
    hing = [f"{url} se {d['items']} ki {kind} download karo{sheet_note}{rtxt}{hf}, {d['grp']} ke hisaab se {d['num']} ka sum nikalo "
            f"(column ka naam {tot}), Excel me daal ke{stx} {folder} me save karo aur {who} ko attachment bhejo{etxt}"]
    return _style(core, rng, hing, _lits(d, sheet, tot, osheet, w, "Rows")), b.flow(f"{d['items'].capitalize()} total per {d['grp']}", steps)


FAMILIES = {
    "download_process_email": (f_download_process_email, 1.4),
    "web_value_to_excel": (f_web_value_to_excel, 1.0),
    "db_period_report": (f_db_period_report, 1.3),
    "web_table_to_csv": (f_web_table_to_csv, 0.9),
    "api_to_file": (f_api_to_file, 1.1),
    "download_retry": (f_download_retry, 1.1),
    "db_rows_loop": (f_db_rows_loop, 1.0),
    "download_to_db": (f_download_to_db, 0.8),
    "download_group_email": (f_download_group_email, 1.2),
}
