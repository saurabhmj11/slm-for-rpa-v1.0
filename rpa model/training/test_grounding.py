"""Tests for grounding_check.py (the detector) and fix_grounding.py (the fix) + the shipped data/extra_sft files.
Run: python test_grounding.py   (works under pytest too). Standard library only."""
import copy, glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import grounding_check as G
import fix_grounding as FX

EXTRA = sorted(glob.glob(os.path.join(HERE, "../data/extra_sft/*.jsonl")))
MAIL = {"smtp_host": "$smtp_host", "user": "$mail_user", "password": "$mail_password"}


def rec(request, steps, variables=None, **kw):
    r = {"kind": "rewrite", "request": request,
         "flow": {"kind": "TaskBot", "id": "t", "name": "T", "description": kw.pop("description", "Test."),
                  "variables": [], "steps": steps}}
    if variables is not None:
        r["kind"], r["variables"] = "flow", variables
    r.update(kw)
    return r


def kinds(r):
    return [i[0] for i in G.check_record(r)]


def test_detector_flags_made_up_details():
    r = rec("Create the Jira tickets for the open rows and email the summary to the AP team",
            [{"id": "s1", "action": "ooa.jira/connect", "args": {"connection": "jira-prod"}},
             {"id": "s2", "action": "ooa.email/send", "description": "Email the AP team",
              "args": {"to": "ap-team@ourfirm.com", "subject": "x", **MAIL}},
             {"id": "s3", "action": "ooa.microsoft365/upload_file", "description": "Upload it to the HR SharePoint site",
              "args": {"local_path": "D:\\Recon\\out.csv", "remote_path": "Shared Documents/out.csv",
                       "drive": "ourfirm.sharepoint.com:/sites/HR"}}])
    found = {(i[2], i[3]) for i in G.check_record(r) if i[0] == "flow_constant"}
    assert ("connection", "jira-prod") in found and ("to", "ap-team@ourfirm.com") in found
    assert ("drive", "ourfirm.sharepoint.com:/sites/HR") in found and ("local_path", "D:\\Recon\\out.csv") in found
    assert ("text_detail", "step.description", "", "ourfirm.sharepoint.com:/sites/HR") in G.check_record(r)


def test_detector_accepts_what_the_request_says():
    r = rec("Read D:\\Sales\\orders.csv, keep Quantity over 500, save D:\\Sales\\big.csv and mail it to a@b.com",
            [{"id": "s1", "action": "ooa.csv/read", "args": {"path": "D:\\Sales\\orders.csv"}, "out": {"table": "t"}},
             {"id": "s2", "action": "ooa.csv/write", "args": {"table": "$t", "path": "D:\\Sales\\big.csv"}},
             {"id": "s3", "action": "ooa.csv/write", "description": "Save big_copy.csv",
              "args": {"table": "$t", "path": "D:\\Sales\\big_copy.csv"}},
             {"id": "s4", "action": "ooa.email/send", "args": {"to": "a@b.com", "attachments": ["D:\\Sales\\big.csv"],
                                                             **MAIL}},
             {"id": "s5", "action": "ooa.json/get", "args": {"path": "data.quantity"}}],
            clear="Read D:\\Sales\\orders.csv, save D:\\Sales\\big.csv and a copy, mail it to a@b.com.")
    assert G.check_record(r) == []                    # said, a file made in a said folder, a JSON path
    r["clear"] = "Read D:\\Sales\\orders.csv, save D:\\Sales\\big.csv and big_copy.csv, mail it to a@b.com."
    assert ("text_detail", "clear", "", "big_copy.csv") in G.check_record(r)   # the rewrite names only the user's files


def test_detector_step_builder_known_variables():
    r = rec("With the current row: email it to the address in row_email.",
            [{"id": "s1", "action": "ooa.email/send", "args": {"to": "$row_email", **MAIL}}],
            variables=[{"name": "row_email", "type": "String", "direction": "local"}])
    assert G.check_record(r) == []
    r["flow"]["steps"][0]["args"]["to"] = "meera.iyer@ourfirm.com"
    assert kinds(r) == ["flow_constant"]


def test_bare_reference_inside_text():
    r = rec("For each row of D:\\P\\b.csv write D:\\P\\out\\<Name>.txt",
            [{"id": "s1", "action": "ooa.file/write_text",
              "args": {"path": "D:\\P\\out\\$row.Name.txt", "text": "Dear $row.Name, ${row.Detail}"}},
             {"id": "s2", "action": "core/if", "args": {"condition": "$row.A < $row.B"}}])
    assert kinds(r).count("bare_ref_in_text") == 2      # the condition is an expression: fine
    FX.fix_record(r)
    a = r["flow"]["steps"][0]["args"]
    assert a["path"] == "D:\\P\\out\\${row.Name}.txt" and a["text"] == "Dear ${row.Name}, ${row.Detail}"
    assert FX.braced_refs("$row.Name") == "$row.Name" and FX.braced_refs("x ${a.b} $c$") == "x ${a.b} $c$"


def test_fix_makes_input_variables_and_cleans_texts():
    r = rec("Create the Jira tickets for the open rows, upload open_list.csv to SharePoint and email the AP team",
            [{"id": "s1", "action": "ooa.jira/connect", "description": "Connect to Jira (saved connection jira-prod)",
              "args": {"connection": "jira-prod"}},
             {"id": "s2", "action": "ooa.microsoft365/upload_file", "description": "Upload it to the HR SharePoint site",
              "args": {"local_path": "D:\\Recon\\open_list.csv", "remote_path": "Shared Documents/open_list.csv",
                       "drive": "ourfirm.sharepoint.com:/sites/HR"}},
             {"id": "s3", "action": "ooa.email/send", "description": "Email the AP team",
              "args": {"to": "ap-team@ourfirm.com", "subject": "x", "attachments": ["D:\\Recon\\open_list.csv"],
                       **MAIL}}],
            clear="Use the saved connection jira-prod, upload D:\\Recon\\open_list.csv to the HR SharePoint site and "
                  "email ap-team@ourfirm.com.",
            facts=[["to", "ap-team@ourfirm.com"], ["filter", "x > 1"]])
    notes = FX.fix_record(r)
    assert notes
    fl = r["flow"]
    a1, a2, a3 = (s["args"] for s in fl["steps"])
    assert a1["connection"] == "$jira_connection"
    assert a2["drive"] == "$sharepoint_site" and a2["local_path"] == "${input_folder}\\open_list.csv"
    assert a3["to"] == "$ap_team_email" and a3["attachments"] == ["${input_folder}\\open_list.csv"]
    names = {v["name"]: v for v in fl["variables"]}
    for n in ("jira_connection", "sharepoint_site", "input_folder", "ap_team_email"):
        assert names[n]["direction"] == "input" and names[n]["required"] and "default" not in names[n]
    assert names["jira_connection"]["description"] == "Saved Jira connection (under Connections)."
    assert G.check_record(r) == [], G.check_record(r)
    assert "jira-prod" not in r["clear"] and "HR" not in r["clear"] and "ourfirm" not in r["clear"], r["clear"]
    assert "Recon" not in r["clear"] and "open_list.csv" in r["clear"]
    assert r["facts"] == [["filter", "x > 1"]]
    before = copy.deepcopy(r)
    assert FX.fix_record(r) == [] and r == before     # idempotent


def fixed(r):
    FX.fix_record(r)
    return r, {s["id"]: s["args"] for s, _ in FX.F.walk(r["flow"]["steps"])}


def test_download_and_unzip_use_the_same_variable():
    """The producer (download path) and the consumer (unzip archive) change together; a made-up unzip folder named
    only inside the link ('rates') is not said."""
    r = rec("download + unzip https://downloads.example.org/rates/fx_rates.zip",
            [{"id": "s1", "action": "ooa.rest/download_file", "description": "Download fx_rates.zip",
              "args": {"url": "https://downloads.example.org/rates/fx_rates.zip", "path": "D:\\Temp\\fx_rates.zip"}},
             {"id": "s2", "action": "ooa.file/unzip", "description": "Unzip it into D:\\Treasury\\Rates",
              "args": {"archive": "D:\\Temp\\fx_rates.zip", "folder": "D:\\Treasury\\Rates"}}],
            clear="Download https://downloads.example.org/rates/fx_rates.zip to D:\\Temp\\fx_rates.zip and unzip it "
                  "into D:\\Treasury\\Rates.")
    assert {(i[2], i[3]) for i in G.check_record(r) if i[0] == "flow_constant"} >= {
        ("path", "D:\\Temp\\fx_rates.zip"), ("archive", "D:\\Temp\\fx_rates.zip"), ("folder", "D:\\Treasury\\Rates")}
    half = copy.deepcopy(r)                           # round 1: only the producer changed
    half["flow"]["steps"][0]["args"]["path"] = "${folder}\\fx_rates.zip"
    half["flow"]["steps"][1]["args"]["folder"] = "${folder_2}\\Rates"
    found = {(i[2], i[3]) for i in G.check_record(half) if i[0] == "flow_constant"}
    assert ("archive", "D:\\Temp\\fx_rates.zip") in found and ("folder", "${folder_2}\\Rates") in found
    r, a = fixed(r)
    assert a["s1"]["path"] == a["s2"]["archive"] == "${download_folder}\\fx_rates.zip"
    assert a["s2"]["folder"] == "${extract_folder}"
    assert r["clear"] == ("Download https://downloads.example.org/rates/fx_rates.zip to fx_rates.zip in the download "
                          "folder and unzip it into the extract folder."), r["clear"]
    assert "given" not in json.dumps(r) and G.check_record(r) == []


def test_upload_and_sharing_link_use_the_same_variable():
    r = rec("upload the new leave policy to onedrive and send all staff a link to it",
            [{"id": "s1", "action": "ooa.microsoft365/upload_file", "description": "Upload policy_2027.pdf",
              "args": {"local_path": "D:\\HR\\policy_2027.pdf", "remote_path": "HR/Policies/policy_2027.pdf"},
              "out": {"item_id": "item_id"}},
             {"id": "s2", "action": "ooa.microsoft365/create_sharing_link", "args": {"item": "HR/Policies/policy_2027.pdf"}}],
            clear="Upload policy_2027.pdf to HR/Policies and email all staff a link.")
    assert ("item", "HR/Policies/policy_2027.pdf") in {(i[2], i[3]) for i in G.check_record(r)}
    r, a = fixed(r)
    # the uploaded file keeps its own name (no made-up year); the link step takes the id of what was uploaded
    assert a["s1"]["remote_path"] == "${remote_folder}/" and a["s2"]["item"] == "id:${item_id}"
    assert a["s1"]["local_path"] == "$policy_file"
    assert "2027" not in json.dumps(r)
    assert r["clear"] == "Upload the policy PDF to the OneDrive folder and email all staff a link.", r["clear"]


def test_a_read_file_is_said_or_written_earlier():
    """'derived' (a new name in a said folder) only where the flow writes it; a read of it must match the write."""
    r = rec("Read D:\\Sales\\orders.csv and email the summary to a@b.com",
            [{"id": "s1", "action": "ooa.csv/read", "args": {"path": "D:\\Sales\\orders_2026.csv"}},
             {"id": "s2", "action": "ooa.email/send", "args": {"to": "a@b.com", **MAIL}}])
    assert kinds(r) == ["flow_constant"]
    assert not G._word_in("ab", "a b c") and not G._word_in("Rates", "x https://d.org/rates/fx.zip".replace(
        "https://d.org/rates/fx.zip", "")) and G._word_in("statement", "the statements")


def test_ad_names_become_variables():
    r = rec("With the current p: move them to Leavers, add them to All Staff.",
            [{"id": "s1", "action": "ooa.active_directory/move_user", "description": "Move them to Leavers",
              "args": {"target_ou_dn": "OU=Leavers,DC=ourfirm,DC=local"}},
             {"id": "s2", "action": "ooa.active_directory/add_to_group",
              "args": {"group_dn": "CN=All Staff,OU=Groups,DC=ourfirm,DC=local"}},
             {"id": "s3", "action": "ooa.active_directory/search",
              "args": {"filter": "(&(objectClass=user)(memberOf=CN=All Staff,OU=Groups,DC=ourfirm,DC=local))"}}],
            variables=[{"name": "p", "type": "Any", "direction": "local"}])
    r["understand"] = r["request"]
    assert {i[0] for i in G.check_record(r)} == {"flow_constant", "ad_name"}
    r, a = fixed(r)
    assert a["s1"]["target_ou_dn"] == "$leavers_ou" and a["s2"]["group_dn"] == "$all_staff_group_dn"
    assert a["s3"]["filter"] == "(&(objectClass=user)(memberOf=${all_staff_group_dn}))"
    assert r["understand"] == r["request"] and "ourfirm" not in json.dumps(r)


def test_type_filter_template_text_db_type_company_and_link():
    r = rec("Need all files attached to the case in Salesforce downloaded; book the interview; email the 2 page(s); "
            "reply with the portal link",
            [{"id": "s1", "action": "ooa.salesforce/get_attachments", "description": "Download the jpg files",
              "args": {"extension": "jpg", "folder": "$download_folder"}},
             {"id": "s2", "action": "ooa.microsoft365/send_mail",
              "args": {"to": "$c.Email", "subject": "Your interview with OurFirm",
                       "body": "Please use https://help.ourfirm.com"}},
             {"id": "s3", "action": "ooa.database/connect", "args": {"database_type": "sqlserver"}},
             {"id": "s4", "action": "ooa.microsoft365/create_event", "args": {"subject": "Interview", "location": "Teams"}}],
            clear="Download the jpg files, print 2 copy/copies and query the SQL Server database.")
    k = kinds(r)
    assert "type_filter" in k and "flow_text" in k and "text_style" in k and "flow_constant" in k
    r, a = fixed(r)
    assert "extension" not in a["s1"] and "location" not in a["s4"]
    assert a["s2"]["subject"] == "Your interview" and a["s2"]["body"] == "Please use ${help_link}"
    assert a["s3"]["database_type"] == "$database_type"
    assert r["request"].endswith("email the 2 pages; reply with the portal link")
    assert r["clear"] == "Download the files, print 2 copies and query the database.", r["clear"]
    assert G.check_record(r) == []


def test_unfixable_records_are_dropped():
    r = rec("With the current lead: save the score on the lead.",
            [{"id": "s1", "action": "ooa.salesforce/update_record",
              "args": {"object": "Lead", "fields": {"AI_Score__c": "$lead_score"}}}],
            variables=[{"name": "lead", "type": "Any", "direction": "local"}])
    r["understand"] = r["request"]
    assert kinds(r) == ["flow_constant"]
    try:
        FX.fix_record(r)
        assert False, "should be dropped"
    except FX.Unfixable:
        pass


def test_clarify_gets_missing():
    r = {"kind": "clarify", "request": "post it on teams", "question": "What should the message say?"}
    assert kinds(r) == ["clarify_without_missing"]
    FX.fix_record(r)
    assert r["missing"] == ["details", "place"] and G.check_record(r) == []


def test_round2_link_copies_promise_sheet_and_facts():
    """A link the request ends with a full stop stays literal; a copy count, a promise, a tab that is only part of
    the spreadsheet's name and the fact that repeats it are made up."""
    r = rec("Reply to the #it-helpdesk messages with the portal https://help.ourfirm.com. Print menu_card.pdf on "
            "Canteen-HP. Read our NPS responses Google Sheet and mail the delayed customers.",
            [{"id": "s1", "action": "ooa.slack/send_message",
              "args": {"channel": "#it-helpdesk", "text": "Please use ${help_link}"}},
             {"id": "s2", "action": "ooa.print/print_file", "args": {"path": "menu_card.pdf", "printer": "Canteen-HP",
                                                                     "copies": 5}},
             {"id": "s3", "action": "ooa.google/sheets_read",
              "args": {"spreadsheet_id": "$sheet_id", "sheet": "Responses"}, "out": {"table": "t"}},
             {"id": "s4", "action": "ooa.email/send",
              "args": {"to": "$c.Email", "subject": "Delay",
                       "body": "Your shipment is delayed. We are on it and will update you within 24 hours.", **MAIL}}],
            clear="Reply with the portal link, print 5 copies of menu_card.pdf on Canteen-HP, read the Responses tab "
                  "of the NPS responses Google Sheet and mail the customers.",
            facts=[["sheet", "Responses"], ["printer", "Canteen-HP"]])
    r["flow"]["variables"] = [{"name": "help_link", "type": "String", "direction": "input", "required": True},
                              {"name": "sheet_id", "type": "String", "direction": "input", "required": True}]
    k = set(kinds(r))
    assert {"said_link_lost", "made_up_number", "made_up_claim", "made_up_name"} <= k, k
    r, a = fixed(r)
    assert a["s1"]["text"] == "Please use https://help.ourfirm.com"
    assert "help_link" not in json.dumps(r["flow"])
    assert "copies" not in a["s2"] and "5 copies" not in r["clear"]
    assert a["s3"]["sheet"].startswith("$") and "within 24 hours" not in a["s4"]["body"]
    assert ["sheet", "Responses"] not in r["facts"] and ["printer", "Canteen-HP"] in r["facts"]
    assert "Responses" not in r["clear"] and G.check_record(r) == [], (r["clear"], G.check_record(r))


def test_round2_made_up_sql_and_upload_name():
    """SQL on tables the request never names is the user's (an input that says what it must return); an upload
    under a folder variable keeps the file's own name and the link step uses the uploaded item."""
    r = rec("Find the items in the inventory database that are below their reorder level and post them in #ops",
            [{"id": "s1", "action": "ooa.database/query", "description": "Find items below their reorder level",
              "args": {"sql": "SELECT sku, qty_on_hand FROM stock WHERE qty_on_hand < reorder_level"},
              "out": {"table": "items"}}])
    assert "made_up_sql" in kinds(r)
    r, a = fixed(r)
    v = {x["name"]: x for x in r["flow"]["variables"]}[a["s1"]["sql"].lstrip("$")]
    assert v["direction"] == "input" and "it returns" not in v["description"]     # no step reads a column
    assert not G.sql_said("SELECT * FROM WMS.PUBLIC.STOCK", "stock below reorder level from Snowflake")
    assert G.sql_said("SELECT * FROM gl_cash", "Query gl_cash in the ledger DB")
    u = rec("upload the new leave policy to onedrive and send all staff a link to it",
            [{"id": "s1", "action": "ooa.microsoft365/upload_file",
              "args": {"local_path": "$policy_file", "remote_path": "${remote_folder}/policy_2027.pdf"},
              "out": {"item_id": "item_id"}},
             {"id": "s2", "action": "ooa.microsoft365/create_sharing_link",
              "args": {"item": "${remote_folder}/policy_2027.pdf"}}])
    u["flow"]["variables"] = [{"name": n, "type": "String", "direction": "input", "required": True}
                              for n in ("policy_file", "remote_folder")]
    u, b = fixed(u)
    assert b["s1"]["remote_path"] == "${remote_folder}/" and b["s2"]["item"] == "id:${item_id}"


def test_spreadsheet_name_is_not_a_tab():
    assert not G.name_said("Responses", "Read the NPS responses sheet.")
    assert not G.name_said("Responses", "get all answers from our NPS responses Google Sheet")
    assert G.name_said("Responses", "Read the Responses tab of the 'NPS responses' Google Sheet")
    assert G.name_said("Register", "invoices.csv ka data Register sheet mein A2 se daalo")
    assert G.name_said("Log", "Open the Log sheet of fuel_log.xlsx")


def test_round3_structure_is_kept():
    """Fixing details never touches an iterator id, a separator's spaces or the per-item part of a path, and an
    optional field filled from a column the request never mentions is left out."""
    r = rec("raise a servicenow ticket for every row in laptop_issues.csv and list the names joined by commas; "
            "make a folder per change",
            [{"id": "s1", "action": "ooa.csv/open", "args": {"path": "D:\\IT\\laptop_issues.csv", "session": "i"}},
             {"id": "s2", "action": "core/loop", "args": {"iterator": "ooa.csv/rows", "iterator_args": {"session": "i"},
                                                          "as": "row"},
              "children": [{"id": "s3", "action": "ooa.servicenow/create_record",
                            "args": {"table": "incident", "fields": {"short_description": "$row.Problem",
                                                                     "cmdb_ci": "$row.AssetTag"}}}]},
             {"id": "s4", "action": "ooa.list/join", "args": {"list": "$names", "separator": ", "}},
             {"id": "s5", "action": "ooa.folder/create", "args": {"path": "D:\\Audit\\Changes\\${chg.number}"}}])
    r, a = fixed(r)
    assert a["s2"]["iterator"] == "ooa.csv/rows" and a["s4"]["separator"] == ", "
    assert "cmdb_ci" not in a["s3"]["fields"]
    assert a["s5"]["path"].endswith("\\${chg.number}") and a["s5"]["path"].startswith("${"), a["s5"]["path"]


def test_round3_shared_item_is_called_what_the_request_calls_it():
    r = rec("Share the budget draft with the budget owners: put it on OneDrive (Finance/Budget) and send them an "
            "organisation link, not an attachment.",
            [{"id": "s1", "action": "ooa.microsoft365/upload_file", "description": "Upload budget_v3.xlsx",
              "args": {"local_path": "D:\\Finance\\budget_v3.xlsx", "remote_path": "Finance/Budget/budget_v3.xlsx"},
              "out": {"item_id": "item_id"}},
             {"id": "s2", "action": "ooa.microsoft365/create_sharing_link",
              "args": {"item": "Finance/Budget/budget_v3.xlsx"}}],
            description="Upload the budget draft and email a link.",
            clear="Upload budget_v3.xlsx to Finance/Budget and email the budget owners a link.")
    r, a = fixed(r)
    assert "budget_v3" not in json.dumps(r) and "finance" not in a["s1"]["local_path"].lower(), a["s1"]
    assert "the budget draft" in r["clear"] or "the workbook" in r["clear"], r["clear"]
    assert G.check_record(r) == []


def test_round4_db_type_date_format_and_sql_dialect():
    r = rec("Every Friday pull last month's invoices from the sales database and mail the total to a@b.com",
            [{"id": "s1", "action": "ooa.database/connect", "description": "Connect to the sales database",
              "args": {"database_type": "sqlserver", "server": "$db_server"}},
             {"id": "s2", "action": "ooa.database/query", "description": "Read last month's invoices",
              "args": {"sql": "SELECT Amount FROM invoices WHERE invoice_date >= DATEADD(month, -1, GETDATE())"},
              "out": {"table": "inv"}},
             {"id": "s3", "action": "ooa.datetime/parse", "description": "Read its due date",
              "args": {"text": "$inv.DueDate", "pattern": "dd/MM/yyyy"}, "out": {"value": "due"}},
             {"id": "s4", "action": "ooa.email/send", "args": {"to": "a@b.com", "body": "${due}", **MAIL}}],
            clear="Read last month's invoices from the SQL Server database, parse the due date (dd/MM/yyyy) and "
                  "mail the total to a@b.com.")
    assert {"flow_constant", "date_pattern", "dialect_sql"} <= set(kinds(r)), kinds(r)
    r, a = fixed(r)
    v = {x["name"]: x for x in r["flow"]["variables"]}
    assert v["database_type"]["description"] == "Kind of database (for example sqlserver or postgresql).", v
    assert a["s2"]["sql"].startswith("$") and a["s3"]["pattern"] == "$date_format", a
    assert "dd/MM/yyyy" in v["date_format"]["description"] and "dd/MM/yyyy" not in r["clear"], r["clear"]
    assert G.check_record(r) == []
    said = rec("Parse the due date (dd/MM/yyyy) of a@b.com",
               [{"id": "s1", "action": "ooa.datetime/parse", "args": {"text": "x", "pattern": "dd/MM/yyyy"}}])
    assert "date_pattern" not in kinds(said)


def test_round4_send_only_flow_has_no_mailbox_sign_in():
    r = rec("Email each buyer in D:\\PO\\lines.csv",
            [{"id": "s1", "action": "ooa.csv/read", "args": {"path": "D:\\PO\\lines.csv"}, "out": {"table": "t"}},
             {"id": "s2", "action": "ooa.email/connect", "description": "Sign in to the billing mailbox once",
              "args": {"imap_host": "$imap_host", "user": "$mail_user", "password": "$mail_password"}},
             {"id": "s3", "action": "core/loop", "args": {"iterator": "table_rows", "over": "$t", "as": "ln"},
              "children": [{"id": "s4", "action": "ooa.email/send", "args": {"to": "$ln.Email", **MAIL}}]},
             {"id": "s5", "action": "ooa.email/disconnect", "args": {}}])
    r["steps"] = ["1. Read it -> ooa.csv/read", "2. Sign in to the billing mailbox once -> ooa.email/connect",
                  "3. For each line -> core/loop", "  4. Email the buyer -> ooa.email/send",
                  "5. Sign out of the mailbox -> ooa.email/disconnect"]
    r["flow"]["variables"] = [{"name": n, "type": "String", "direction": "input"} for n in
                              ("imap_host", "mail_user", "mail_password", "smtp_host")]
    assert "unused_session" in kinds(r)
    r, a = fixed(r)
    acts = [s["action"] for s, _ in FX.F.walk(r["flow"]["steps"])]
    assert "ooa.email/connect" not in acts and "ooa.email/disconnect" not in acts, acts
    assert [s["id"] for s, _ in FX.F.walk(r["flow"]["steps"])] == ["s1", "s2", "s3"]
    assert r["steps"] == ["1. Read it -> ooa.csv/read", "2. For each line -> core/loop",
                          "  3. Email the buyer -> ooa.email/send"], r["steps"]
    assert {v["name"] for v in r["flow"]["variables"]} == {"mail_user", "mail_password", "smtp_host"}
    assert G.check_record(r) == []


def test_round4_output_names_sites_selectors_and_sheet1():
    r = rec("dedupe D:\\CRM\\leads_import.csv by Email, read the table on https://x.example.com/p and upload "
            "the file to SharePoint under Shared Documents/Reports; put the total on Teams (Finance > Payables)",
            [{"id": "s1", "action": "ooa.csv/read", "args": {"path": "D:\\CRM\\leads_import.csv"}, "out": {"table": "t"}},
             {"id": "s2", "action": "ooa.csv/write", "args": {"table": "$t", "path": "D:\\CRM\\leads_unique.csv"}},
             {"id": "s3", "action": "ooa.browser/extract_table", "args": {"selector": "table#prices"}},
             {"id": "s4", "action": "ooa.microsoft365/upload_file", "description": "Upload it to the Finance SharePoint site",
              "args": {"local_path": "D:\\CRM\\leads_unique.csv", "remote_path": "Shared Documents/Reports/",
                       "drive": "ourfirm.sharepoint.com:/sites/Finance"}},
             {"id": "s5", "action": "ooa.microsoft365/excel_open", "args": {"remote_path": "$p", "sheet": "Sheet1"}}],
            clear="Read D:\\CRM\\leads_import.csv, drop repeated Email rows, save it as D:\\CRM\\leads_unique.csv, "
                  "open the workbook on sheet Sheet1 and upload it to the Finance SharePoint site.")
    k = kinds(r)
    assert "guessed_selector" in k and "text_detail" in k and "flow_constant" in k, k
    r, a = fixed(r)
    assert "leads_unique" not in r["clear"] and "a new CSV file in D:\\CRM" in r["clear"], r["clear"]
    assert a["s2"]["path"] == "D:\\CRM\\leads_unique.csv"            # the flow still names the file it writes
    assert a["s3"]["selector"] == "$table_selector" and a["s5"]["sheet"].startswith("$"), a
    assert "Finance" not in json.dumps(r["flow"]["variables"]) and "Finance SharePoint" not in r["clear"]
    assert "Sheet1" not in r["clear"], r["clear"]
    assert G.check_record(r) == []
    assert G.site_said("Legal", G.haystack({"request": "Read the list on the Legal site"}))
    assert not G.site_said("Legal", G.haystack({"request": "merge C:\\Legal\\x pdfs, upload to sharepoint"}))


def test_round4_said_back_and_request_words():
    r = rec("for each new hire create the AD user in Employees (must change password) and email a@b.com; check "
            "the price on the portal daily",
            [{"id": "s1", "action": "ooa.active_directory/connect",
              "args": {"url": "$ad_url", "bind_user": "$u", "password": "$p", "base_dn": "OU=Employees,DC=corp,DC=local"}},
             {"id": "s2", "action": "ooa.active_directory/create_user", "args": {"username": "$h.U"}},
             {"id": "s3", "action": "ooa.email/send", "args": {"to": "a@b.com", **MAIL}}],
            clear="For each hire create the AD user, email a@b.com.",
            understand="Check the price on the website every morning. Not said: which website.")
    r, a = fixed(r)
    assert "base_dn" not in a["s1"] and a["s2"]["container_dn"].startswith("$"), a
    assert "create the AD user in Employees (must change password)," in r["clear"], r["clear"]
    assert r["understand"] == "Check the price on the portal every day. Not said: which portal.", r["understand"]
    assert G.check_record(r) == []


def test_round5_sql_schema_and_dialect():
    """A literal SQL keeps only tables, columns and values the request gives (or the whole query it quotes); a
    made-up column no step reads is dropped, otherwise the query is an input; Oracle / ANSI date syntax is one
    kind of database, so with the database type an input the query is the user's."""
    assert G.sql_unsaid("SELECT * FROM payments WHERE status = 'APPROVED' AND pay_date = TRUNC(SYSDATE)",
                        "Export today's APPROVED payments") == [("column", "status"), ("column", "pay_date")]
    assert ("value", "PENDING") in G.sql_unsaid("SELECT * FROM orders WHERE state = 'PENDING'", "orders by state")
    assert G.sql_said("SELECT * FROM orders WHERE status = 'PENDING'",
                      "run 'SELECT * FROM orders WHERE status = 'PENDING'' into D:\\x.csv")      # quoted
    assert G.sql_said("SELECT id FROM ap_invoices WHERE invoice_no = @inv", "look the invoice id up in ap_invoices "
                      "by invoice number")                                          # 'invoice_no' = invoice number
    assert not G.sql_said("UPDATE ar_invoices SET status = 'paid', paid_on = CURRENT_DATE WHERE invoice_no = @r",
                          "UPDATE ar_invoices to paid where reference and amount match")
    assert G.DIALECT_SQL.search("pay_date = TRUNC(SYSDATE)") and G.DIALECT_SQL.search("d >= current_date - 7")
    conn = {"id": "s1", "action": "ooa.database/connect", "args": {"database_type": "$database_type"}}
    r = rec("First query stock where qty_on_hand < reorder_level, then for each one POST an order (sku, reorder_qty)",
            [conn, {"id": "s2", "action": "ooa.database/query", "description": "Find items below their reorder level",
                    "args": {"sql": "SELECT sku, name, qty_on_hand, reorder_level, reorder_qty FROM stock "
                                    "WHERE qty_on_hand < reorder_level"}, "out": {"table": "low"}},
             {"id": "s3", "action": "core/loop", "args": {"items": "$low"}, "children": [
                 {"id": "s4", "action": "core/log", "args": {"message": "${item.sku} ${item.reorder_qty}"}}]}])
    assert "made_up_sql" in kinds(r)
    r, a = fixed(r)
    assert a["s2"]["sql"] == ("SELECT sku, qty_on_hand, reorder_level, reorder_qty FROM stock "
                              "WHERE qty_on_hand < reorder_level"), a["s2"]
    r = rec("Export the approved payments for today from the ERP database to D:\\out\\pay.csv",
            [conn, {"id": "s2", "action": "ooa.database/export_to_file", "description": "Export today's approved payments",
                    "args": {"sql": "SELECT * FROM payments WHERE status = 'APPROVED' AND pay_date = TRUNC(SYSDATE)",
                             "path": "D:\\out\\pay.csv"}}])
    assert {"made_up_sql", "dialect_sql"} <= set(kinds(r)), kinds(r)
    r, a = fixed(r)
    assert a["s2"]["sql"] == "$sql_export_approved_payments" and G.check_record(r) == []
    s = rec("post the number of open tickets from snowflake into #support on slack",
            [{"id": "s1", "action": "ooa.snowflake/execute_statement",
              "args": {"sql": "SELECT COUNT(*) AS total FROM SUPPORT.PUBLIC.TICKETS WHERE status = 'OPEN'"}}],
            clear="Count the open tickets in SUPPORT.PUBLIC.TICKETS and post it in #support.")
    assert ("made_up_sql_text", "clear", "", "SUPPORT.PUBLIC.TICKETS") in G.check_record(s)


def test_round5_made_up_facts_in_texts():
    """A ticket, message or rewrite states only what the request does: 'laptop' for an asset return, 'the CSV is in
    the usual place', 'the password will be shared separately', 'a task was created' for a Jira Bug, 'delayed'
    for an exception, 'the folder we always use for exports' for 'the usual folder'."""
    r = rec("for each leaver raise an incident in ServiceNow for the asset return; when shipments are DELAYED or "
            "EXCEPTION email the customer; ending soon -> a Jira Bug in SUP + a mail to the owner",
            [{"id": "s1", "action": "ooa.servicenow/create_record", "args": {"table": "incident", "fields": {
                "short_description": "Collect laptop from ${p.Name}", "description": "Collect the laptop."}}},
             {"id": "s2", "action": "ooa.jira/create_issue", "description": "Create a Jira Bug in SUP",
              "args": {"project": "SUP", "summary": "${c.Title}"}},
             {"id": "s3", "action": "ooa.email/send", "args": {"to": "$c.Owner", "subject": "${c.Title}",
              "body": "Please decide on the renewal; a task was created.", **MAIL}},
             {"id": "s4", "action": "ooa.email/send", "args": {"to": "$sh.Email", "subject": "${sh.No}",
              "body": "Your shipment is delayed. ${n} rows; the CSV is in the usual place.", **MAIL}}],
            clear="Raise a ServiceNow incident for the laptop, open a Jira Bug and email the owner.")
    r["flow"]["variables"] = [{"name": "status", "type": "String", "direction": "local"}]
    found = {(k, v) for k, w, _, v in G.check_record(r) if k == "made_up_fact"}
    assert {("made_up_fact", "laptop"), ("made_up_fact", "usual place"), ("made_up_fact", "a task was created"),
            ("made_up_fact", "renewal"), ("made_up_fact", "shipment is delayed")} <= found, found
    r, a = fixed(r)
    assert a["s1"]["fields"] == {"short_description": "Asset return: ${p.Name}", "description": "Collect the asset."}
    assert a["s3"]["body"] == "A Jira Bug in SUP was created.", a["s3"]
    assert a["s4"]["body"] == "Your shipment status is now ${status}. ${n} rows.", a["s4"]
    assert "asset return" in r["clear"] and G.check_record(r) == [], G.check_record(r)
    c = {"kind": "clarify", "request": "usual folder me 30 din se purani files delete kar do", "missing": ["folder"],
         "understand": "Delete files older than 30 days from the folder we always use for exports. Not said: which "
                       "folder.", "question": "Which folder should I clean up?"}
    assert "made_up_fact" in kinds(c)
    FX.fix_record(c)
    assert c["understand"].startswith("Delete files older than 30 days from the usual folder."), c["understand"]


def test_round5_step_builder_part_says_only_its_request():
    """A part knows only its request and the known variables: a sentence that names something else and carries no
    value goes ('The pack is out.'), a text left with nothing is an input ('Backup missing' for "Open a Zendesk
    ticket."), and a file the request does not ask to attach is not attached."""
    known = [{"name": "revenue", "type": "Number", "direction": "local"}]
    r = rec("Email the finance controller the summary, then Post the grand total in #it-ops.",
            [{"id": "s1", "action": "ooa.email/send", "args": {"to": "$controller_email", "subject": "Revenue: ${revenue}",
              "body": "Revenue ${revenue}", "attachments": ["$finance_path"], **MAIL}},
             {"id": "s2", "action": "ooa.slack/post_message", "args": {"channel": "#it-ops",
              "text": "The pack is out. Revenue ${revenue}."}}], variables=known, understand=None)
    r.pop("understand")
    r["flow"]["variables"] = [{"name": n, "type": "String", "direction": "input", "required": True}
                              for n in ("controller_email", "finance_path")] + known
    assert {"made_up_text", "made_up_attachment"} <= set(kinds(r)), kinds(r)
    r, a = fixed(r)
    assert "attachments" not in a["s1"] and a["s2"]["text"] == "Revenue ${revenue}.", a
    assert "finance_path" not in {v["name"] for v in r["flow"]["variables"]}
    t = rec("Open a Zendesk ticket.", [{"id": "s1", "action": "ooa.zendesk/create_ticket", "args": {
        "site": "$zendesk_site", "subject": "Backup missing", "description": "The backup file was not found."}}],
            variables=[{"name": "zendesk_site", "type": "String", "direction": "input"}])
    t["flow"]["variables"] = [{"name": "zendesk_site", "type": "String", "direction": "input", "required": True}]
    t, b = fixed(t)
    assert b["s1"]["subject"] == "$ticket_subject" and b["s1"]["description"] == "$ticket_description", b
    assert G.check_record(t) == []


def test_round5_html_table_is_not_posted_to_slack():
    r = rec("keep the items below 1200 and post a table of them to #it-ops",
            [{"id": "s1", "action": "ooa.datatable/to_html", "description": "Turn the cheap items into an HTML table",
              "args": {"table": "$cheap", "borders": True}, "out": {"html": "html"}},
             {"id": "s2", "action": "ooa.slack/post_message", "args": {"channel": "#it-ops", "text": "$html"}}])
    r["steps"] = ["1. Turn the cheap items into an HTML table -> ooa.datatable/to_html",
                  "2. Post it in #it-ops -> ooa.slack/post_message"]
    r["flow"]["variables"] = [{"name": "html", "type": "String", "direction": "local"}]
    assert "html_in_slack" in kinds(r)
    r, a = fixed(r)
    s1 = r["flow"]["steps"][0]
    assert s1["action"] == "ooa.datatable/to_csv_text" and s1["out"] == {"text": "table_text"} and \
        "borders" not in s1["args"] and a["s2"]["text"] == "$table_text"
    assert r["steps"][0] == "1. Turn the cheap items into CSV text -> ooa.datatable/to_csv_text", r["steps"]
    assert G.check_record(r) == []


def test_round6_columns_values_and_schedules():
    """A table column that only copies a row field nobody named goes ('Payer'); a SQL input lists the column read
    from its result ('TOTAL', also when the query wrote 'total'); a close code and a template placeholder are inputs;
    the default Inbox is left out; a merged PDF is not written into the merged folder; a schedule fact needs the
    request's schedule; 'their own group' is a row column."""
    r = rec("download daily_receipts.csv, then UPDATE ar_invoices to paid where reference and amount match; "
            "unmatched ones go to unapplied_cash.csv",
            [{"id": "s1", "action": "ooa.datatable/create_table", "args": {"columns": ["Reference", "Amount", "Payer"]},
              "out": {"table": "unmatched"}},
             {"id": "s2", "action": "core/loop", "args": {"over": "$receipts", "as": "r"}, "children": [
                 {"id": "s3", "action": "ooa.datatable/add_row", "args": {"table": "$unmatched", "values": {
                     "Reference": "$r.Reference", "Amount": "$r.Amount", "Payer": "$r.Payer"}}}]}],
            facts=[["schedule", "daily"]])
    assert {"made_up_column", "made_up_schedule"} <= set(kinds(r)), kinds(r)
    r, a = fixed(r)
    assert a["s1"]["columns"] == ["Reference", "Amount"] and "Payer" not in a["s3"]["values"]
    assert r["facts"] == [] and G.check_record(r) == []
    assert G.schedule_said("Every Monday", "Each Monday: download it") and \
        not G.schedule_said("daily", "Each Monday: download daily_receipts.csv") and \
        not G.schedule_said("Weekly", "move the Weekly Sales Review meeting") and \
        not G.schedule_said("Daily", "clean C:\\Backups\\Daily")
    q = rec("Get yesterday's invoiced total from Snowflake and post it in #finance on Slack",
            [{"id": "s1", "action": "ooa.snowflake/execute_statement", "description": "Query the invoiced total",
              "args": {"sql": "SELECT SUM(amount) AS total FROM SALES.PUBLIC.INVOICES WHERE invoice_date = "
                              "CURRENT_DATE - 1"}, "out": {"table": "result"}},
             {"id": "s2", "action": "ooa.datatable/column_to_list", "args": {"table": "$result", "column": "TOTAL"}}])
    q, b = fixed(q)
    v = {x["name"]: x["description"] for x in q["flow"]["variables"]}
    assert b["s1"]["sql"].startswith("$") and "TOTAL" in v[b["s1"]["sql"][1:]], v
    t = rec("close out all the incidents resolved for over three days; move the out-of-office replies into Deleted "
            "Items; merge all PDFs in C:\\Legal\\Annexures into annexures_combined.pdf and upload it; fill "
            "D:\\t.docx for each customer",
            [{"id": "s1", "action": "ooa.servicenow/update_record", "args": {"fields": {"state": "7",
              "close_code": "Solved (Permanently)"}}},
             {"id": "s2", "action": "ooa.outlook_desktop/move_all", "args": {"folder": "Inbox",
              "subject_contains": "Out of office", "to_folder": "Deleted Items"}},
             {"id": "s3", "action": "ooa.pdf/merge", "args": {"folder": "C:\\Legal\\Annexures", "pattern": "*.pdf",
              "target": "C:\\Legal\\Annexures\\annexures_combined.pdf"}},
             {"id": "s4", "action": "ooa.word/replace_text", "description": "Fill in the customer",
              "args": {"find": "{{Customer}}", "replace_with": "$b.customer"}}])
    assert {("made_up_value", "close_code"), ("made_up_value", "folder"), ("made_up_value", "find"),
            ("made_up_path", "target")} <= {(k, key) for k, _, key, _ in G.check_record(t)}
    t, c = fixed(t)
    assert c["s1"]["fields"]["close_code"] == "$close_code" and "folder" not in c["s2"], c
    assert c["s3"]["target"] == "${output_folder}\\annexures_combined.pdf" and \
        c["s4"]["find"] == "$placeholder_customer" and G.check_record(t) == []
    o = rec("make okta accounts for everyone in interns.csv, put them in Interns + their dept group",
            [{"id": "s1", "action": "core/loop", "args": {"as": "row"}, "children": [
                {"id": "s2", "action": "ooa.okta/add_user_to_group", "description": "Add them to their own group",
                 "args": {"group": "Interns-2026", "user": "$user_id"}}]}])
    o, d = fixed(o)
    assert d["s2"]["group"] == "$row.Department" and G.check_record(o) == []


def test_round6_unasked_steps_apps_and_words():
    """Dropped: a Teams post the request names no app for, an unasked 'their own group' step, "every time new files
    come in" done as one upload of all files, "all the X who still have Y" with no filter. Texts lose ERP, partner,
    salesperson, 'Please approve or reject.', 'Let's talk about the plan.'; a clarify keeps 'the spreadsheet thing'
    and 'every evening'; the rewrite names no file the flow makes."""
    def dropped(r):
        try:
            FX.fix_record(r)
        except FX.Unfixable:
            return True
        return False
    assert dropped(rec("score the leads and if 75 or higher post it in Pipeline",
                       [{"id": "s1", "action": "ooa.microsoft365/teams_message",
                         "args": {"team_name": "$team_name", "channel_name": "Pipeline", "message": "Hot"}}]))
    assert dropped(rec("add each one to Interns", [{"id": "s1", "action": "core/loop", "args": {"as": "row"},
                       "children": [{"id": "s2", "action": "ooa.okta/add_user_to_group",
                                     "description": "Add them to their own group", "args": {"group": "$row.Team"}}]}]))
    assert dropped(rec("Every time new files come into C:\\GST I upload them to SharePoint",
                       [{"id": "s1", "action": "ooa.file/list", "args": {"folder": "C:\\GST"}}],
                       clear="Upload every file in C:\\GST to SharePoint."))
    assert dropped(rec("send a mail to all the leavers who still have a laptop listed in Admin/assets.xlsx",
                       [{"id": "s1", "action": "core/loop", "args": {"as": "r"}, "children": [
                           {"id": "s2", "action": "core/log", "args": {"message": "${r.Email}"}}]}]))
    r = rec("Dump the payments into D:\\p.csv, upload it to the SFTP and let Alerts know; for every claim "
            "over 25,000 email the manager; mail each person below target",
            [{"id": "s1", "action": "ooa.email/send", "description": "Email the manager",
              "args": {"to": "$c.Mgr", "subject": "Claim", "body": "${c.Name} claimed ${c.Amt}. Please approve or "
                       "reject.", **MAIL}},
             {"id": "s2", "action": "ooa.email/send", "description": "Email them their gap",
              "args": {"to": "$p.Email", "subject": "Target", "body": "You are at ${p.A}. Let's talk about the plan.",
                       **MAIL}}],
            clear="Export the payments from the ERP database to D:\\p.csv, upload it to the partner SFTP "
                  "server and send Alerts the count and hash; for each salesperson whose Achieved is below Target, "
                  "email them.")
    assert {"made_up_fact"} <= set(kinds(r))
    r, a = fixed(r)
    assert r["clear"] == ("Export the payments from the database to D:\\p.csv, upload it to the SFTP server "
                          "and let Alerts know; for each person who is below target, email them."), r["clear"]
    assert a["s1"]["body"] == "${c.Name} claimed ${c.Amt}." and a["s2"]["body"] == "You are at ${p.A}.", a
    c = {"kind": "clarify", "request": "update the spreadsheet thing with the new Salesforce leads every evening",
         "missing": ["sheet"], "question": "Which sheet or file do you mean?",
         "understand": "Add the new leads from Salesforce to the excel thing. Not said: which sheet."}
    assert {"text_changed", "dropped_ask"} <= set(kinds(c))
    FX.fix_record(c)
    assert c["understand"] == "Add the new leads from Salesforce to the spreadsheet thing every evening. Not said: " \
                              "which sheet.", c["understand"]
    w = rec("Please convert C:\\Admin\\c.docx into PDF format and send it to a@ourfirm.com",
            [{"id": "s1", "action": "ooa.word/save_as", "args": {"path": "C:\\Admin\\c.pdf", "format": "pdf"}}],
            clear="Save C:\\Admin\\c.docx as a PDF (C:\\Admin\\c.pdf) and email it to a@ourfirm.com.")
    assert "text_detail" in kinds(w)
    w, _ = fixed(w)
    assert "(C:\\Admin\\c.pdf)" not in w["clear"] and G.check_record(w) == [], w["clear"]
    assert FX.round6_texts(w, []) is None and FX.G._PAREN_PATH.sub("", "a PDF (C:\\Admin\\c.pdf)") == "a PDF"


def test_round7_folders_schedules_subjects_columns():
    """A folder prefix of the source file is not the user's folder; 'Reports/Weekly' is no schedule; a made-up
    subject filter is an input; an unasked sprint clause goes; no made-up column in the rewrite; 'let X know'
    is not 'the count and hash'; a clarify keeps 'the usual people' and 'every Monday'."""
    assert G.judge("D:\\Scans\\Payslips", G.norm("split D:\\Scans\\payslips_all.pdf by 1")) == "invented"
    assert G.judge("C:\\Scans\\Cheques", G.norm("split C:\\Scans\\cheques.pdf by 1")) == "invented"
    assert G.judge("D:\\Scans", G.norm("split D:\\Scans\\payslips_all.pdf by 1")) == "said"
    assert not G.schedule_said("Weekly", "save a copy on OneDrive under Reports/Weekly")
    assert G.schedule_said("Weekly", "every week save a copy on OneDrive under Reports/Weekly")
    r = rec("move all the Jira notifications in my outlook into Inbox/Jira",
            [{"id": "s1", "action": "ooa.outlook_desktop/move_all", "description": "Move the Jira notifications to x",
              "args": {"folder": "Inbox", "subject_contains": "[JIRA]", "to_folder": "Inbox/Jira"}},
             {"id": "s2", "action": "ooa.jira/search", "args": {"jql": "sprint in openSprints() AND status = 'Done'"}}],
            clear="Move every email of Inbox with '[JIRA]' in the subject to Inbox/Jira in desktop Outlook.")
    r, a = fixed(r)
    assert a["s1"] == {"subject_contains": "$subject_text", "to_folder": "Inbox/Jira"}, a["s1"]
    assert a["s2"]["jql"] == "status = 'Done'", a["s2"]
    assert r["clear"] == "Move the Jira notifications to Inbox/Jira in desktop Outlook.", r["clear"]
    m = rec("When someone claims more than 15,000 in D:\\F\\c.xlsx, I email their manager.",
            [{"id": "s1", "action": "core/if", "args": {"condition": "$c.Amount > 15000"}},
             {"id": "s2", "action": "ooa.email/send", "args": dict(MAIL, to="$c.ManagerEmail", subject="Claim",
                                                                    body="${c.Employee} claimed ${c.Amount}.")}],
            clear="Read D:\\F\\c.xlsx; for each one where Amount is over 15,000, email their manager (ManagerEmail).")
    m, _ = fixed(m)
    assert m["clear"] == "Read D:\\F\\c.xlsx; for each one over 15,000, email their manager.", m["clear"]
    h = rec("Encrypt D:\\p.csv, hash it, push it to the SFTP /inbound and let a@ourfirm.com know",
            [{"id": "s1", "action": "core/log", "args": {"message": "Done."}}],
            clear="Encrypt D:\\p.csv, hash it, upload it to /inbound and send a@ourfirm.com the count and hash.")
    h, _ = fixed(h)
    assert h["clear"].endswith("and let a@ourfirm.com know."), h["clear"]
    c = {"kind": "clarify", "request": "plot the sales figures every Monday and send it to the usual people",
         "missing": ["data"], "question": "Where does the sales data come from?",
         "understand": "Make a chart of the sales numbers and email it to the right person. Not said: the data."}
    FX.fix_record(c)
    assert c["understand"] == "Make a chart of the sales numbers and email it to the usual people every Monday. " \
                              "Not said: the data.", c["understand"]
    d = {"kind": "clarify", "request": "read the rate from the portal daily and share it in #pricing",
         "missing": ["website"], "question": "Which website?",
         "understand": "Check the rate on the portal every day and post it in #pricing. Not said: which portal."}
    FX.fix_record(d)
    assert "daily" not in d["understand"], d["understand"]


def test_extra_sft_files_are_grounded():
    """The shipped files: no made-up detail, no bare reference in text, every clarify has 'missing', and the fix
    has nothing left to do."""
    assert EXTRA
    for p in EXTRA:
        for i, line in enumerate(open(p, encoding="utf-8"), 1):
            r = json.loads(line)
            assert G.check_record(r) == [], (os.path.basename(p), i, G.check_record(r))
            assert FX.fix_record(copy.deepcopy(r)) == [], (os.path.basename(p), i)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
