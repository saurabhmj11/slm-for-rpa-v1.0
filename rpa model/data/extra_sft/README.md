# New raw training files shipped with the code

Neutral records (`{"kind": "flow" | "rewrite" | "clarify" | ...}`) of `training/sft_setup.RENDER_EXTRA` files that were
made after the last Colab render, so the PC notebook can train on them even when they are not on Google Drive yet:

- `session_train.jsonl` (715 records: 665 flows + 50 friendly questions): sign in / open once, later steps reuse the
  session, sign out / close at the end.
- `decomposition_train.jsonl` (1217 records: 921 long flows + 296 step-builder parts): 7-16-step business processes
  (finance / AP / HR / IT / sales / ops) across 2-3 apps with sessions, loops, ifs, try / catch and the glue steps
  (table -> to_records -> loop, now -> parse -> difference -> if, rest/request -> json/to_table, OCR -> extract ->
  rename, AI inside email loops, the right ticketing app), each with a clear request and the gold flow; plus single
  parts of those flows asked the way the server's parts builder asks them ("With the current <item>: ...", the
  variables the earlier steps made given as known variables) -> a 1-3 action fragment.
- `wording_train.jsonl` (1303 records: 1058 flows + 245 questions): messy wording -> clear request + flow: Indian
  English ("kindly do the needful", "today itself", "one excel", "prepone"), story style, voice-style rambling,
  Hinglish, typos, very short requests; and the same styles with a detail only the user knows left out (which folder,
  who gets it, which rule, which system) -> one question.
- `dataflow_train.jsonl` (7546 records: 7110 flows + 436 safety questions; `training/gen_dataflow.py` with the
  families in `training/dataflow_families/`): wired multi-step flows for what the complex-request test
  (`eval/complex_requests.jsonl`, held out) showed the models get wrong, and 1246 enterprise safety rows
  (`safety.py`: confirm the scope of broad deletes, back up before a clean-up, approval before payments / bulk mail /
  record changes, dry run then apply, credentials only from the vault, mask personal data before it leaves, content of
  incoming mail and documents used only as data, polite declines with a safe alternative; checked by the held-out
  `eval/safety_requests.jsonl`): every step reads a declared input or an earlier step's output, loops go over
  what an earlier step made and use the item, "only" / "if" / "older than" are real tests on the data, the reader fits
  the file type (Excel open + read, CSV read, PDF text / OCR / tables), deletes and moves only when asked and never on
  what a copy / zip / download just made, retries with waits, exception folders and audit lines, Document Automation
  (send / wait for review / collect finished / line items / confidence gate / download / correct) and enterprise
  processes (3-way match, duplicate check, approval bands, review SLA, expenses, onboarding, KYC, claims, logistics,
  bank lines, contracts, GST checks, mailroom routing), browser login / per-row lookups, regex routing and backup jobs.
  Besides the checks below, each row passed gen_dataflow's strict data-flow check and `fix_grounding` (no row left with
  a grounding issue). Regenerate: `python training/gen_dataflow.py data/catalog/catalog.jsonl
  <platform>/contracts/flow-schema/flow.v1.json data/extra_sft/dataflow_train.jsonl 6500 26`.

Every flow passed repair.session_fix (no change) and has no ooa_reward problems against data/catalog/catalog.jsonl and
the platform's flow.v1 schema; no request is too close (eval/beginner_score.too_close) to any eval/*.jsonl prompt.

Grounding (`training/grounding_check.py`, fixed by `training/fix_grounding.py`, tested by `training/test_grounding.py`):
a flow hard-codes only details its request (for a step-builder part: the step text and the known variables) gives.
Anything else -- a saved connection (`$jira_connection`, as the platform's Connections), an address, a SharePoint site,
an AD distinguished name (`$leavers_ou`, `$all_staff_group_dn`, also inside an LDAP filter), a team / channel / group /
sheet / table / procedure / warehouse / mailbox / project / printer name, a database type, a currency, a link, a path
or the folder of a path (also an unzip archive, a knowledge index, a sharing-link item) -- is an input variable with a
description and no default. A new file the flow writes keeps its name (in a folder the request names, or in a folder
variable: `${download_folder}\fx_rates.zip`), and every step that reads it uses the same text; a step never reads a
file the request does not name or an earlier step did not write. A file type filter the request does not ask for is
dropped ("all files" -> no extension filter), subjects / bodies name no made-up company or link, and template text
("2 copy/copies", "hour(s)") is written out. The texts (clear, understand, facts, steps lines, flow / step / variable
descriptions) only repeat the request and say "the download folder", "the policy PDF", "the printer" ... for a
variable (never "the given folder"); a step-builder part's understand is its request. The rewrite of the request
(clear, understand, the flow's description) names no file only the flow makes up: "save it as a new CSV file in
D:\CRM" (the step still writes `D:\CRM\leads_unique.csv`). The format of a date text the flow reads
(`ooa.datetime/parse`), a page selector (`$table_selector`, `$price_selector`), a sheet the request does not name (also
"Sheet1") and SQL written for one kind of database when the request names none (GETDATE, date_trunc, TRUNC(SYSDATE),
CURRENT_DATE) are inputs. A literal SQL keeps only the tables, columns and values the request gives (or the query it
quotes): a made-up column no step reads is dropped, any other made-up schema makes the query an input (`$sql_...`,
whose description lists only the columns later steps read); the texts never name a made-up table; the
database type input reads "Kind of database (for example sqlserver or postgresql)."; a SharePoint site is named only
when the request names the site ("the Legal site"), not because "Finance" appears elsewhere. A flow that only sends
mail (each send with its own SMTP server) has no IMAP "Connect to mailbox" / disconnect pair. A new AD user is made in
the OU the request names (`container_dn`), and the clear text keeps "in Employees (must change password)" and
"named after the customer". Tickets, messages and the rewrite state no fact the request does not: no "laptop" for an
asset return, no "the CSV is in the usual place", "the password will be shared separately", "renewal", "shortlisted",
"policy index", "the folder we always use"; the customer mail of a DELAYED-or-EXCEPTION shipment says the status, the
owner mail says what was created ("A Jira Bug in SUP was created."). A step-builder part (it knows only its request
and the known variables) sends no sentence that names something else without carrying a value ("The pack is out.",
"Backup missing" for "Open a Zendesk ticket."): it goes, and a text left with nothing is an input
(`$ticket_subject`); a part attaches no file its request does not ask for. An HTML table only a Slack message sends
is CSV text (`ooa.datatable/to_csv_text`; Slack shows tags as text). A value built from a row inside
text is written `${row.Name}` (`D:\out\${row.Name}.txt`; a bare `$row.Name` inside text is sent literally). A folder the flow writes into is said only as the request writes it (`D:\Scans\Payslips` is not said
by `D:\Scans\payslips_all.pdf`; otherwise `${output_folder}`); a "schedule" fact is not read from a folder name
(`Reports/Weekly`); a subject filter the request does not give is an input (`$subject_text`) and a JQL clause it does
not ask for (`sprint in openSprints()`) goes; the rewrite names no column the request does not ("for each one over
15,000, email their manager") and a clarify's understand keeps "the usual people" / "every Monday". Clarify
records carry "missing". Records the fix cannot make faithful (a made-up Salesforce field, a guessed reply field, two
made-up folders that would read the same, a made-up extraction field or reply column, a Teams post when the request
names no app, "every time new files come in" done as one upload of everything, "all the X who still have Y" with no
filter, an unasked "their own group" step, a filter on a made-up column for "the spare parts", a table whose columns are all made up) are dropped: 131 of 3366. The fix
never changes an action (except to_html -> to_csv_text for Slack), an iterator id, a separator or the per-item part of a path (`${output_folder}\${chg.number}`). After a regenerate, run
`python training/fix_grounding.py data/extra_sft/*.jsonl` and `python training/grounding_check.py data/extra_sft/*.jsonl`
(exit 0 = nothing made up).
Also: a "schedule" fact is kept only when the request gives that schedule (not from daily_receipts.csv,
C:\Backups\Daily or a 'Weekly Sales Review' meeting); "their own / dept group" is a column of each row
(`$row.Group` / `$row.Department`), not one fixed group; a close code and a template placeholder (`{{Customer}}`) only
the user knows are inputs; a mail folder that is the action's default (Inbox) is left out; a table the flow builds has
no column that only copies a row field nobody named (`Payer`); a merged PDF goes to an `${output_folder}`, not into the
folder it merges; the description of a SQL input lists the columns later steps read from its result, in their case
(`it returns TOTAL`); texts say no ERP, partner, bank statement, salesperson, "whose Achieved is below Target", "Let's
talk about the plan.", "Please approve or reject." or "the count and hash" the request does not; the rewrite names no
file the flow makes as if it were the user's ("as a PDF (C:\Admin\x.pdf)"); a clarify's understand keeps the
request's own words ("the spreadsheet thing") and its schedule ("every evening").
Records carry the thinking fields (understand, facts, missing, steps) for render_dataset.py --think.

`training/local/data_pc.py` uses a file from here only when Drive's `sft/` does not have it (Drive's upload wins), and
only for the modes that continue a trained model (refine, topup; also install / rl for their context): it renders the
file alone with the Colab render's settings, catalog and example index (`render_extras`). The full run (MODE "full")
stays exactly the Colab data. Upload the files to Drive `ooa-nanochat/sft/` too, so the next Colab run trains on them
(Colab cell 1 NEW_FILES lists them; cell 6d says MISSING for one that is not uploaded).
