"""Deterministic grounding fix for the neutral SFT records in data/extra_sft/ (see grounding_check.py).

    python fix_grounding.py FILE.jsonl ... [--check] [--verbose]

Rewrites each file in place (idempotent: a fixed file comes out unchanged) and DROPS the records it cannot make
faithful cleanly (a made-up Salesforce field, a guessed reply field, a text that still names a made-up detail or
reads badly after the rewrite), printing how many per file and why.

  - a detail the request does not give (a saved connection, an address, a SharePoint site, an AD distinguished name,
    a team / channel / group / sheet / table / procedure / warehouse / mailbox / project / printer name, a database
    type, a currency, a link, a path or the folder of a path) becomes an input variable with a clear name, a
    description and no default. A path whose file name the request gives (or a new file the flow writes) but not
    its folder keeps the name and gets a folder variable ("${download_folder}\\catalog.zip").
  - every copy is replaced the same way: the step that writes a path and every step that reads it (an unzip of the
    downloaded archive, a sharing link of the uploaded item, an attachment of the written report), a DN inside an
    LDAP filter, a path inside a message or a ticket description ("${backup_file} was not found.").
  - a file type filter the request does not ask for ('*.csv' for "the exports", extension 'pdf' for "every file")
    is dropped ('*' / no filter); a made-up company name or link in a subject / body goes; template text
    ("2 copy/copies", "hour(s)") is written out.
  - the record's texts (clear, understand, steps lines, flow / step descriptions) say "the saved Jira connection",
    "the download folder", "the workbook", "the printer" ... instead of the made-up value, and nothing the request
    says is rewritten; facts the request does not give are dropped. A step-builder part's understand stays its
    request.
  - a bare $row.Name inside other text (sent literally by the runner) is written ${row.Name}.
  - clarify records without a "missing" field get the slots their question asks for (MISSING_BY_REQUEST).
--check only reports what would change. Standard library only."""
import argparse, collections, copy, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ooa_format as F
import grounding_check as G

_REF = G._REF

APP_NAMES = {"jira": "Jira", "zendesk": "Zendesk", "google": "Google", "servicenow": "ServiceNow",
             "salesforce": "Salesforce", "microsoft365": "Microsoft 365", "slack": "Slack"}

# key -> (variable name, words used in the texts, description)
NAMES = {
    "drive": ("sharepoint_site", "the SharePoint site", "SharePoint site (host:/sites/Name) to upload to."),
    "site": ("sharepoint_site", "the SharePoint site", "SharePoint site (host:/sites/Name)."),
    "team_name": ("team_name", "the team", "Microsoft Teams team to post in."),
    "channel_name": ("channel_name", "the channel", "Channel of the team to post in."),
    "channel": ("channel", "the channel", "Channel to post in."),
    "group": ("group_name", "the group", "Group to add the users to."),
    "groups": ("group_name", "the group", "Group to add the users to."),
    "assignment_group": ("assignment_group", "the assignment group", "Assignment group of the new record."),
    "warehouse": ("warehouse", "the warehouse", "Warehouse that runs the query."),
    "procedure": ("procedure_name", "the procedure", "Stored procedure to call."),
    "table_name": ("table_name", "the table", "Table to load into."),
    "sheet": ("sheet_name", "the sheet", "Sheet (tab) of the workbook."),
    "sheet_name": ("sheet_name", "the sheet", "Sheet (tab) of the workbook."),
    "mailbox": ("shared_mailbox", "the shared mailbox", "Shared mailbox to read."),
    "project": ("project", "the project", "Project to create the items in."),
    "owner": ("repo_owner", "the repository owner", "Owner (user or organisation) of the repository."),
    "url": ("api_url", "the API address", "Address (URL) to call."),
    "warehouse_id": ("warehouse_id", "the warehouse", "Warehouse id."),
    "pattern": ("file_pattern", "the matching", "Name pattern of the files (for example *.csv)."),
    "from_contains": ("sender_email", "the sender", "Sender address of the emails."),
    "printer": ("printer_name", "the printer", "Printer to print on."),
    "database_type": ("database_type", "the database", "Kind of database (for example sqlserver or postgresql)."),
    "from_currency": ("from_currency", "the source currency", "Currency code the amounts are in (for example USD)."),
    "to_currency": ("to_currency", "the target currency", "Currency code to convert to (for example EUR)."),
    "to_folder": ("mail_folder", "the mail folder", "Mail folder to move the emails to."),
    "folder_id": ("folder_id", "the folder", "Folder id."),
}
# AD distinguished names: key -> (variable, description head)
DN_NAMES = {"target_ou_dn": ("target_ou", "Distinguished name (DN) of the OU to move the user to"),
            "base_dn": ("base_ou", "Distinguished name (DN) of the OU the users are created in"),
            "container_dn": ("target_ou", "Distinguished name (DN) of the OU the users are created in"),
            "group_dn": ("group_dn", "Distinguished name (DN) of the group"),
            "filter": ("group_dn", "Distinguished name (DN) of the group"),
            "ou": ("target_ou", "Distinguished name (DN) of the OU"), "ou_dn": ("target_ou", "Distinguished name of the OU"),
            "dn": ("user_dn", "Distinguished name (DN) of the user"),
            "user_dn": ("user_dn", "Distinguished name (DN) of the user")}
EMAIL_KEYS = {"to", "cc", "bcc", "attendees", "recipients", "recipient", "email", "emails", "mailbox", "reply_to"}
PATH_KEYS = {"path", "paths", "local_path", "remote_path", "target", "source", "attachments", "file", "files",
             "archive", "index_file", "item", "public_key_file", "private_key_file", "key_file", "save_to",
             "report_path", "documents", "target_path", "output_path", "template", "template_path", "workbook",
             "new_path", "output", "dest", "destination"}
FOLDER_KEYS = {"folder", "target_folder", "local_folder", "remote_folder", "source_folder", "output_folder",
               "save_to"}

# what a file is called in a text, by its extension
NOUNS = {"xlsx": "workbook", "xls": "workbook", "xlsm": "workbook", "csv": "CSV file", "pdf": "PDF",
         "txt": "text file", "log": "log file", "docx": "document", "doc": "document", "zip": "zip file",
         "json": "JSON file", "xml": "XML file", "idx": "index file", "py": "script", "ps1": "script",
         "asc": "key file", "pptx": "presentation", "jpg": "image", "png": "image", "bak": "backup file",
         "pgp": "encrypted file"}

# clarify records without "missing": the slots their question asks for (ooa_format.MISSING_WORDS / ASK_SLOTS)
MISSING_BY_REQUEST = {
    "update the accounts in salesforce": ["records", "details"],
    "sign in to salesforce and pull the report": ["data", "place"],
    "salesforce wale leads ko assign kar do": ["records", "recipient"],
    "connect to sf and close the old ones": ["records", "condition"],
    "upload the files to the customer in salesforce": ["files", "records"],
    "raise tickets in servicenow for these": ["records", "details"],
    "servicenow login karke update kar do": ["records", "details"],
    "close the servicenow stuff": ["records", "condition"],
    "send me the servicenow list every day": ["list", "place"],
    "get the workday report": ["report", "place"],
    "load the file into workday": ["file", "details"],
    "workday se data chahiye": ["data", "place"],
    "fix the okta accounts": ["details", "records"],
    "add them to the group in okta": ["records", "details"],
    "okta mein naye log daal do": ["list", "details"],
    "offboard him": ["records", "details"],
    "run the databricks job": ["details", "recipient"],
    "query databricks and send it": ["data", "recipient"],
    "export from snowflake": ["data", "place"],
    "load the files to snowflake": ["files", "details"],
    "snowflake mein data update kar do": ["records", "details"],
    "send these to kafka": ["data", "details"],
    "read the kafka messages": ["details", "place"],
    "create the jira tickets": ["list", "details"],
    "move my jira tickets": ["records", "details"],
    "jira wale tickets ka report bhejo": ["records", "recipient"],
    "use the saved jira connection and comment": ["records", "details"],
    "clean up zendesk": ["details", "condition"],
    "make tickets from the emails": ["folder", "condition"],
    "zendesk tickets pe tag laga do": ["records", "details"],
    "sign in to office 365 and send the file": ["file", "recipient"],
    "update the excel on onedrive": ["file", "sheet"],
    "post it on teams": ["details", "place"],
    "move the mails": ["records", "folder"],
    "onedrive excel mein entry kar do": ["file", "details"],
    "disable the user in microsoft": ["records", "details"],
    "add the tasks to planner": ["list", "place"],
    "go through the teams chat": ["details", "condition"],
    "upload the files to the server": ["files", "place"],
    "get the files from the ftp": ["files", "place"],
    "sftp pe purani files hata do": ["folder", "condition"],
    "open the csv and do the needful": ["file", "what"],
    "clean the excel": ["file", "what"],
    "update the google sheet": ["sheet", "details"],
    "save the attachments from the shared mailbox": ["folder", "place"],
    "outlook se mails archive kar do": ["folder", "place"],
    "run my python for each row": ["file", "data"],
    "watch the folder": ["folder", "what"],
    "keep checking the program": ["details", "recipient"],
    "tell me when a new incident comes": ["app", "place"],
}

_BARE = re.compile(r"(?<![\w{$])\$([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+)(?!\$)")
_FILE_EXT = {"txt", "csv", "pdf", "xlsx", "xls", "docx", "doc", "json", "xml", "zip", "html", "png", "jpg", "msg", "log"}


# a text noun right before a made-up value already names it ('the policy index D:\\KB\\x.idx')
TEXT_NOUNS = ("index", "file", "workbook", "folder", "sheet", "document", "report", "template", "script", "key",
              "list", "log", "archive", "PDF", "mailbox", "printer", "site", "warehouse", "procedure", "table",
              "project", "channel", "team", "group")


class Unfixable(Exception):
    """A record the fix cannot make faithful cleanly: it is dropped."""


def braced_refs(value):
    """'D:\\out\\$row.Name.txt' -> 'D:\\out\\${row.Name}.txt': a bare dotted reference inside other text is sent
    literally by the runner; ${...} inserts the value. A last part that is a file extension is not a field."""
    if not isinstance(value, str) or "$" not in value or G._FULL_REF.fullmatch(value.strip()):
        return value

    def rep(m):
        parts = m.group(1).split(".")
        tail = ""
        if len(parts) > 2 and parts[-1].lower() in _FILE_EXT:
            tail = "." + parts.pop()
        return "${" + ".".join(parts) + "}" + tail
    keep = G._INTERP_OK.split(value)
    seps = G._INTERP_OK.findall(value)
    out = _BARE.sub(rep, keep[0])
    for sep, rest in zip(seps, keep[1:]):
        out += sep + _BARE.sub(rep, rest)
    return out


def plural_text(text):
    """Template text: '2 copy/copies' -> '2 copies', '1 hour(s)' -> '1 hour', 'ticket(s)' -> 'tickets'."""
    if not isinstance(text, str):
        return text

    def slash(m):
        n, a, b = m.group(1), m.group(2), m.group(3)
        if b.lower() not in (a.lower() + "s", a.lower() + "es", a.lower()[:-1] + "ies"):
            return m.group(0)
        return f"{n} {a if n == '1' else b}"
    t = re.sub(r"\b(\d+) (\w+)/(\w+)\b", slash, text)
    t = re.sub(r"\b(\d+) (\w+)\(s\)", lambda m: f"{m.group(1)} {m.group(2)}" + ("" if m.group(1) == "1" else "s"), t)
    return re.sub(r"\b(\w+)\(s\)", r"\1s", t)


def _ext(name):
    m = re.search(r"\.([A-Za-z0-9]{2,5})$", name or "")
    return m.group(1).lower() if m else ""


def folder_role(action, key):
    """(variable name, words) for the folder of a path a step uses."""
    a = action or ""
    if key in ("remote_path", "remote_folder") or a.startswith("ooa.microsoft365/") and key == "item":
        return "remote_folder", "the remote folder"
    if a.endswith("/download_files") and key == "folder" or a.endswith("/delete_files") or \
            a.startswith(("ooa.file_transfer/", "ooa.sftp/", "ooa.ftp/")) and key == "folder":
        return "remote_folder", "the remote folder"
    if re.search(r"/(?:download_file|download|drive_download|download_files)$", a):
        return "download_folder", "the download folder"
    if a.endswith("/unzip") and key == "folder":
        return "extract_folder", "the extract folder"
    if key == "archive":
        return "download_folder", "the download folder"
    if re.search(r"save_attachments|save_mail_attachments|save_all", a):
        return "attachments_folder", "the attachments folder"
    if G.is_producer(a, key) or key in ("target", "target_folder", "output_path", "output_folder"):
        return "output_folder", "the output folder"
    if key in ("source", "source_folder") or a.startswith("ooa.file/list") or a.startswith("core/loop"):
        return "source_folder", "the source folder"
    return "input_folder", "the input folder"


def file_role(action, key, value):
    """(variable name, words, description head) for a whole made-up file path a step reads."""
    ext = _ext(G.path_parts(value)[1])
    noun = NOUNS.get(ext, "file")
    if key == "index_file":
        return "index_file", "the index file", "Index file of the documents"
    if key in ("public_key_file", "private_key_file", "key_file"):
        return "key_file", "the key file", "Key file"
    if key == "file" and ext in ("py", "ps1", "bat", "vbs", "js"):
        return "script_file", "the script", "Script file"
    base = {"workbook": "workbook_path", "CSV file": "csv_file", "PDF": "pdf_file", "text file": "text_file",
            "document": "document_path", "zip file": "zip_file", "image": "image_file",
            "backup file": "backup_file"}.get(noun, "file_path")
    if key in ("local_path",) and noun == "file":
        base = "local_file"
    return base, f"the {noun}", noun[0].upper() + noun[1:]


_ACTION_ID = re.compile(r"(?:ooa|core)\.?[a-z0-9_.]*/[a-z0-9_]+")


class Fixer:
    def __init__(self, rec):
        self.rec = rec
        self.flow = rec.get("flow")
        self.hay = G.haystack(rec)
        self.request = rec.get("request") or ""
        self.vars = {v["name"]: v for v in (self.flow or {}).get("variables") or [] if isinstance(v, dict)}
        self.exact = {}               # literal -> replacement text (a whole value)
        self.folders = {}             # folder literal -> (variable reference, words)
        self.text_subs = []           # (literal or pattern, words for the record's texts)
        self.drop_args = []           # (step, key) arguments to remove
        self.notes = []
        self.used_words = {}          # words -> literal, to keep two values from reading the same in a text
        self.keep_desc = set()        # new variables whose description is written as it is ('e.g. dd/MM/yyyy')

    # ------------------------------------------------------------------ variables
    def new_var(self, base, description):
        name, k = base, 2
        while name in self.vars and self.vars[name].get("description") != description:
            name, k = f"{base}_{k}", k + 1
        if name not in self.vars:
            v = {"name": name, "type": "String", "direction": "input", "required": True, "description": description}
            self.flow.setdefault("variables", [])
            ins = [i for i, x in enumerate(self.flow["variables"]) if x.get("direction") == "input"]
            self.flow["variables"].insert(ins[-1] + 1 if ins else 0, v)
            self.vars[name] = v
        return name

    def words_for(self, literal, words):
        """Two different made-up values must not read the same in one text: the second is not fixable cleanly."""
        old = self.used_words.get(words)
        if old is not None and old != literal:
            raise Unfixable(f"two values read as {words!r}")
        self.used_words[words] = literal
        return words

    def email_name(self, key, value):
        local = value.split("@")[0].lower()
        toks = [t for t in re.split(r"[._+-]", local) if t]
        hay = G.words_hay(self.hay)
        said = [t for t in toks if re.search(r"(?<![a-z])" + re.escape(t) + r"(?![a-z])", hay)]
        if said and len(said) == len(toks) or (said and len("".join(said)) >= 4):
            return "_".join(said) + "_email", f"the {' '.join(said)} address"
        if key == "mailbox":
            return "shared_mailbox", "the shared mailbox"
        role = {"attendees": "attendee", "cc": "cc", "from_contains": "sender", "sender": "sender",
                "from": "sender"}.get(key, "recipient")
        return f"{role}_email", f"the {role} address"

    # ------------------------------------------------------------------ deciding one literal
    def decide(self, step, key, value, producer):
        """Record how a made-up literal is replaced (self.exact / self.folders) and how the texts say it."""
        if value in self.exact:
            return
        action = step.get("action") or ""
        desc = (step.get("description") or "").rstrip(".")
        for_desc = f" (for: {desc})." if desc else "."
        if key == "connection":
            args = step.get("args") or {}
            it = args.get("iterator_args") if isinstance(args.get("iterator_args"), dict) else {}
            src = args.get("iterator") if isinstance(args.get("iterator"), str) else it.get("source")
            tk = (src if isinstance(src, str) and "/" in src else action).split("/")[0].split(".")[-1]
            if tk in ("core", "triggerloop"):
                tk = "app"
            app = APP_NAMES.get(tk, tk.capitalize())
            name = self.new_var(f"{tk}_connection", f"Saved {app} connection (under Connections).")
            self.exact[value] = "$" + name
            self.text_subs.append((value, self.words_for(value, f"the saved {app} connection")))
        elif G._EMAIL.fullmatch(value.strip()):
            base, words = self.email_name(key, value.strip())
            name = self.new_var(base, f"Email address{for_desc}" if desc else "Email address.")
            self.exact[value] = "$" + name
            self.text_subs.append((value, self.words_for(value, words)))
        elif G._DN_PART.search(value):
            self.decide_dn(key, value)
        elif key == "extension" or key in ("pattern", "name_pattern") and re.fullmatch(r"\*\.\w+", value.strip()):
            ext = value.strip().lstrip("*.").lower()
            self.exact[value] = None if key == "extension" else "*"
            self.text_subs.append((re.compile(r"\*\." + re.escape(ext) + r"\s+(?=files?\b)", re.I), ""))
            self.text_subs.append((re.compile(r"\b(?:the )?" + re.escape(ext) + r" (files?|attachments?)\b", re.I),
                                   r"the \1"))
            self.text_subs.append((re.compile(r"\*\." + re.escape(ext) + r"\b", re.I), "the files"))
        elif key == "range":
            self.exact[value] = value.split("!", 1)[1]
        elif key == "location":
            self.exact[value] = None
            self.text_subs.append((re.compile(r",? (?:in|at|on) " + re.escape(value) + r"\b(?! ?[\\/])"), ""))
        elif key in ("from_currency", "to_currency"):
            base, words, d = NAMES[key]
            name = self.new_var(base, d)
            self.exact[value] = "$" + name
            self.text_subs.append((re.compile(r"\bfrom " + re.escape(value) + r"\b"), ""))
            self.text_subs.append((re.compile(r"\b" + re.escape(value) + r"\b"), self.words_for(value, words)))
        elif key in ("database_type",):
            base, words, d = NAMES[key]
            name = self.new_var(base, d)
            self.exact[value] = "$" + name
            for w in G.DB_WORDS.get(value.lower(), (value,)):
                self.text_subs.append((re.compile(r"\b" + re.escape(w) + r"\b", re.I), "the"))
        elif key in ("folder", "to_folder") and self.is_mail(action) and not G._is_abs(value):
            toks = self.said_tokens(value)
            base, words = ((f"{toks[-1].lower()}_folder", f"the {toks[-1]} folder") if toks else
                           ("mail_folder", "the mail folder"))
            name = self.new_var(base, "Mail folder" + for_desc)
            self.exact[value] = "$" + name
            self.text_subs.append((value, self.words_for(value, words)))
        elif self.is_path(key, value):
            self.decide_path(step, key, value, producer, for_desc)
        else:
            base, words, d = NAMES.get(key, (key, f"the {key.replace('_', ' ')}", f"{key.replace('_', ' ')}."))
            m = re.search(r"/sites/([\w-]+)", value)
            site_said = bool(m) and G.site_said(m.group(1), self.hay)
            if key in ("site", "drive") and not site_said:
                self.text_subs += self.site_aliases(value)
            if site_said:
                d = f"The {m.group(1)} SharePoint site (host:/sites/{m.group(1)})."
            if key == "to_folder":
                toks = self.said_tokens(value)
                if toks:
                    base, words = f"{toks[-1].lower()}_folder", f"the {toks[-1]} folder"
            if key in ("pattern", "name_pattern") and "*" in value:
                for t in self.said_tokens(re.sub(r"\.[A-Za-z0-9]{2,5}$", "", value.replace("*", " "))):
                    mm = re.search(r"\b(" + re.escape(t) + r"s?\s+(?:archives|files|reports|statements|exports|"
                                   r"invoices|documents|attachments|PDFs|scans|logs))\b", self.request, re.I)
                    if mm:
                        words = "the " + mm.group(1)
                        self.text_subs.append((re.compile(r"(?:\bthe )?" + re.escape(value) +
                                                          r"(?:\s+(?:files?|archives?|attachments?))?"), words))
                        break
            if key == "url":
                mm = re.search(r"\b(?:the |our )?([\w-]+) API\b", self.request, re.I)
                if mm and mm.group(1).lower() not in ("the", "our", "an", "a", "rest", "json"):
                    words = f"the {mm.group(1)} API"
            name = self.new_var(base, d if not desc else d.rstrip(".") + for_desc)
            self.exact[value] = "$" + name
            self.text_subs.append((value, self.words_for(value, words)))
        self.notes.append(f"{key}: {value!r} -> {self.exact.get(value, self.folders.get(value))!r}")

    @staticmethod
    def is_mail(action):
        return action.startswith(("ooa.email/", "ooa.outlook_desktop/", "ooa.outlook/")) or \
            action.startswith("ooa.microsoft365/") and "mail" in action

    @staticmethod
    def is_path(key, value):
        if key in NAMES:
            return False
        return key in PATH_KEYS or bool(re.search(r"[\\/]", G._REF.sub("", value))) and key not in G.DN_KEYS

    def decide_dn(self, key, value):
        parts = G._DN_PART.findall(value)
        hay = G.words_hay(self.hay)
        if key == "filter" or not any(k for k in DN_NAMES if k == key):
            # an LDAP filter: each DN inside it becomes a variable
            for dn in re.findall(r"(?:CN|OU)=[^()]*?DC=[^()]+?(?=\)|$)", value):
                self.decide_dn("group_dn", dn)
            return
        base, head = DN_NAMES[key]
        first = parts[0][1].strip() if parts else ""
        said_first = first and G._word_in(first, hay)
        if said_first:
            slug = re.sub(r"[^a-z0-9]+", "_", first.lower()).strip("_")
            kind = "group" if parts[0][0].upper() == "CN" else "OU"
            base = f"{slug}_{'group_dn' if kind == 'group' else 'ou'}"
            d = f"{head} '{first}' (for example CN={first},OU=...,DC=...)." if kind == "group" else \
                f"{head} '{first}' (for example OU={first},DC=...)."
        else:
            d = head + "."
        name = self.new_var(base, d)
        self.exact[value] = "$" + name

    def decide_path(self, step, key, value, producer, for_desc):
        action = step.get("action") or ""
        folder, last = G.path_parts(value)
        kind = G.judge(value, self.hay, producer=producer)
        is_folder_value = key in FOLDER_KEYS or (not G._EXT.search(last) and key not in ("item", "report_path"))
        lit = folder.rstrip("\\/")
        if key == "report_path":
            new_folder = folder
            if lit and not G._REF.fullmatch(lit) and "${" not in lit and not G._folder_said(lit, self.hay):
                if lit not in self.folders:
                    name = self.new_var("report_owner", "Owner of the custom report (the folder part of its path).")
                    self.folders[lit] = ("${" + name + "}", "the report owner")
                    self.text_subs.append((lit + "/", ""))
                new_folder = self.folders[lit][0] + folder[len(lit):]
            new_last = last
            if not G._word_in(last, G.words_hay(self.hay)):
                name = self.new_var("report_name", "Name of the Workday custom report to run.")
                new_last = "${" + name + "}"
                e = re.escape(last)
                self.text_subs += [(re.compile(r"\b(?:the )?(?:custom )?report " + e + r"\b"), "the custom report"),
                                   (re.compile(r"\b(Run|run) " + e + r"\b"), r"\1 the custom report"),
                                   (re.compile(r"\b" + e + r"\b"), "the report")]
            self.exact[value] = new_folder + new_last
            return
        if is_folder_value and lit and G._REF.fullmatch(last.strip()) and not G._REF.search(lit):
            # 'D:\\Audit\\Changes\\${chg.number}': the made-up folder is a variable, the per-item part stays
            ref, words = self.folder_var(action, key, lit, for_desc)
            self.exact[value] = ref + folder[len(lit):] + last
            return
        if is_folder_value:
            ref, words = self.folder_var(action, key, value.rstrip("\\/"), for_desc)
            self.exact[value] = ref
            return
        if kind == "folder" and lit and not G._REF.fullmatch(lit):
            ref, words = self.folder_var(action, key, lit, for_desc)
            self.exact[value] = ref + folder[len(lit):] + last
            return
        if kind == "folder" and G._REF.fullmatch(lit or "-"):
            raise Unfixable(f"made-up name under a variable folder: {value!r}")
        # a whole made-up file the step reads (its name is not said either)
        if G._REF.search(value):
            raise Unfixable(f"made-up name inside a variable path: {value!r}")
        base, words, head = file_role(action, key, value)
        toks = (self.said_tokens(re.split(r"[\\/]", lit)[-1]) or
                self.said_tokens(re.sub(r"\.[A-Za-z0-9]{2,5}$", "", last)))[:1]
        if toks and words.startswith("the "):
            if words.split()[-1].lower() not in toks:
                words = "the " + " ".join(toks) + " " + words[4:]
            else:
                words = "the " + " ".join(toks)
            base = "_".join(toks).lower() + ("_file" if not base.endswith(("_path", "_file")) else "_" + base.split("_")[-1])
        name = self.new_var(base, f"{head}{for_desc}")
        self.exact[value] = "$" + name
        self.text_subs.append((value, self.words_for(value, words)))
        if len(last) >= 5 and not G.grounded(last, self.hay):
            self.text_subs.append((last, words))
        if lit and not G._folder_said(lit, self.hay) and lit not in self.folders:
            self.text_subs.append((lit, "the folder"))

    def folder_var(self, action, key, lit, for_desc):
        if lit in self.folders:
            return self.folders[lit]
        if G._folder_said(lit, self.hay):
            return lit, lit
        base, words = folder_role(action, key)
        toks = [t for t in self.said_tokens(re.split(r"[\\/]", lit)[-1])
                if re.search(r"(?<![a-z])" + re.escape(t) + r"s? folder", G.words_hay(self.hay))][:1]
        if base == "remote_folder":
            toks = []                      # 'the catalogue folder' of the request is the local one
        if toks:
            base, words = "_".join(toks) + "_folder", "the " + " ".join(toks) + " folder"
        fdesc = {"remote_folder": "Remote folder", "download_folder": "Folder to download into",
                 "extract_folder": "Folder to unzip into", "output_folder": "Folder to save the output in",
                 "attachments_folder": "Folder to save the attachments in",
                 "source_folder": "Folder to read the files from",
                 "input_folder": "Folder of the input file"}.get(base, "Folder")
        if toks:
            fdesc = f"Folder of the {' '.join(toks)}"
        elif base == "remote_folder":
            for w, app in (("onedrive", "OneDrive"), ("sharepoint", "SharePoint"), ("google drive", "Google Drive"),
                           ("drive", "Google Drive"), ("box", "Box")):
                if G._bounded(w, G.words_hay(self.hay)) and (app != "Google Drive" or "google" in action):
                    words, fdesc = f"the {app} folder", f"{app} folder"
                    break
        name = self.new_var(base, fdesc + ".")
        words = self.words_for(lit, words if name == base else words.replace(" folder", f" folder {name[-1]}"))
        if name != base:
            raise Unfixable(f"two made-up folders read the same: {lit!r}")
        self.folders[lit] = ("${" + name + "}", words)
        return self.folders[lit]

    def said_tokens(self, name):
        """The words of a file / folder name the request says ('policy_2027' -> ['policy']), at most two; a
        two-letter one only when the request writes it in capitals ('gl.xlsx' for 'the GL workbook')."""
        hay = G.words_hay(self.hay)
        toks = [t.lower() for t in re.split(r"[_\-\s.]+", name or "") if not t.isdigit() and
                (len(t) >= 3 or len(t) == 2 and t.isalpha() and re.search(r"\b" + t.upper() + r"\b", self.request))]
        said = []
        for t in toks:
            if G._bounded(t, hay):
                said.append(t.upper() if len(t) == 2 else t)
            elif t.endswith("s") and len(t) > 4 and G._bounded(t[:-1], hay):
                said.append(t[:-1])
        return said[:2]

    @staticmethod
    def site_aliases(value):
        m = re.search(r"/sites/([\w-]+)", value)
        if not m:
            return []
        n = re.escape(m.group(1))
        return [(re.compile(rf"\bthe {n} SharePoint site\b"), "the SharePoint site"),
                (re.compile(rf"\b{n} SharePoint site\b"), "the SharePoint site"),
                (re.compile(rf"\bSharePoint site {n}\b"), "the SharePoint site"),
                (re.compile(rf"\bthe {n} site\b"), "the SharePoint site"),
                (re.compile(rf"\bSharePoint \({n}\)"), "SharePoint")]

    # ------------------------------------------------------------------ the flow
    def plan(self):
        """Walk the steps in order and decide every made-up literal (the detector's view of the flow)."""
        hay = self.hay
        written = set()
        formats = {}
        for s, _ in F.walk(self.flow.get("steps")):
            action = s.get("action") or ""
            a = s.get("args") or {}
            pat = a.get("pattern")
            if action in G.DATE_PARSE_ACTIONS and isinstance(pat, str) and pat.strip() and \
                    not pat.strip().startswith("$") and not G.date_pattern_said(pat, hay):
                # the format of the dates in the user's data: only the user knows it
                if pat not in formats:
                    desc = (s.get("description") or "").rstrip(".")
                    formats[pat] = self.new_var("date_format", "Format of the date text, e.g. dd/MM/yyyy" + (" HH:mm" if "H" in pat else "") +
                                                (f" (for: {desc})." if desc else "."))
                a["pattern"] = "$" + formats[pat]
                e = re.escape(pat)
                self.text_subs += [(re.compile(r"\s*\((?:as |format |in )?" + e + r"\)"), ""),
                                   (re.compile(r"\s+(?:as|in|with)\s+(?:the )?(?:format |pattern )?" + e + r"(?![\w/])"), ""),
                                   (re.compile(r"\s*" + e + r"(?![\w/])"), "")]
                self.keep_desc.add(formats[pat])
                self.notes.append(f"date format {pat!r} -> ${formats[pat]}")
            for c in G.custom_fields(s):
                if not G._word_in(re.sub(r"__c$", "", c), G.words_hay(hay)):
                    raise Unfixable(f"made-up Salesforce field {c}")
            if action.startswith(("ooa.json/", "ooa.rest/")):
                for key, val in G.all_values(s):
                    if key == "path" and G._DOTTED.fullmatch(val.strip()):
                        last = [x for x in re.split(r"[.\[\]]", val) if x and not x.isdigit()][-1]
                        if not G._word_in(last, G.words_hay(hay)):
                            raise Unfixable(f"guessed reply field {val}")
            for key, val in G.all_values(s):
                v = val.strip()
                if not v or G._FULL_REF.fullmatch(v):
                    continue
                if key in G.DETAIL_KEYS and not G.exempt(action, key, val):
                    bad = self.literal_bad(action, key, val, written, s)
                    prod = G.is_producer(action, key, s)
                    if bad:
                        self.decide(s, key, val, prod)
                    elif prod:
                        written.add(G.norm(v))
                elif G._DN_PART.search(v) and key not in G.DETAIL_KEYS:
                    if not all(G._word_in(p, G.words_hay(hay)) for _, p in G._DN_PART.findall(v)):
                        self.decide_dn("filter", val)

    def literal_bad(self, action, key, val, written, step=None):
        hay, v = self.hay, val.strip()
        if key in G.NAME_KEYS and "$" not in v:
            known = " ".join(str(x.get("name")) for x in self.rec.get("variables") or [] if isinstance(x, dict))
            if not G.name_said(v, self.request + " " + known):
                return True
        if key == "extension" or key in ("pattern", "name_pattern") and v.startswith("*."):
            return G.type_filter_issue(action, key, val, hay)
        if key == "database_type":
            return not G.db_type_said(v, hay)
        if key in ("from_currency", "to_currency"):
            return not G._bounded(v.lower(), G.words_hay(hay))
        if key == "range":
            return "!" in v and not G._word_in(v.split("!")[0].strip("'"), G.words_hay(hay))
        if key == "location":
            return not re.search(r"\b(?:location|room|venue|online|at)\b", hay) or not G._word_in(v, hay)
        if G.norm(v) in written:
            return False
        return G.judge(val, hay, producer=G.is_producer(action, key, step)) not in ("said", "derived")

    def sub_value(self, key, x):
        """The replacement of one argument string: whole value, folder prefix, or inside free text."""
        if key in ("iterator", "source") and _ACTION_ID.fullmatch(x.strip()):
            return x                           # 'ooa.csv/rows' names a platform iterator, not a detail
        if x in self.exact:
            new = self.exact[x]
            if x.endswith("/") and len(x) > 1 and isinstance(new, str) and not new.endswith("/"):
                new += "/"                     # 'Folder/': the uploaded file keeps its own name
            return new
        for lit, (ref, _) in sorted(self.folders.items(), key=lambda p: -len(p[0])):
            if lit and (x == lit or x.startswith(lit + "\\") or x.startswith(lit + "/")):
                return ref + x[len(lit):]
        if key in G.DETAIL_KEYS:
            return x
        if key in G.CODE_KEYS or key in G.EXPRESSION_KEYS:
            if key == "filter":
                for old, new in sorted(self.exact.items(), key=lambda p: -len(p[0])):
                    if new and G._DN_PART.search(old) and old in x:
                        x = x.replace(old, "${" + new.lstrip("$") + "}" if not new.startswith("${") else new)
            return x
        return self.sub_text_value(x)

    def sub_text_value(self, x):
        """A message / subject / description the flow sends: made-up values inside it."""
        if not isinstance(x, str) or not x:
            return x
        t = x
        for old, new in sorted(self.exact.items(), key=lambda p: -len(p[0])):
            if new is None or len(old) < 4 or old not in t:
                continue
            ref = new if new.startswith("${") or not new.startswith("$") else "${" + new[1:] + "}"
            if re.match(r"^\$\{[^}]+\}", new) or new.startswith("$"):
                t = t.replace(old, ref)
        for lit, (ref, _) in sorted(self.folders.items(), key=lambda p: -len(p[0])):
            if lit and lit in t:
                t = t.replace(lit, ref)
        hay = G.words_hay(self.hay)
        keep = {}                                  # addresses and said links are kept as they are

        def mask(m):
            keep[f"\x01{len(keep)}\x01"] = m.group(0)
            return f"\x01{len(keep) - 1}\x01"
        t = G._EMAIL.sub(mask, t)
        # a link the request gives stays as it is (also when the request ends it with a full stop)
        t = G._URL.sub(lambda m: mask(m) if G.norm(m.group(0).rstrip(".,;:")).rstrip("/") in self.hay
                       else m.group(0), t)
        # company names the request never gives; links and paths it never gives
        for org in G.ORG_WORDS:
            if re.search(r"(?<![\w$])" + re.escape(org) + r"(?![\w-])", t, re.I) and not G._bounded(org, hay):
                t = re.sub(r"\s+(?:with|at|from|of)\s+" + re.escape(org) + r"(?![\w-])", "", t, flags=re.I)
                t = re.sub(r"(?<![\w$])" + re.escape(org) + r"(?![\w-])\s*", "", t, flags=re.I)
        for k, v in keep.items():
            t = t.replace(k, v)
        for m in list(G._URL.finditer(t)):
            u = m.group(0).rstrip(".,;:")
            if G.norm(u).rstrip("/") not in self.hay:
                name = self.new_var("help_link", "Link to give in the reply.")
                t = t.replace(u, "${" + name + "}")
        for m in list(G._WINPATH.finditer(G._REF.sub(lambda r: "\0" * len(r.group(0)), t))):
            p = m.group(0).rstrip(".,;:").replace("\0", "")
            if p and p in t and not G.grounded(p, self.hay) and "${" not in p:
                noun = NOUNS.get(_ext(p), "file") if _ext(p) else "folder"
                t = t.replace(p, f"the {noun}")
                t = re.sub(r"(^|[.!?]\s+)the ", lambda mm: mm.group(1) + "The ", t)
        for m in list(G._GLOB.finditer(t)):
            if not G.ext_said(m.group(1), self.hay):
                t = re.sub(r"\*\." + re.escape(m.group(1)) + r"\s+(?=files?\b)", "", t)
                t = t.replace(m.group(0), "files")
        made = self.made_names()
        for m in list(G._FILE.finditer(G._REF.sub(lambda r: "\0" * len(r.group(0)), t))):
            name = m.group(0)
            if name in t and not G.grounded(name, self.hay) and G.norm(name) not in made:
                t = re.sub(r"(?<![\w\\/.-])" + re.escape(name), f"the {NOUNS.get(_ext(name), 'file')}", t)
                t = re.sub(r"(^|[.!?]\s+)the ", lambda mm: mm.group(1) + "The ", t)
        if plural_text(t) == x:
            return x                              # unchanged: a separator ', ' or a delimiter '\n' keeps its spaces
        return plural_text(re.sub(r"\s{2,}", " ", t).strip())

    def made_names(self):
        """File names the flow writes (or the request gives): a text may name them."""
        out = set()
        for _, k, v in G.flow_constants(self.flow):
            out.add(G.norm(G.path_parts(v)[1]))
        for s, _ in F.walk(self.flow.get("steps")):
            for k, v in G.all_values(s):
                if k in PATH_KEYS:
                    out.add(G.norm(G.path_parts(v)[1]))
        return out

    def apply(self):
        def walk_args(x, key):
            if isinstance(x, dict):
                if set(x) <= {"op", "left", "right"} or "expr" in x or "literal" in x:
                    return x
                out = {}
                for k, v in x.items():
                    kk = k if not isinstance(v, dict) or k not in ("args", "fields", "source_inputs",
                                                                    "iterator_args", "value") else key
                    nv = walk_args(v, kk)
                    if nv is None and isinstance(v, str):
                        continue                      # a made-up filter / location: dropped
                    out[k] = nv
                return out
            if isinstance(x, list):
                return [y for y in (walk_args(v, key) for v in x) if y is not None]
            if not isinstance(x, str):
                return x
            if key not in G.EXPRESSION_KEYS:
                y = braced_refs(x)
                if y != x:
                    self.notes.append(f"{key}: {x!r} -> {y!r}")
                    x = y
            if G._FULL_REF.fullmatch(x.strip()):
                return x
            return self.sub_value(key, x)
        for s, _ in F.walk(self.flow.get("steps")):
            if isinstance(s.get("args"), dict):
                new = {}
                for k, v in s["args"].items():
                    nv = walk_args(v, k)
                    if nv is None and isinstance(v, str):
                        continue
                    new[k] = nv
                if new != s["args"]:
                    s["args"] = new

    # ------------------------------------------------------------------ texts
    def fix_text(self, text, keep_said=True):
        if not isinstance(text, str) or not text:
            return text
        t = text
        req = self.request
        subs = []
        for old, words in self.text_subs:
            subs.append((old, words))
        for lit, (ref, words) in self.folders.items():
            subs.append((("FOLDER", lit), words))
        def key_len(p):
            o = p[0]
            return -len(o[1]) if isinstance(o, tuple) else (-len(o) if isinstance(o, str) else 0)
        for old, words in sorted(subs, key=key_len):
            if isinstance(old, re.Pattern):
                t = old.sub(lambda m: m.expand(words) if m.group(0) not in req else m.group(0), t)
                continue
            if isinstance(old, tuple):
                lit = old[1]
                if lit in req:
                    continue
                e = re.escape(lit)
                # 'to D:\\Temp\\fx.zip' -> 'to fx.zip in the download folder'
                t = re.sub(e + r"[\\/]+([^\s,;:)]+?)(?=[\s,;:)]|\.(?:\s|$)|$)", r"\1 in " + words, t)
                t = re.sub(r"(?:\bthe )?" + e + r"(?![\w\\/])(?:\s+folder\b)?", words, t)
                continue
            if words.startswith("the saved "):
                t = re.sub(r"\s*\((?:with )?(?:the )?saved connection " + re.escape(old) + r"\)", "", t)
                t = re.sub(r"(?:the )?saved connection " + re.escape(old), words, t)
                t = re.sub(r"(?:the )?" + re.escape(old) + r" connection", words, t)
            if old in req and len(old) >= 3:
                continue
            noun = words.split()[-1] if words else ""
            for v in sorted({old, old.replace("/", " / "), old.replace("/", " > ")}, key=len, reverse=True):
                if not v or v not in t:
                    continue
                e = (r"(?<![\w\\/.-])" if re.match(r"\w", v) else "") + re.escape(v) + r"(?![\w@-])"
                if words == "":
                    t = re.sub(e, "", t)
                    continue
                if words in ("the repository owner", "the report owner"):
                    t = re.sub(e + r"[\\/]", "", t)
                    continue
                if noun == "sheet":                      # 'open X on Raw' -> 'open X'; 'the Raw sheet' -> 'the sheet'
                    t = re.sub(r"\s+on (?:the )?(?:sheet )?" + e + r"(?:\s+sheet)?", "", t)
                    t = re.sub(r"\b(?:the )?(?:sheet )?" + e + r"\s+sheet\b", "the sheet", t)
                    t = re.sub(r"\bsheet " + e, "the sheet", t)
                # 'the policy index D:\\KB\\x.idx' -> 'the policy index'
                t = re.sub(r"\b(" + "|".join(TEXT_NOUNS) + r") " + e, r"\1", t)
                t = re.sub(r"(?:\bthe )?" + e + (r"(?:\s+" + re.escape(noun) + r"\b)?" if noun else ""), words, t)
                if noun:
                    t = re.sub(r"\b" + re.escape(noun) + r"\s+" + re.escape(words) + r"\b", words, t)
        t = plural_text(t)
        t = re.sub(r"\b(archives|reports|statements|exports|invoices|documents|attachments|PDFs|scans|logs) files\b",
                   r"\1", t)                                  # 'the payslip archives files'
        t = re.sub(r"\b(?:to|on|in) (SharePoint|OneDrive) (?:under|in|at) the \1 folder\b", r"to the \1 folder", t)
        t = re.sub(r"\bthe the\b", "the", t)
        t = re.sub(r"\b(a|an|the) (the|a|an)\b", r"\2", t)
        t = re.sub(r"\(\s*\)", "", t)
        t = re.sub(r" +([,;:])(?=\s|$)", r"\1", t)
        t = re.sub(r" +\.(?=\s|$)", ".", t)
        t = re.sub(r" {2,}", " ", t).strip()
        t = re.sub(r"(^|[.!?]\s+)the ", lambda m: m.group(1) + "The ", t)
        return t

    _NOUN_BEFORE = (r"(?:\b(?:a|an|the)\s+)?(?:new\s+)?(?:(?:Excel|CSV|zip|text|log|PDF|SHA-256|checksum)\s+)?"
                    r"(?:(?:workbook|file|archive|spreadsheet|PDF|CSV|zip|document)\s+)?(?:(?:named|called)\s+)?")

    def unsaid_outputs(self, text):
        """The rewrite of the request (clear, understand, the flow's description) does not name a file only the
        flow makes up ('save it as D:\\CRM\\leads_unique.csv' for 'dedupe leads_import.csv'): it says 'a new CSV
        file in D:\\CRM'; the steps name the file the flow writes."""
        if not isinstance(text, str) or not text or not isinstance(self.flow, dict):
            return text
        _, _, made = G.flow_issues(self.flow, self.hay)
        toks = [t for t in G.text_details(text)
                if not G.detail_said(t, self.hay) and G.detail_said(t, self.hay, made) and
                (G._WINPATH.fullmatch(t) or G._FILE.fullmatch(t))]
        for tok in sorted(set(toks), key=len, reverse=True):
            folder, last = G.path_parts(tok)
            noun = NOUNS.get(_ext(last), "file")
            where = folder.rstrip("\\/")
            first = f"a new {noun}" + (f" in {where}" if where and G._folder_said(where, self.hay) else "")
            rx = re.compile(self._NOUN_BEFORE + re.escape(tok) + r"(?![\w\\/])", re.I)
            seen = []

            def sub(m):
                seen.append(1)
                return first if len(seen) == 1 else f"the new {noun}"
            text = rx.sub(sub, text)
        text = re.sub(r"\bas (PDF|CSV|Excel) (to|into) a new (?:\1|workbook)\b", lambda m: f"{m.group(2)} a new "
                      f"{'workbook' if m.group(1) == 'Excel' else m.group(1)}", text)
        text = re.sub(r"(^|[.!?]\s+)a new ", lambda m: m.group(1) + "A new ", text)
        return text

    def fix_texts(self):
        r = self.rec
        for k in ("clear", "understand"):
            if isinstance(r.get(k), str):
                if k == "understand" and r.get("variables") is not None:
                    continue                                   # a step-builder part: its understand is its request
                r[k] = self.unsaid_outputs(self.fix_text(r[k]))
        if isinstance(r.get("steps"), list):
            out = []
            for line in r["steps"]:
                head, sep, tail = str(line).partition(" -> ")
                m = re.match(r"^(\s*\d+\.\s*)(.*)$", head)
                if m:
                    body = self.fix_text(m.group(2))
                    head = m.group(1) + (body[:1].upper() + body[1:] if body else body)
                else:
                    head = self.fix_text(head)
                out.append(head + sep + tail)
            r["steps"] = out
        if isinstance(self.flow, dict):
            self.flow["description"] = self.unsaid_outputs(self.fix_text(self.flow.get("description")))
            for s, _ in F.walk(self.flow.get("steps")):
                if isinstance(s.get("description"), str):
                    d = self.fix_text(s["description"])
                    s["description"] = d[:1].upper() + d[1:] if d else d
        if isinstance(r.get("facts"), list):
            keep = []
            for p in r["facts"]:
                if isinstance(p, (list, tuple)) and len(p) == 2 and p[0] not in ("schedule", "filter") and \
                        not G.grounded(str(p[1]), self.hay):
                    continue
                keep.append(p)
            if keep != r["facts"]:
                self.notes.append(f"facts dropped: {[p for p in r['facts'] if p not in keep]}")
                r["facts"] = keep

    def run(self):
        before = set(self.vars)
        r = self.rec
        req = plural_text(r.get("request"))                # '1 hour(s)' in a generated request
        if isinstance(req, str) and req != r.get("request"):
            if r.get("understand") == r.get("request"):
                r["understand"] = req
            r["request"] = self.request = req
            self.hay = G.haystack(r)
            self.notes.append("request template text")
        if isinstance(self.flow, dict):
            self.plan()
            self.apply()
        self.fix_texts()
        canon = {d for _, _, d in NAMES.values()}
        for name in set(self.vars) - before:         # descriptions of the new variables: no made-up values either
            if self.vars[name]["description"] not in canon and name not in self.keep_desc:   # 'for example sqlserver or postgresql' stays
                self.vars[name]["description"] = self.fix_text(self.vars[name]["description"])
        if r.get("kind") == "clarify" and not r.get("missing"):
            m = MISSING_BY_REQUEST.get(" ".join(str(r.get("request")).lower().split()))
            if m:
                r["missing"] = m
                self.notes.append(f"missing = {m}")
        return self.notes


# ---------------------------------------------------------------- before the detail fix: names, links, numbers
_UPLOAD = re.compile(r"/(?:upload|upload_file|upload_files)$")


def _args_strings(flow):
    """(step, args dict, key, value) of every string argument at the top level of a step's args."""
    for s, _ in F.walk(flow.get("steps")):
        a = s.get("args")
        if isinstance(a, dict):
            for k, v in list(a.items()):
                yield s, a, k, v


def _replace_everywhere(flow, old, new):
    """Every argument string equal to old (also inside lists / dicts) becomes new; texts get ${...} copies."""
    n = 0

    def walk(x):
        nonlocal n
        if isinstance(x, dict):
            for k, v in list(x.items()):
                if v == old:
                    x[k] = new
                    n += 1
                else:
                    walk(v)
        elif isinstance(x, list):
            for i, v in enumerate(x):
                if v == old:
                    x[i] = new
                    n += 1
                else:
                    walk(v)
    for s, _ in F.walk(flow.get("steps")):
        walk(s.get("args"))
    return n


def _var_used(flow, name):
    text = json.dumps([s.get("args") for s, _ in F.walk(flow.get("steps"))] +
                      [s.get("condition") for s, _ in F.walk(flow.get("steps"))], ensure_ascii=False)
    return re.search(r"\$\{?" + re.escape(name) + r"(?![\w])", text) is not None


def _drop_unused_input(flow, name):
    if not _var_used(flow, name):
        flow["variables"] = [v for v in flow.get("variables") or [] if v.get("name") != name]
        return True
    return False


def _add_input(flow, name, description, vtype="String"):
    names = {v.get("name") for v in flow.get("variables") or []}
    base, k = name, 2
    while name in names:
        name, k = f"{base}_{k}", k + 1
    v = {"name": name, "type": vtype, "direction": "input", "required": True, "description": description}
    flow.setdefault("variables", [])
    ins = [i for i, x in enumerate(flow["variables"]) if x.get("direction") == "input"]
    flow["variables"].insert(ins[-1] + 1 if ins else 0, v)
    return name


def _said_tokens(name, hay):
    toks = [t.lower() for t in re.split(r"[_\-\s.]+", name or "") if len(t) >= 3 and not t.isdigit()]
    out = []
    for t in toks:
        if G._bounded(t, hay):
            out.append(t)
        elif t.endswith("s") and len(t) > 4 and G._bounded(t[:-1], hay):
            out.append(t[:-1])
    return out[:2]


class PreFix:
    """Repairs the detail fix cannot express as 'this literal -> that variable': a remote name an upload makes up
    (the file keeps its own name), a made-up file name under a folder variable (the whole path is the user's), a
    link the request gives that an earlier fix turned into a variable, a number / level / range / name / project
    only the user can give (dropped when the action has a default, else a variable)."""

    def __init__(self, rec, notes):
        self.rec, self.flow, self.notes = rec, rec.get("flow"), notes
        self.req = str(rec.get("request") or "")
        self.known = " ".join(str(v.get("name")) for v in rec.get("variables") or [] if isinstance(v, dict))
        self.hay = G.haystack(rec)
        self.whay = G.words_hay(self.hay)
        self.nums = G.request_numbers(self.req + " " + self.known) | G.ALWAYS_NUMBERS
        self.text_subs = []                  # (pattern, replacement) for the record's texts

    def run(self):
        r = self.rec
        req = r.get("request")
        if isinstance(req, str) and G._REQUEST_TEMPLATE.search(req):
            new = re.sub(r"\b1 (printout|cop|print|file|row|email|ticket|time)(?:s|ies)\b",
                         lambda m: "1 " + ("copy" if m.group(1) == "cop" else m.group(1)), req, flags=re.I)
            if r.get("understand") == req:
                r["understand"] = new
            r["request"] = self.req = new
            self.hay = G.haystack(r)
            self.notes.append("request template text")
        if not isinstance(self.flow, dict):
            return self.text_subs
        self.restore_links()
        self.unused_mail_session()
        self.selectors()
        self.ad_container()
        self.uploads()
        self.files_under_folder_vars()
        self.sql_queries()
        self.round6()
        self.numbers_and_levels()
        self.new_workbook_sheets()
        self.jql()
        self.unfixable()
        self.print_facts()
        self.unsaid_item_fields()
        self.made_up_texts()
        self.slack_tables()
        return self.text_subs

    def slack_tables(self):
        """An HTML table only a Slack message sends (Slack shows the tags as text): the table goes as CSV text
        (ooa.datatable/to_csv_text), and the texts say so."""
        found = G.slack_html(self.flow, self.req)
        names = {v.get("name") for v in self.flow.get("variables") or []}
        for sid, h in found:
            new = "table_text" if "table_text" not in names else h
            for s, _ in F.walk(self.flow.get("steps")):
                if s.get("id") == sid:
                    s["action"] = "ooa.datatable/to_csv_text"
                    s["out"] = {"text": new}
                    (s.get("args") or {}).pop("borders", None)
                elif new != h and isinstance(s.get("args"), dict):
                    s["args"] = json.loads(re.sub(r"\$(\{?)" + re.escape(h) + r"\b", lambda m: "$" + m.group(1) + new,
                                                  json.dumps(s["args"], ensure_ascii=False)))
            for v in self.flow.get("variables") or []:
                if v.get("name") == h:
                    v["name"], v["type"] = new, "String"
            names.add(new)
            self.notes.append(f"HTML table for Slack -> CSV text (${new})")
        if found:
            lines = self.rec.get("steps")
            if isinstance(lines, list):
                self.rec["steps"] = [str(l).replace("-> ooa.datatable/to_html", "-> ooa.datatable/to_csv_text")
                                     for l in lines]
            self.text_subs += [(re.compile(r"\b(?:an |the )?HTML table\b"), "CSV text"),
                               (re.compile(r"\bHTML\b"), "CSV")]

    _TEXT_NOUN = (("ooa.email/", "email"), ("ooa.microsoft365/send", "email"), ("ooa.gmail", "email"),
                  ("ooa.slack/", "message"), ("ooa.microsoft365/teams", "message"), ("core/log", "log"),
                  ("ooa.asana/", "task"), ("ooa.trello/", "card"))

    def made_up_texts(self):
        """Facts a text states that the request never gives. In a step-builder part (its request is all it knows):
        a sentence with no value of the flow that names something the request does not ('Backup missing', 'The
        pack is out.') goes, and a text left empty is an input; a file the part attaches though its request asks
        for none goes. In every record: the customer mail says the status the carrier gave (not 'delayed' for an
        exception), the owner mail says what was created (a Jira Bug is not 'a task')."""
        r = self.rec
        req_known = self.req + " " + self.known
        for s, _ in F.walk(self.flow.get("steps")):
            a, action = s.get("args"), s.get("action") or ""
            if not isinstance(a, dict):
                continue
            for k, v in list(a.items()):
                if not isinstance(v, str) or k not in G.SENT_KEYS:
                    continue
                if re.search(r"\bYour shipment is delayed\.", v) and re.search(r"exception", self.req, re.I):
                    st = "${status}" if any(x.get("name") == "status" for x in self.flow.get("variables") or []) else ""
                    a[k] = v = re.sub(r"\bYour shipment is delayed\.", f"Your shipment status is now {st}." if st
                                      else "There is an update on your shipment.", v)
                    self.notes.append("customer mail says the status, not 'delayed'")
                if re.search(r"\ba task was created\b", v) and not re.search(r"\btasks?\b", req_known, re.I):
                    made = [x for x, _ in F.walk(self.flow.get("steps")) if re.match(
                        r"^(?:Create|Open|Raise|Log) an? ", str(x.get("description") or ""))]
                    what = re.sub(r"^(?:Create|Open|Raise|Log) ", "", str(made[0]["description"])) if made else \
                        "a ticket"
                    a[k] = v = re.sub(r"\ba task was created\b", what + " was created", v)
                    self.notes.append(f"'a task was created' -> '{what} was created'")

    def part_texts(self, sentences=True):
        """See made_up_texts: the attachments of a step-builder part (after the detail fix, which names the files)
        and its sentences (after the wording fix)."""
        r = self.rec
        if r.get("variables") is None or not isinstance(self.flow, dict):
            return
        hay = G.norm(self.req + " " + re.sub(r"(?<=[a-z])(?=[A-Z])", " ", self.known))
        hay = hay.replace("_", " ").replace("-", " ")
        for s, _ in F.walk(self.flow.get("steps")) if sentences else []:
            action = s.get("action") or ""
            for a, k, v in G.sent_texts(s):
                if v.strip().startswith("$"):
                    continue
                bad = G.unsaid_sentences(v, hay)
                if not bad:
                    continue
                parts = G._SENTENCE_SPLIT.split(v)
                kept = [(parts[i - 1] if i else "", parts[i]) for i in range(0, len(parts), 2)
                        if parts[i].strip() and parts[i] not in bad]
                new = (kept[0][1] + "".join(sep + sen for sep, sen in kept[1:])).strip(" ;:,") if kept else ""
                desc = str(s.get("description") or "")
                ask = re.match(r"^Ask (?:the \w+|them|him|her) for (the [\w ]+?)\.?$", desc)
                if ask and any(b.rstrip().endswith("?") for b in bad):      # the question goes, the ask stays
                    new = (new.rstrip(" .") + ". " if new else "") + f"Please send {ask.group(1)}."
                if G._REF.search(new) or any(w not in G.GENERIC_WORDS for w in re.findall(r"[a-z]{4,}", new.lower())):
                    # what is left still says something ('Please add them.' alone does not)
                    a[k] = new[:1].upper() + new[1:] if not new.startswith("$") else new
                    self.notes.append(f"made-up text dropped from {k}: {bad}")
                    continue
                said = re.match(r"^Log that (.+?)\.?$", desc)
                if action == "core/log" and said and not G.unsaid_sentences(said.group(1), hay):
                    a[k] = said.group(1)[:1].upper() + said.group(1)[1:] + "."          # the request's own words
                    self.notes.append(f"made-up log text {v!r} -> {a[k]!r}")
                    continue
                noun = next((n for p, n in self._TEXT_NOUN if action.startswith(p)), "ticket")
                key = {"short_description": "summary", "text": "text", "notes": "notes"}.get(k, k)
                what = {"short_description": "short description", "close_notes": "close notes",
                        "work_notes": "work notes"}.get(k, k)
                a[k] = "$" + _add_input(self.flow, f"{noun}_{key}", f"{what[:1].upper() + what[1:]} of the {noun}.")
                self.notes.append(f"made-up text {v!r} -> {a[k]}")
        for sid, val in G.part_attachments(r):
            for s, _ in F.walk(self.flow.get("steps")):
                att = (s.get("args") or {}).get("attachments")
                if s.get("id") == sid and att is not None:
                    left = [x for x in (att if isinstance(att, list) else [att]) if x != val]
                    if left:
                        s["args"]["attachments"] = left
                    else:
                        del s["args"]["attachments"]
                    m = re.match(r"\$\{?(\w+)", str(val))
                    if m:
                        _drop_unused_input(self.flow, m.group(1))
                    self.notes.append(f"unasked attachment {val} dropped")

    _OPTIONAL_FIELDS = {"cmdb_ci", "asset_tag", "configuration_item"}

    def unused_mail_session(self):
        """'Sign in to the mailbox once' (IMAP) in a flow that only sends, each send with its own SMTP server: the
        connect / disconnect pair goes, with the inputs only it used; the steps lines are numbered again."""
        if not G.unused_mail_session(self.flow):
            return
        gone = ("ooa.email/connect", "ooa.email/disconnect")
        ids = [s.get("id") for s, _ in F.walk(self.flow.get("steps"))]
        refs = set()
        for s, _ in F.walk(self.flow.get("steps")):
            if s.get("action") in gone:
                refs |= set(re.findall(r"\$\{?(\w+)", json.dumps(s.get("args"))))

        def prune(steps):
            out = []
            for st in steps:
                if isinstance(st, dict) and st.get("action") in gone:
                    continue
                if isinstance(st, dict):
                    for k in ("children", "else", "finally", "default"):
                        if isinstance(st.get(k), list):
                            st[k] = prune(st[k])
                    for k in ("elseIf", "catch", "cases"):
                        for b in st.get(k) if isinstance(st.get(k), list) else []:
                            if isinstance(b, dict) and isinstance(b.get("children"), list):
                                b["children"] = prune(b["children"])
                out.append(st)
            return out
        self.flow["steps"] = prune(self.flow["steps"])
        if ids == [f"s{i}" for i in range(1, len(ids) + 1)]:
            for i, (s, _) in enumerate(F.walk(self.flow.get("steps")), 1):
                s["id"] = f"s{i}"
        for n in sorted(refs):
            _drop_unused_input(self.flow, n)
        lines = self.rec.get("steps")
        if isinstance(lines, list):
            kept = [l for l in lines if str(l).partition(" -> ")[2].strip() not in gone]
            out, k = [], 0
            for l in kept:
                m = re.match(r"^(\s*)\d+\.", str(l))
                if m:
                    k += 1
                    l = m.group(1) + f"{k}." + str(l)[m.end():]
                out.append(l)
            self.rec["steps"] = out
        self.text_subs += [(re.compile(r"(?:,? (?:then |and )?|^)(?:sign|log) (?:in|on)(?:to)? (?:to )?the (?:[\w-]+ )?"
                                       r"mailbox(?: for sending)?(?: once)?(?:,|;| and| then)?\s*", re.I), " "),
                           (re.compile(r",? (?:and )?(?:sign|log) out of the mailbox\b", re.I), "")]
        self.notes.append("unused mailbox sign-in removed (the flow only sends)")

    _SEL_NAMES = {"ooa.browser/extract_table": ("table_selector", "Selector of the table on the page."),
                  "ooa.browser/extract_list": ("item_selector", "Selector of each repeated item on the page.")}

    def selectors(self):
        """A CSS selector the request does not give ('table#prices', '.product'): only the user (or a capture of
        the page) knows it, so it is an input."""
        for s, _ in F.walk(self.flow.get("steps")):
            action, a = s.get("action") or "", s.get("args")
            if action not in G.BROWSER_EXTRACT or not isinstance(a, dict):
                continue
            v = a.get("selector")
            if isinstance(v, str) and v.strip() and not v.startswith("$") and G.norm(v) not in self.hay:
                name, desc = self._SEL_NAMES[action]
                a["selector"] = "$" + _add_input(self.flow, name, desc)
                self.notes.append(f"guessed selector {v!r} -> {a['selector']}")
            f = a.get("fields")
            if isinstance(f, dict):
                for col, sel in list(f.items()):
                    if isinstance(sel, str) and sel.strip() and not sel.startswith("$") and \
                            G.norm(sel) not in self.hay:
                        slug = re.sub(r"[^a-z0-9]+", "_", str(col).lower()).strip("_") or "field"
                        f[col] = "$" + _add_input(self.flow, slug + "_selector",
                                                  f"Selector of the {col} inside each item.")
                        self.notes.append(f"guessed selector {sel!r} -> {f[col]}")

    def ad_container(self):
        """'create the AD user in Employees': the OU is where the user is made (create_user container_dn), not
        where the connection's searches start."""
        steps = [s for s, _ in F.walk(self.flow.get("steps"))]
        conn = [s for s in steps if s.get("action") == "ooa.active_directory/connect"]
        made = [s for s in steps if s.get("action") == "ooa.active_directory/create_user"]
        m = re.search(r"\bcreate (?:the|an|their) AD (?:user|account)s? in ([\w -]+?)\b(?: OU)?\s*(?:\(|,|;|\.|$)",
                      self.req, re.I)
        if not (conn and made and m) or len(conn) != 1:
            return
        bd = (conn[0].get("args") or {}).get("base_dn")
        if not isinstance(bd, str) or not re.match(r"\s*OU=" + re.escape(m.group(1).strip()) + r"\b", bd, re.I):
            return
        if any("container_dn" in (s.get("args") or {}) for s in made):
            return
        del conn[0]["args"]["base_dn"]
        for s in made:
            s["args"]["container_dn"] = bd
        self.notes.append("AD OU moved from the connection to create_user (container_dn)")

    def unsaid_item_fields(self):
        """'cmdb_ci': '$row.AssetTag' when the request never mentions an asset tag or configuration item: an
        optional record field filled from a made-up column is left out."""
        for s, _ in F.walk(self.flow.get("steps")):
            f = (s.get("args") or {}).get("fields")
            if not isinstance(f, dict):
                continue
            for k in list(f):
                v = f[k]
                m = re.fullmatch(r"\$\{?\w+\.(\w+)\}?", v.strip()) if isinstance(v, str) else None
                if k in self._OPTIONAL_FIELDS and m:
                    words = re.sub(r"(?<=[a-z])(?=[A-Z])|_", " ", m.group(1)).lower()
                    if not G._bounded(words, G.norm(self.req)) and not G._bounded(m.group(1).lower(), G.norm(self.req)):
                        del f[k]
                        self.notes.append(f"made-up column {m.group(1)} for {k} dropped")

    def after_fix(self):
        """Repairs that need the variables the detail fix made (run after Fixer)."""
        self.text_subs = []
        if isinstance(self.flow, dict):
            self.shared_item_name()
            self.part_texts(sentences=False)
        return self.text_subs

    _SQL_STOP = {"the", "a", "an", "of", "for", "its", "it", "their", "them", "into", "to", "and", "from", "with",
                 "our", "this", "that", "each", "every", "all", "in", "on", "by", "as"}

    def _flow_uses(self, col, skip):
        """Does any step other than the query read the column ('$row.name', "name" as a key / column)?"""
        body = json.dumps(self.flow.get("steps"), ensure_ascii=False).replace(json.dumps(skip)[1:-1], " ")
        return re.search(r"(?<![\w-])" + re.escape(col) + r"(?![\w-])", body) is not None

    def _prune_select(self, v):
        """'SELECT sku, name, qty FROM stock ...' where the request never says 'name' and no step reads it: the
        made-up column goes and the query keeps what the request gives."""
        m = re.match(r"(\s*SELECT\s+)(.+?)(\s+FROM\b.*)$", v, re.I | re.S)
        if not m or m.group(2).strip() == "*":
            return v
        cols = [c.strip() for c in re.split(r",(?![^()]*\))", m.group(2))]
        bad = {b.lower() for kind, b in G.sql_unsaid(v, self.req) if kind == "column"}
        keep = [c for c in cols if not (re.fullmatch(r"[\w.]+", c) and c.split(".")[-1].lower() in bad and
                                        not self._flow_uses(c.split(".")[-1], v))]
        return m.group(1) + ", ".join(keep) + m.group(3) if keep and keep != cols else v

    def sql_queries(self):
        """SQL against a database the request does not describe (its tables, columns or values are unknown, or it is
        written for one kind of database while the kind is an input): the query is the user's, an input named after
        what the step does; its parameters stay. A made-up column no step reads is dropped first."""
        made = {}
        dialect = {v for _, v in G.dialect_sql(self.flow, self.hay)}     # SQL of one kind of database
        for s, _ in F.walk(self.flow.get("steps")):
            action, a = s.get("action") or "", s.get("args")
            if not action.startswith(G.SQL_TOOLKITS) or not isinstance(a, dict):
                continue
            for k in G.SQL_ARGS & set(a):
                v = a[k]
                if not isinstance(v, str) or v.strip().startswith("$"):
                    continue
                pv = self._prune_select(v)
                if pv != v and G.sql_said(pv, self.req) and v not in dialect:
                    a[k] = pv
                    self.notes.append(f"made-up SQL column dropped: {pv!r}")
                    continue
                if G.sql_said(v, self.req) and v not in dialect:
                    continue
                if v not in made:
                    desc = str(s.get("description") or "run the query").strip().rstrip(".")
                    words = [w for w in re.findall(r"[a-z]+", re.sub(r"\w+'s\b", "", desc.lower()))
                             if w not in self._SQL_STOP and len(w) > 2][:3]
                    params = sorted((a.get("parameters") or {}).keys()) if isinstance(a.get("parameters"), dict) else []
                    text = "SQL to " + desc[:1].lower() + desc[1:]
                    cols = re.match(r"\s*SELECT\s+(?:TOP\s+\d+\s+)?(.+?)\s+FROM\b", v, re.I | re.S)
                    cols = [re.split(r"\s+AS\s+", c.strip(), flags=re.I)[-1].split(".")[-1]
                            for c in re.split(r",(?![^()]*\))", cols.group(1))] if cols else []
                    cols = [c for c in cols if c == "*" or self._flow_uses(c, v)]   # what the next steps read
                    extra = []
                    if cols and cols != ["*"]:
                        extra.append("it returns " + ", ".join(cols))
                    if params:
                        extra.append("parameters " + ", ".join("@" + x for x in params))
                    if extra:
                        text += " (" + "; ".join(extra) + ")"
                    made[v] = _add_input(self.flow, "_".join(["sql"] + words) if words else "sql_query", text + ".")
                a[k] = "$" + made[v]
                self.notes.append(f"made-up SQL -> ${made[v]}")

    def round6(self):
        """A step, an app or a value the request does not give, and an ask the flow drops:
        - dropped (no faithful flow without guessing): a Teams post when the request names no app ('post it in
          Pipeline'), "every time new files come in" done as one upload of every file, "all the X who still have Y"
          with no filter, an 'add them to their own group' step the request never asks for;
        - 'their own group' / 'their dept group' is a column of each row ($row.Group / $row.Department), not one
          fixed group for every user;
        - a close code, a template placeholder ('{{Customer}}') only the user knows is an input; a mail folder that
          is the action's default ('Inbox') is dropped;
        - a column of a table the flow builds that only copies a row field nobody named ('Payer': '$r.Payer') goes;
        - a merged PDF is not written inside the folder it merges (a re-run would include it): it goes to a folder
          input;
        - the SQL input's description lists the columns later steps read from its result ('TOTAL')."""
        fl, req = self.flow, self.req
        hay_full = G.norm(req + " " + self.known).replace(".", " ").replace("_", " ").replace("@", " ").replace("-", " ")
        for kind, where, key, val in G.round6_issues(self.rec, req, self.known, hay_full, fl):
            if kind == "made_up_app" or kind == "dropped_ask" and where in ("flow", "clear") or \
                    kind == "made_up_step" and not re.search(r"\bown group|\bdept\b|department|team group", req, re.I):
                raise Unfixable(f"{kind} {val}")
        for s, _ in F.walk(fl.get("steps")):
            if re.search(r"\btheir own group\b", str(s.get("description") or "")) and \
                    not re.search(r"\bown group|\bdept\b|department|team group|their (?:own )?groups?\b", req, re.I):
                raise Unfixable("made_up_step their own group")
        loops = {}
        for s, _ in F.walk(fl.get("steps")):
            for c, _ in F.walk(s.get("children")):
                if s.get("action") == "core/loop":
                    loops.setdefault(c.get("id"), (s.get("args") or {}).get("as"))
        placeholders = {}
        for s, _ in F.walk(fl.get("steps")):
            action, a = s.get("action") or "", s.get("args")
            if not isinstance(a, dict):
                continue
            g = a.get("group")
            lv = loops.get(s.get("id"))
            if re.search(r"\btheir own group\b", str(s.get("description") or "")) and isinstance(g, str) and \
                    lv and not g.startswith(f"${lv}.") and not G.name_said(g, req):
                col = "Department" if re.search(r"\bdept\b|department", req, re.I) else "Group"
                a["group"] = f"${loops[s.get('id')]}.{col}"
                if g.startswith("$"):
                    _drop_unused_input(fl, g[1:])
                self.notes.append(f"'their own group' -> ${loops[s.get('id')]}.{col}")
            if action == "ooa.outlook_desktop/move_all" and a.get("folder") == "Inbox" and \
                    not re.search(r"inbox", req.replace(str(a.get("to_folder") or "\0"), " "), re.I):
                del a["folder"]
                self.text_subs.append((re.compile(r"\s+(?:of|in|from) (?:the )?Inbox\b(?!/)"), ""))
                self.notes.append("default folder Inbox dropped")
            if action == "ooa.datatable/filter" and isinstance(a.get("column"), str) and \
                    isinstance(a.get("value"), str) and not G._said_col(a["column"], hay_full) and \
                    re.search(r"\b" + re.escape(a["value"]) + r"\s+parts\b", req, re.I):
                raise Unfixable(f"made_up_value filter {a['column']} = {a['value']}")   # 'the spare parts'
            sc = a.get("subject_contains")
            if action == "ooa.outlook_desktop/move_all" and isinstance(sc, str) and not sc.startswith("$") and \
                    G.norm(sc).replace("-", " ") not in G.norm(req).replace("-", " "):
                what = re.sub(r"^Move (?:all |every )?(?:the )?|\s+to\s+.*$", "", str(s.get("description") or "")).strip()
                a["subject_contains"] = "$" + _add_input(fl, "subject_text", "Text the subject of " +
                                                         (what if what.startswith("the ") else "the " + (what or "mails")) +
                                                         " contains.")
                what = what if what.startswith("the ") else "the " + (what or "mails")
                self.text_subs.insert(0, (re.compile(r"\bevery (?:email|mail|message)(?: (?:of|in|from) Inbox)? with '" +
                                                     re.escape(sc) + r"' in the subject\b"), what))
                self.text_subs.append((re.compile(r"\s+with '" + re.escape(sc) + r"' in the subject\b"), ""))
                self.notes.append(f"made-up subject text {sc!r} -> input")
            f = a.get("fields") if isinstance(a.get("fields"), dict) else {}
            cc = f.get("close_code")
            if isinstance(cc, str) and not cc.startswith("$") and not re.search(r"close code|close_code", req, re.I):
                f["close_code"] = "$" + _add_input(fl, "close_code", "Value of close_code to set on the records.") \
                    if "close_code" not in {v.get("name") for v in fl.get("variables") or []} else "$close_code"
                self.notes.append("close code -> $close_code")
            fd = a.get("find")
            if action.endswith("word/replace_text") and isinstance(fd, str) and not fd.startswith("$") and \
                    fd not in req:
                if fd not in placeholders:
                    what = re.sub(r"^(?:Fill in|Replace|Put in|Write) ", "", str(s.get("description") or "")).strip(" .")
                    what = what if what.startswith("the ") else "the " + (what or "value")
                    base = "placeholder_" + (re.sub(r"\W+", "_", fd).strip("_").lower() or "text")
                    placeholders[fd] = _add_input(fl, base, f"Placeholder text in the template for {what}.")
                a["find"] = "$" + placeholders[fd]
                self.notes.append(f"template placeholder {fd} -> ${placeholders[fd]}")
            if action == "ooa.pdf/merge" and isinstance(a.get("folder"), str) and isinstance(a.get("target"), str):
                tgt = a["target"]
                folder, name = G.path_parts(tgt)[0], G.path_parts(tgt)[1]
                if folder.rstrip("\\").lower() == a["folder"].rstrip("\\").lower() and G.norm(tgt) not in G.norm(req):
                    var = _add_input(fl, "output_folder", f"Folder to save {name} in (not the folder of the PDFs "
                                                          f"to merge).")
                    _replace_everywhere(fl, tgt, "${" + var + "}\\" + name)
                    self.notes.append(f"merged file out of the merged folder -> ${{{var}}}\\{name}")
        hay_cols = hay_full
        bad = G.made_up_columns(fl, hay_cols, self.rec.get("variables") is not None)
        tabs = G.table_columns(fl)
        for t, c in bad:
            ct, rows = tabs.get(t, (None, []))
            if ct is not None:
                cols = (ct.get("args") or {}).get("columns") or []
                ct["args"]["columns"] = [x for x in cols if x != c]
                if not ct["args"]["columns"]:
                    raise Unfixable(f"made_up_column all of {t}")
            for vals in rows:
                vals.pop(c, None)
                if not vals:
                    raise Unfixable(f"made_up_column all of {t}")
            self.notes.append(f"made-up column {c} of {t} dropped")
        for sid, var, col in G.sql_result_columns(fl):
            for v in fl.get("variables") or []:
                if v.get("name") == var:
                    d = str(v.get("description") or "").rstrip(".")
                    m = re.search(r"\(it returns ([^;)]*)", d)
                    if m:
                        cols = [c for c in m.group(1).split(", ") if c.lower() != col.lower()] + [col]
                        d = d[:m.start(1)] + ", ".join(cols) + d[m.end(1):]
                    elif d.endswith(")"):
                        d = d[:-1] + "; it returns " + col + ")"
                    else:
                        d += f" (it returns {col})"
                    v["description"] = d + "."
                    self.notes.append(f"SQL input {var} lists the column {col}")

    def shared_item_name(self):
        """'Upload the budget draft and email a link.' whose upload reads $finance_path ('the finance workbook',
        named after the folder): the file is called what the request calls it."""
        m = re.match(r"^Upload the (.+?) and email a link\.$", str(self.flow.get("description") or ""))
        if not m:
            return
        item = m.group(1)
        for s, _ in F.walk(self.flow.get("steps")):
            lp = (s.get("args") or {}).get("local_path") if _UPLOAD.search(s.get("action") or "") else None
            if not isinstance(lp, str) or not G._FULL_REF.fullmatch(lp.strip()):
                continue
            old = lp.strip().lstrip("$").strip("{}")
            toks = [t for t in re.split(r"_", old) if t not in ("path", "file", "workbook", "document", "pdf")]
            if not toks:
                continue
            words = re.compile(r"\bthe " + "[ _]".join(map(re.escape, toks)) +
                               r" (?:workbook|file|PDF|document|presentation)\b")
            if any(t in item.lower() for t in toks):
                self.text_subs.append((words, "the " + item))
                continue
            slug = re.sub(r"[^a-z0-9]+", "_", re.sub(r"^new ", "", item.lower())).strip("_")
            name = _add_input(self.flow, slug + "_file", f"Path of the {item}.")
            self.flow["variables"] = [v for v in self.flow["variables"] if v.get("name") != old]
            s["args"]["local_path"] = "$" + name
            self.text_subs.append((words, "the " + item))
            self.notes.append(f"${old} -> ${name} ({item})")

    def print_facts(self):
        """A print record states its file, printer and copies as facts when the request gives them."""
        if self.rec.get("facts") != [] or not isinstance(self.flow, dict):
            return
        facts = []
        m = G._FILE.search(self.req)
        for s, _ in F.walk(self.flow.get("steps")):
            a = s.get("args") or {}
            if (s.get("action") or "").endswith("/print_file"):
                if m:
                    facts.append(["file", m.group(0)])
                p = a.get("printer")
                if isinstance(p, str) and "$" not in p and G.name_said(p, self.req):
                    facts.append(["printer", p])
                c = a.get("copies")
                if c is not None and str(c) in G.request_numbers(self.req):
                    facts.append(["copies", str(c)])
        if facts:
            self.rec["facts"] = facts
            self.notes.append(f"facts {facts}")

    def restore_links(self):
        urls = [u.rstrip(".,;:)!?") for u in G._URL.findall(self.req)]
        if not urls:
            return
        for v in list(self.flow.get("variables") or []):
            n = v.get("name", "")
            if v.get("direction") != "input" or "link" not in n:
                continue
            body = json.dumps(self.flow, ensure_ascii=False)
            if any(u in body for u in urls) or len(urls) != 1:
                continue
            u = urls[0]

            def walk(x):
                if isinstance(x, dict):
                    return {k: walk(y) for k, y in x.items()}
                if isinstance(x, list):
                    return [walk(y) for y in x]
                if isinstance(x, str):
                    return re.sub(r"\$\{" + re.escape(n) + r"\}|\$" + re.escape(n) + r"(?!\w)", u, x)
                return x
            for s, _ in F.walk(self.flow.get("steps")):
                if isinstance(s.get("args"), dict):
                    s["args"] = walk(s["args"])
            _drop_unused_input(self.flow, n)
            self.notes.append(f"link {u} given by the request restored")

    def uploads(self):
        """An upload names the remote file only when the request does or the local file has that name."""
        written = {G.norm(v) for s, a, k, v in _args_strings(self.flow)
                   if isinstance(v, str) and k != "remote_path" and G.is_producer(s.get("action"), k, s)}
        for s, a, k, v in list(_args_strings(self.flow)):
            if k != "remote_path" or not _UPLOAD.search(s.get("action") or "") or not isinstance(v, str):
                continue
            lp = a.get("local_path")
            if "/" not in v and "\\" not in v or G.is_producer(s.get("action"), k, s) and isinstance(lp, str) and \
                    (G._bounded(G.norm(G.path_parts(lp)[1]), self.hay) or G.norm(lp) in written):
                continue                       # the remote file keeps the name of a local file the request gives
            folder, last = G.path_parts(v)
            if not G._EXT.search(last) or G._bounded(G.norm(last), self.hay) or "$" in last:
                continue
            action = s.get("action") or ""
            if action.startswith("ooa.microsoft365/") or action.startswith("ooa.google/"):
                new = folder                                     # ending with '/': the file keeps its name
                item = None
                outs = s.get("out") or {}
                if "item_id" in outs:
                    item = "id:${" + outs["item_id"] + "}"
                old = v
                a[k] = new
                for s2, a2, k2, v2 in list(_args_strings(self.flow)):
                    if s2 is not s and v2 == old:
                        if item is None:
                            raise Unfixable(f"made-up upload name read later: {old!r}")
                        a2[k2] = item
            else:
                name = _add_input(self.flow, "remote_file_name", "Name to give the file on the server.")
                new = folder + "${" + name + "}"
                old = v
                _replace_everywhere(self.flow, old, new)
            self.text_subs.append((re.compile(r"\b" + re.escape(last) + r"\b"), "the file"))
            self.notes.append(f"upload keeps the file name: {v!r} -> {a.get(k)!r}")

    def files_under_folder_vars(self):
        """'${input_folder}\\sales.xlsx' where the request never names sales.xlsx: the whole path is an input."""
        written = set()
        for s, _ in F.walk(self.flow.get("steps")):
            action = s.get("action") or ""
            for k, v in G.all_values(s):
                if not isinstance(v, str):
                    continue
                m = re.fullmatch(r"\$\{(\w+)\}([\\/])([^\\/$]+\.[A-Za-z0-9]{2,5})", v.strip())
                if G.is_producer(action, k, s):
                    written.add(G.norm(v))
                if not m or G.norm(v) in written or k not in G.DETAIL_KEYS or \
                        k == "remote_path" and _UPLOAD.search(action):
                    continue
                fvar, last = m.group(1), m.group(3)
                if G._bounded(G.norm(last), self.hay) or G._word_in(last, self.whay):
                    continue
                if G.is_producer(action, k, s):
                    continue
                ext = _ext(last)
                noun = NOUNS.get(ext, "file")
                toks = _said_tokens(re.sub(r"\.[A-Za-z0-9]{2,5}$", "", last), self.whay)
                toks = [" ".join(toks)] if len(toks) == 2 and G._bounded(" ".join(toks), self.whay) else toks[:1]
                base = {"workbook": "workbook", "CSV file": "csv_file", "PDF": "pdf_file", "document": "document",
                        "zip file": "zip_file", "image": "image_file", "presentation": "presentation"}.get(noun, "file")
                if toks:
                    base = toks[0].replace(" ", "_") + "_" + (base if base.endswith(("workbook", "document",
                                                                                         "presentation")) else "file")
                words = "the " + (toks[0] + " " if toks else "") + noun
                where = "in OneDrive" if fvar == "remote_folder" and "onedrive" in self.whay else ""
                desc = f"{noun[0].upper() + noun[1:]}{' ' + where if where else ''} (its path)."
                if toks:
                    desc = f"Path of the {toks[0]} {noun}{' in OneDrive' if where else ''}."
                name = _add_input(self.flow, base, desc)
                _replace_everywhere(self.flow, v, "$" + name)
                for s2, _ in F.walk(self.flow.get("steps")):            # inside texts: ${name}
                    for k2, v2 in list((s2.get("args") or {}).items()):
                        if isinstance(v2, str) and v in v2:
                            s2["args"][k2] = v2.replace(v, "${" + name + "}")
                fwords = {"remote_folder": "the OneDrive folder", "input_folder": "the input folder"}.get(fvar)
                if _drop_unused_input(self.flow, fvar) and fwords:
                    self.text_subs.append((re.compile(r"\s+(?:in|from|on|to|under) " + re.escape(fwords) +
                                                      r"\b"), ""))
                    self.text_subs.append((re.compile(r"\s+(?:in|from|on|to|under) the remote folder\b"), ""))
                self.text_subs.append((re.compile(r"(?<![\w\\/.-])" + re.escape(last) + r"\b"), words))
                self.notes.append(f"made-up file name {last!r} under ${fvar}: -> ${name}")

    def numbers_and_levels(self):
        for s, a, k, v in list(_args_strings(self.flow)):
            action = s.get("action") or ""
            if k in G.NUMBER_ARGS and isinstance(v, (int, float, str)) and not str(v).startswith("$") and \
                    str(v) not in self.nums:
                del a[k]
                self.notes.append(f"made-up {k} {v} dropped (the action's default)")
                if k == "copies":
                    self.text_subs += [(re.compile(r"\bprint \d+ cop(?:y|ies)\b"), "print it"),
                                       (re.compile(r"\b(\d+) cop(?:y|ies) of\b"), "")]
                if k == "sentences":
                    self.text_subs.append((re.compile(r"\s+in \d+ sentences\b"), ""))
                if k == "max_messages":
                    self.text_subs.append((re.compile(r"\bup to \d+ "), ""))
                if k == "max_seconds":
                    self.text_subs.append((re.compile(r",?\s+for (?:at most )?\d+ hours\b"), ""))
                if k in ("max_results", "limit", "top"):
                    self.text_subs.append((re.compile(r"\b(?:the )?(?:first|last|top) \d+ "), "the "))
            if k == "priority" and isinstance(v, str) and not v.startswith("$") and not G._LEVEL_SAID.search(self.req):
                del a[k]
                self.notes.append(f"made-up priority {v!r} dropped")
                self.text_subs.append((re.compile(r",? (?:with |at )?(?:a )?" + re.escape(v) + r" priority\b", re.I), ""))
            if k == "fields" and isinstance(v, dict):
                for fk in list(G.LEVEL_FIELDS & set(v)):
                    if not str(v[fk]).startswith("$") and not G._LEVEL_SAID.search(self.req):
                        del v[fk]
                        self.notes.append(f"made-up {fk} dropped")
            if k == "range" and action.endswith("sheets_append") and isinstance(v, str) and \
                    re.fullmatch(r"[A-Z]+:[A-Z]+", v.strip()) and v.strip() not in self.req:
                a[k] = "A1"
                self.notes.append(f"range {v} -> A1 (the table start)")

    def new_workbook_sheets(self):
        """A sheet name the flow gives a workbook it creates, when the request names none: no name (the default
        sheet), in every step of that workbook."""
        made = set()
        for s, a, k, v in list(_args_strings(self.flow)):
            if (s.get("action") or "").endswith("create_workbook") and k in ("sheet", "sheet_name") and \
                    isinstance(v, str) and "$" not in v and not G.name_said(v, self.req + " " + self.known):
                made.add(v)
        for s, a, k, v in list(_args_strings(self.flow)):
            if k in ("sheet", "sheet_name") and v in made:
                del a[k]
        for v in made:
            e = re.escape(v)
            self.text_subs += [(re.compile(r"\s*\((?:on )?(?:the )?sheet '?" + e + r"'?\)"), ""),
                               (re.compile(r",? on (?:a |the )?(?:sheet '?" + e + r"'?|'?" + e + r"'? sheet)\b"), ""),
                               (re.compile(r"\b(?:sheet '?" + e + r"'?|'?" + e + r"'? sheet)\b"), "the sheet")]
            self.notes.append(f"made-up sheet {v!r} of a new workbook dropped")

    def jql(self):
        for s, a, k, v in list(_args_strings(self.flow)):
            if k != "jql" or not isinstance(v, str):
                continue
            new = v
            for p in G._JQL_PROJECT.findall(v):
                if not G._bounded(p.lower(), G.norm(self.req + " " + self.known)):
                    name = _add_input(self.flow, "jira_project", "Key of the Jira project to search.")
                    new = re.sub(r"(\bproject\s*(?:=|in)\s*\(?\"?)" + re.escape(p) + r"\b", r"\g<1>${" + name + "}",
                                 new)
                    self.text_subs.append((re.compile(r"\b(?:in|from) " + re.escape(p) + r"\b"), ""))
                    self.text_subs.append((re.compile(r"\b" + re.escape(p) + r" "), ""))
            if re.search(r"this week|is hafte", self.req, re.I):
                new = new.replace("created >= -7d", "created >= startOfWeek()")
            if not re.search(r"sprint", self.req + " " + self.known, re.I):
                new = re.sub(r"\s*\bsprint in openSprints\(\)\s*AND\s+|\s+AND\s+sprint in openSprints\(\)", " ", new,
                             flags=re.I).strip()
            if new != v:
                a[k] = new
                self.notes.append(f"jql {v!r} -> {new!r}")

    def unfixable(self):
        for kind, where, key, val in G.word_issues(self.rec):
            if kind in ("made_up_field", "made_up_extension"):
                raise Unfixable(f"{kind} {val}")


# ---------------------------------------------------------------- after the detail fix: the words of the texts
# (pattern, replacement, words that keep the text as it is when the request says one of them)
_TEAM_SAID = r"(?-i:\b(?:IT|HR|Ops|OPS)\b)|\b(?:sales|finance|legal|payroll)\b"
TEXT_FIXES = [
    # whole template sentences first
    (r"\bowners of licences expiring this month\b", "owners of the licences listed there", r"month"),
    (r"Create accounts for this week's new hires in AD and Okta and tell HR\.",
     "Create AD and Okta accounts for the new hires in the Workday report and post how many were made.", r"\bHR\b"),
    (r"Remind everyone who has not filled in their hours this week\.",
     "Remind everyone who has not filled in their hours.", r"\bweek|hafte"),
    (r"Score today's Salesforce leads with AI and alert sales about hot ones\.",
     "Score the new Salesforce leads with AI and post the hot ones.", r"\bsales\b"),
    # promises and claims a sent text makes
    (r" We are on it and will update you within \d+ hours\.", " We are on it.", r"within \d+ hours"),
    (r"\bthe customer did not answer for (\d+) days\b", r"no change for \1 days in Waiting on Customer",
     r"did not answer"),
    (r"Our records show laptop \$\{r\.AssetTag\} is still with you\.", "Please return your laptop.", r"asset ?tag"),
    (r"Last day \$\{p\.LastDay\}\. ?", "", r"last (?:working )?day"),
    (r"\bCollect laptop \$\{p\.AssetTag\}\.", "Collect the laptop.", r"asset ?tag"),
    (r"\bthe ticket workbook\b", "the ticket export", r"^(?![\s\S]*\bticket export)"),
    (r"Please finish the compliance training by Friday\.", "Please finish the compliance training.", r"friday"),
    (r"Your hours for this week are missing\.", "Your hours are missing.", r"\bweek|hafte"),
    (r" Please add them by 5 pm\.", " Please add them.", r"5 ?pm"),
    (r"Score this lead 0-100 for fit with a mid-market finance software buyer\.",
     "Score this lead 0-100 for how likely it is to buy.", r"mid-market|software buyer"),
    # times the request does not give
    (r"\bWrite today\b", "Write the date", r"\btoday"),
    (r"\s+today(?=\s*[;.:!]|\s*$)", "", r"\btoday|\baaj\b"),
    (r"\btoday's\s+(?!date\b)", "the ", r"\btoday|\baaj\b"),
    (r"(?<![\w-])this month(?:'s)?\s*", "", r"\bmonth|mahin"),
    (r"\bMonth-end revenue\b", "Revenue", r"month"),
    (r"\bMonth-end pack\b", "The pack", r"month"),
    (r" is due to close this week\.", " is due to close.", r"\bweek|hafte"),
    (r"\bthis week's\s+", "the ", r"\bweek|hafte"),
    (r"\s+(?:this|every) week\b", "", r"\bweek|hafte"),
    (r"\blast night's backup\b", "the backup", r"\bnight\b|\braat\b"),
    (r"\bevery morning\b", "every day", r"^(?![\s\S]*(?<![a-z])(?:daily|every day|roz))|morning|subah"),
    (r"\s+every (?i:morning|evening|friday|monday)\b", "", r"\b(?:morning|evening|friday|monday|subah|shaam)"),
    (r"\bweekly\s+", "", r"\bweekly|every week|har hafte"),
    (r"\s+from today's mails\b", " from the mails", r"\btoday"),
    # teams and departments the request does not name
    (r"\bthe finance controller\b", "the controller", r"finance"),
    (r"\bthe (?:IT|Sales|Ops|HR|Finance) Teams channel\b", "the Teams channel", _TEAM_SAID),
    (r"\b(?:IT|Sales|Ops|HR|Finance) > ", "", _TEAM_SAID),
    (r"\bin (?:IT|Sales|Ops) Teams\b", "in Teams", _TEAM_SAID),
    (r"\bOpen a claim\b", "Open a ticket", r"claim"),
    (r"\b(?:to|on) the claim\b", "to the ticket", r"claim"),
    (r"\bDamage claim: ", "Damage: ", r"claim"),
    (r"\bin Ops Tasks\b", "in the Asana project", _TEAM_SAID),
    (r"\bthe team Teams channel\b", "the Teams channel", r"^$"),
    (r"\bthe team > ", "", r"^$"),
    (r"\bthe sheet tab\b", "the sheet", r"^$"),
    (r"\b(Read|Open|read|open) the sheet of (?=the |[A-Za-z]:\\|\$)", r"\1 ", r"^$"),
    (r"\bTeams channel > ", "Teams channel ", r"^$"),
    (r"(?<=\bin) > (?=\w)", " ", r"^$"),
    (r"\bof Ops Tasks\b", "of the project to add the tasks to", _TEAM_SAID),
    (r"\bthe sales database\b", "the database", r"sales"),
    (r"\bthe (?:finance|ops|sales|hr|it|legal|payroll) (workbook|file|folder|CSV file|PDF|document|sheet)\b",
     r"the \1", _TEAM_SAID),
    (r"\band alert sales about hot ones\b", "and post the hot ones", r"\bsales\b"),
    (r"\bevery unread support email\b", "every unread email", r"support"),
    (r"\bAdd it to the staff group\b", "Add it to the group", r"staff"),
    # SQL the request never gives, numbers that only repeated a made-up value
    (r"\s*\(SELECT [^()]*(?:\([^()]*\)[^()]*)*\)", "", r"(?i:select )"),
    (r"\bexport the this week's\b", "export this week's", r"^$"),
    (r",?\s+every \d+ seconds\b", "", r"\bseconds?\b"),
    (r"\bthe claim reference\b", "the reference", r"claim"),
    (r"\bthat employee's manager\b", "their manager", r"employee"),
    # facts a text states that the request never gives (grounding_check.FACT_PHRASES)
    (r"\s*[;,]\s*the (?:CSV|file|report|workbook) is in the usual place\b", "", r"usual place"),
    (r"\s*The password will be shared separately\.", "", r"separately"),
    (r"\bCollect laptop from\b", "Asset return:", r"laptop"),
    (r"\bfor the laptop\b", "for the asset return", r"laptop"),
    (r"\b(the|a) laptop\b", r"\1 asset", r"laptop"),
    (r"\bPlease decide on the renewal; (?=\w)", "", r"renew"),
    (r"\bPlease decide on the renewal\b\.?", "", r"renew"),
    (r"^Renew (\$\{[^}]+\})$", r"\1 is ending", r"renew"),
    (r"\s+and set up renewal tasks\b", " and follow each one up", r"renew"),
    (r"\beach shortlisted\b", "each", r"shortlist"),
    (r"\bshortlisted\s+", "", r"shortlist"),
    (r"\bthe shortlist\b", "the candidates workbook", r"shortlist"),
    (r"\bthe folder we always use for exports\b", "the usual folder", r"alw\w* use"),
    (r"\s+with the close code\b", "", r"close code|close_code"),
    (r"\bthe policy (?:index|documents)\b", "the index", r"polic"),
    (r"\bthe supplier invoices\b", "the attachments", r"supplier"),
    (r"\s+of Inbox\b", "", r"inbox"),
    (r"\b(each|every|the) open shipment(s?)\b", r"\1 shipment\2", r"open[ _]shipment"),
    (r"\b(?:B|b)ackup file\b", "file", r"backup|\.bak\b"),
    (r"\bthe prices?\b", "the rate", r"pr+ice|cost|^(?![\s\S]*\brate\b)"),
    (r"\s*\(\s*\)", "", r"^$"),
    (r"\b(each|every) (new )?(scanned )?PDFs\b", r"\1 \2\3PDF", r"^$"),
    # round 6: facts a text states that the request never gives (grounding_check.FACT_PHRASES)
    (r"\bERP ", "", r"\berp\b"),
    (r"\bsend (\S+) the count and (?:the )?hash\b", r"let \1 know", r"\bcount\b"),
    (r"\b(Email [\w .@-]+?) the count and the hash\b", r"\1 the result", r"\bcount\b"),
    (r"\bthe count and (?:the )?hash\b", "the result", r"\bcount\b"),
    (r"\bthe logistics mailbox\b", "the mailbox", r"logistic"),
    (r"\bbank (statements?)\b", r"\1", r"bank"),
    (r"\bthe partner API\b", "the API", r"partner"),
    (r"\bthe partner accepted\b", "the API accepted", r"partner"),
    (r"\bwith the partner secret\b", "with the shared secret", r"partner"),
    (r"\bwith the partner\b", "for the API", r"partner"),
    (r"\bthe (?:EDI |bank |)partner's ", "the ", r"partner"),
    (r"(?<![\w@.$-])partner (?=SFTP|FTP|server|portal)", "", r"partner"),
    (r"\bsalesperson\b", "person", r"\bsales\b(?![\\/])|salespe"),
    (r"\bsalespeople\b", "people", r"\bsales\b(?![\\/])|salespe"),
    (r"\bwhose Achieved is (?:below|less than|under) (?:their )?Target\b", "who is below target", r"achiev"),
    (r"\s*Let's talk about the plan\.", "", r"\btalk\b"),
    (r"\s*Please approve or reject\.", "", r"approv|reject"),
    # the request's own words for a place
    (r"\b(the|which) website\b", r"\1 portal", r"^(?![\s\S]*\bportal\b)|\bwebsite\b"),
    # file types a question / understand adds
    (r"\binvoice PDFs\b", "invoice attachments", r"(?i:pdf)"),
]
_TEXT_FIXES = [(re.compile(p), r, re.compile(g, re.I)) for p, r, g in TEXT_FIXES]


def said_back(rec, notes):
    """Details the request gives that the clear rewrite left out: the OU and the first-sign-in password change of
    a new AD user, the name of a file written per row ('in D:\\Legal\\outgoing named after the customer')."""
    req = str(rec.get("request") or "")
    fl = rec.get("flow") if isinstance(rec.get("flow"), dict) else {}
    keys = [k for k in ("clear", "understand") if isinstance(rec.get(k), str) and
            not (k == "understand" and rec.get("variables") is not None)]
    m = re.search(r"\bcreate (?:the|an|their) AD user in ([\w -]+?) \((must change password)\)", req, re.I)
    if m:
        for k in keys:
            t = rec[k]
            if m.group(2) not in t and re.search(r"\bcreate the AD user(?= *[,;])", t):
                rec[k] = re.sub(r"\bcreate the AD user(?= *[,;])", f"create the AD user in {m.group(1)} "
                                                                     f"({m.group(2)})", t, count=1)
                notes.append(f"{k}: AD OU and password change said back")
    m = re.search(r"\b(?:in|into) ((?:[A-Za-z]:\\|\\\\)[^\s,;]+) (named after the [\w ]+?)(?=[,;.]|$| and\b)", req)
    if m:
        for k in keys:
            t = rec[k]
            if m.group(2) not in t and t.count(m.group(1)) == 1:
                rec[k] = re.sub(re.escape(m.group(1)) + r"(?![\w\\])", lambda _: m.group(1) + " " + m.group(2), t)
                notes.append(f"{k}: '{m.group(2)}' said back")


def fix_words(rec, extra_subs, notes):
    """Neutral wording for made-up words (times, teams, promises, SQL) in every text of the record, then texts that
    still say what the request does not are replaced by the clear rewrite or the record is dropped."""
    req = str(rec.get("request") or "")
    known = " ".join(str(v.get("name")) for v in rec.get("variables") or [] if isinstance(v, dict))
    hay = (req + " " + known).replace("_", " ").replace(".", " ").replace("@", " ")
    subs = [(p, r) for p, r in extra_subs] + [(p, r) for p, r, g in _TEXT_FIXES if not g.search(hay)]
    nums = G.request_numbers(req + " " + known) | G.ALWAYS_NUMBERS

    def threshold(t):
        """'Metal Prices under 1200' in a subject when the request does not give 1200: the subject without it."""
        return re.sub(r"\s+(?:under|over|above|below) (\d[\d,]*)$",
                      lambda m: "" if m.group(1).replace(",", "") not in nums else m.group(0), t)

    def fix(t):
        if not isinstance(t, str) or not t:
            return t
        o = t
        for p, r in subs:
            t = p.sub(r, t)
        if t != o:
            t = re.sub(r"\s{2,}", " ", t).strip()
            t = re.sub(r"\s+([,.;:])(?![\w*])", r"\1", t)
            t = re.sub(r"\bthe the\b", "the", t)
            t = re.sub(r"(^|[.!?]\s+)the ", lambda m: m.group(1) + "The ", t)
            if o[:1].isupper() and t[:1].islower():
                t = t[:1].upper() + t[1:]
        return t
    is_part = rec.get("variables") is not None
    for k in ("clear", "understand", "question"):
        if isinstance(rec.get(k), str) and not (k == "understand" and is_part):
            rec[k] = fix(rec[k])
    if isinstance(rec.get("steps"), list):
        out = []
        for line in rec["steps"]:
            head, sep, tail = str(line).partition(" -> ")
            m = re.match(r"^(\s*\d+\.\s*(?:Otherwise: )?)(.*)$", head)
            if m:
                body = fix(m.group(2))
                head = m.group(1) + (body[:1].upper() + body[1:] if body else body)
            else:
                head = fix(head)
            out.append(head + sep + tail)
        rec["steps"] = out
    fl = rec.get("flow")
    if isinstance(fl, dict):
        fl["description"] = fix(fl.get("description"))
        for v in fl.get("variables") or []:
            if isinstance(v, dict) and isinstance(v.get("description"), str):
                v["description"] = fix(v["description"])
        for s, _ in F.walk(fl.get("steps")):
            if isinstance(s.get("description"), str):
                d = fix(s["description"])
                s["description"] = d[:1].upper() + d[1:] if d else d
            for k, v in list((s.get("args") or {}).items()):
                if k in G.TEXT_KEYS and isinstance(v, str):
                    s["args"][k] = fix(threshold(v))
                elif k == "fields" and isinstance(v, dict):
                    for fk, fv in list(v.items()):
                        if isinstance(fv, str) and "$" not in fv[:1]:
                            v[fk] = fix(fv)
    if rec.get("kind") == "rewrite" and isinstance(rec.get("clear"), str):
        bad = {w for kind, w, _, _ in G.word_issues(rec) if kind.startswith("made_up") or kind == "dropped_ask"}
        if not {"clear"} & bad and bad & {"understand", "flow.description"}:
            for k in ("understand",):
                if k in bad and isinstance(rec.get(k), str):
                    rec[k] = rec["clear"]
                    notes.append("understand -> the clear rewrite")
            if "flow.description" in bad and isinstance(fl, dict):
                fl["description"] = rec["clear"]
                notes.append("flow description -> the clear rewrite")
    said_back(rec, notes)
    if re.search(r"\b(?:let|tell|inform|notify)\b[^.]{0,20}\battendees\b", req, re.I) and \
            isinstance(rec.get("clear"), str) and "attendee" not in rec["clear"].lower() and isinstance(fl, dict) and \
            any((s.get("action") or "").endswith("/update_event") for s, _ in F.walk(fl.get("steps"))):
        for k in ("clear", "understand"):
            if isinstance(rec.get(k), str):
                rec[k] = re.sub(r" \(start and end\)", " (start and end; the update goes to the attendees)", rec[k])
        if isinstance(fl.get("description"), str):
            fl["description"] = re.sub(r" \(start and end\)", " (start and end; the update goes to the attendees)",
                                       fl["description"])
        notes.append("clear says the attendees get the update")


def round6_texts(rec, notes):
    """A schedule fact the request does not give goes; the rewrite names no file the flow makes as if it were the
    user's ('as a PDF (C:\\Admin\\x.pdf)'); a clarify's understand keeps the request's words ('the spreadsheet
    thing') and its schedule ('every evening')."""
    req = str(rec.get("request") or "")
    if isinstance(rec.get("facts"), list):
        keep = [f for f in rec["facts"] if not (isinstance(f, list) and len(f) == 2 and f[0] == "schedule" and
                                                 not G.schedule_said(f[1], req))]
        if len(keep) != len(rec["facts"]):
            notes.append("unsaid schedule fact dropped")
            rec["facts"] = keep

    def unparen(t):
        return G._PAREN_PATH.sub(lambda m: m.group(0) if G.norm(m.group(1)) in G.norm(req) else "", t)
    for k in ("clear", "understand"):
        if isinstance(rec.get(k), str) and not (k == "understand" and rec.get("variables") is not None):
            new = unparen(rec[k])
            if new != rec[k]:
                rec[k] = new
                notes.append(f"{k}: made file path dropped")
    fl = rec.get("flow")
    if isinstance(fl, dict) and isinstance(fl.get("description"), str):
        fl["description"] = unparen(fl["description"])
    # 'export it as PDF to Acme_MSA.pdf in the output folder': the rewrite names no file only the flow makes
    made = re.compile(r"\bto ([\w.-]+\.(?:pdf|csv|xlsx|docx|txt|zip|json)) in (the [\w ]*?folder)\b")
    for k in ("clear", "understand"):
        if isinstance(rec.get(k), str) and not (k == "understand" and rec.get("variables") is not None):
            new = made.sub(lambda m: m.group(0) if m.group(1).lower() in req.lower() else "to " + m.group(2), rec[k])
            if new != rec[k]:
                rec[k] = new
                notes.append(f"{k}: made file name dropped")
    # 'for each one where Amount is over 15,000, email their manager (ManagerEmail)': no column the request
    # does not name
    if isinstance(fl, dict):
        hay = G.norm(req + " " + " ".join(str(v.get("name")) for v in rec.get("variables") or [] if isinstance(v, dict)))
        hay = hay.replace(".", " ").replace("_", " ").replace("@", " ").replace("-", " ")
        cols = {m.group(1) for s, _ in F.walk(fl.get("steps")) for m in
                re.finditer(r"\$\{?[A-Za-z_]\w*\.([A-Z]\w*)", json.dumps(s.get("args") or {}))}
        cols = {c for c in cols if not G._bounded(c.lower(), hay)}
        for c in cols:
            e = re.escape(c)
            pats = [(re.compile(r"\bwhere " + e + r" is ((?:over|above|below|under|more than|less than) )"), r"\1"),
                    (re.compile(r" \(" + e + r"\)"), "")] if not G._bounded(c.lower(), hay) else \
                [(re.compile(r"\bwhere " + e + r" is ((?:over|above|below|under|more than|less than) )"), r"\1")]
            for k in ("clear", "understand"):
                if isinstance(rec.get(k), str) and not (k == "understand" and rec.get("variables") is not None):
                    new = rec[k]
                    for p, r in pats:
                        new = p.sub(r, new)
                    if new != rec[k]:
                        rec[k] = new
                        notes.append(f"{k}: made-up column {c} not named")
            if isinstance(fl.get("description"), str):
                new = fl["description"]
                for p, r in pats:
                    new = p.sub(r, new)
                fl["description"] = new
    if rec.get("kind") == "clarify" and isinstance(rec.get("understand"), str):
        u = rec["understand"]
        m = re.search(r"\bthe (\w+) th+ing\b", req, re.I)
        if m:
            u = re.sub(r"\bthe (\w+) thing\b", lambda x: x.group(0) if re.search(
                r"\b" + re.escape(x.group(1)) + r" th+ing", req, re.I) else f"the {m.group(1).lower()} thing", u)
        clean = G._FILE.sub(" ", G._WINPATH.sub(" ", G._URL.sub(" ", req)))
        sm = re.search(r"\bevery (?:evening|morning|day|week|month|friday|monday)\b|\bdaily\b", clean, re.I)
        same = {"daily": ("daily", "every day"), "every day": ("daily", "every day")}
        if sm and not any(x in u.lower() for x in same.get(sm.group(0).lower(), (sm.group(0).lower(),))):
            head, sep, tail = u.partition(". Not said:")
            when = re.sub(r"\b(friday|monday)\b", lambda x: x.group(1).capitalize(), sm.group(0).lower())
            u = head.rstrip(". ") + " " + when + (sep + tail if sep else ".")
        u = re.sub(r"\bevery (friday|monday)\b", lambda x: "every " + x.group(1).capitalize(), u)
        um = re.search(r"\b(usual|concerned) (people|person|team|guys|folks|logon|log)\b", req, re.I)
        if um:
            who = {"logon": "people", "log": "people"}.get(um.group(2).lower(), um.group(2).lower())
            u = re.sub(r"\bthe right (?:person|people)\b", f"the {um.group(1).lower()} {who}", u)
        if u != rec["understand"]:
            rec["understand"] = u
            notes.append("clarify understand keeps the request's words")


def fix_record(rec):
    """Fix one record in place; returns the notes (empty when nothing changed). Raises Unfixable for a record the
    fix cannot make faithful cleanly."""
    before = json.dumps(rec, sort_keys=True)
    pre_notes = []
    pre = PreFix(rec, pre_notes)
    subs = pre.run()
    notes = Fixer(rec).run()
    subs += pre.after_fix()
    notes = pre_notes + notes
    fix_words(rec, subs, notes)
    pre.notes = notes
    pre.part_texts()
    stale = {(k, v) for _, _, k, v in G.stale_facts(rec)}
    if stale:
        rec["facts"] = [f for f in rec["facts"] if not (isinstance(f, list) and len(f) == 2 and tuple(f) in stale)]
        notes.append(f"stale facts dropped {sorted(stale)}")
    round6_texts(rec, notes)
    if json.dumps(rec, sort_keys=True) != before and not notes:
        notes = ["texts"]
    left = G.check_record(rec)
    if left:
        raise Unfixable("still: " + "; ".join(f"{k} {w} {v}" for k, w, _, v in left[:3]))
    return notes


def fix_file(path, check=False):
    lines = [l for l in open(path, encoding="utf-8") if l.strip()]
    out, changed, notes, dropped = [], 0, [], []
    for i, line in enumerate(lines, 1):
        rec = json.loads(line)
        try:
            n = fix_record(rec)
        except Unfixable as e:
            dropped.append((i, str(e)))
            continue
        if n:
            changed += 1
            notes.append((i, n))
        out.append(json.dumps(rec, ensure_ascii=False))
    if not check:
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(out) + "\n")
    return changed, notes, dropped


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    for p in a.files:
        changed, notes, dropped = fix_file(p, a.check)
        why = collections.Counter(re.sub(r"[:'\"].*", "", d) for _, d in dropped)
        print(f"{os.path.basename(p)}: {changed} records {'would change' if a.check else 'changed'}, "
              f"{len(dropped)} {'would be ' if a.check else ''}dropped {dict(why)}")
        if a.verbose:
            for i, n in notes:
                print(f"  {i}: " + "; ".join(n))
            for i, d in dropped:
                print(f"  DROP {i}: {d}")
