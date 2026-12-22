"""Parametrised draft flows for common office request families (draft flows only; a person still has to say "yes").

draft(text) -> (family, flow) or None. Only families in REVIEWED draft, and only when the WHOLE request has the reviewed
wording, so an added condition, filter or extra action always declines. candidate(text) is the looser match used to
report why the other families have no draft. Rules:
  * only real catalog actions and arguments; a value the request does not give becomes an input variable;
  * a template matches only when its words are all there (need) and the request asks for nothing the template cannot
    do (GUARDS: any service or operation it does not list in `handles` rejects it);
  * anything else stays NO DRAFT. verify_gold still checks every draft (build_human_check.draft_row).
Request text is only matched against the patterns below; nothing from it is run or followed.
"""
import re

_I = re.I
# services and operations a template must say it handles; otherwise a request naming one is not matched
GUARDS = {
    "gdrive": r"\bgoogle drive\b", "onedrive": r"\bone ?drive\b", "sharepoint": r"\bshare ?point\b",
    "teams": r"\bteams\b", "email": r"\be-?mails?\b|\binbox\b|\boutlook\b|\bthunderbird\b|\battachments?\b|\bsend",
    "upload": r"\bupload", "download": r"\bdownload", "zip": r"\b7-?zip\b|\bun?zip|\bcompress|\barchive",
    "print": r"\bprint", "delete": r"\bdelet|\bremov", "password": r"\bpassword", "schedule": r"\bschedul|\bevery (?:day|week|month)",
    "cond": r"\bif\b|\bwhen\b|\bunless\b|\bexclud|\bbut\b|\bignore", "rename": r"\brenam", "merge": r"\bmerg|\bcombin",
    "split": r"\bsplit", "convert": r"\bconvert", "browser": r"\bbrowser\b|\bchrome\b|\bweb ?(?:page|site)\b",
    "sort": r"\bsort", "other_app": r"\bdevops\b|\bsap\b|\bplanner\b|\bslack\b|\bsalesforce\b|\bgroups?\b",
}
TEMPLATES = []


def template(family, need, handles=(), never=None):
    def reg(fn):
        TEMPLATES.append((family, [re.compile(p, _I) for p in need], set(handles),
                          re.compile(never, _I) if never else None, fn))
        return fn
    return reg


def matches(text):
    """Names of every template that matches (a request two templates claim is ambiguous: no draft)."""
    out = []
    for family, need, handles, never, fn in TEMPLATES:
        if not all(r.search(text) for r in need) or (never and never.search(text)):
            continue
        if any(k not in handles and re.search(rx, text, _I) for k, rx in GUARDS.items()):
            continue
        out.append((family, fn))
    return out


# family -> the whole request (case, spacing and end punctuation aside); a person's "yes" rests on this review
REVIEWED = {
    "sharepoint_text_to_csv": r"retrieve data from single line of text from share ?point list and save it as csv file",
    "backup_folder_emails_to_drive":
        r"(?:please )?(?:help me )?back ?up my emails in [\"']\w+[\"'] folder in thunderbird and store the \.eml files "
        r"with only subject names to my google drive folder called [\"']\w+[\"']",
    "copy_by_type_recursive":
        r"recursively go through the folders of the ['\"]?[\w-]+['\"]? directory and copy any \.\w+ files found into "
        r"another directory named ['\"]?[\w-]+['\"]?",
    "copy_all_from_subfolders": r"copy all files from multiple subfolders into a folder(?: on (?:ubuntu|linux|windows))?",
    "pdf_split_pages":
        r"split each page of a pdf file into a separate file,? with a given file ?name output pattern",
    "email_on_cell_value": r"send e-?mail if a cell value matches",
    "bulk_email_from_excel": r"automating sending bulk emails from an excel file",
    "sheets_to_csv": r"save each sheet in a workbook to separate csv files",
    "local_to_onedrive": r"copy (?:a )?file from (?:a )?local share to (?:a )?shared one ?drive folder",
}
# shown to the person in the sheet's "check this" column
CHECK_NOTES = {
    "email_on_cell_value":
        "It checks one cell once (on the sheet the workbook opens on) and sends one email if what the cell shows "
        "matches the value you type, written the same way. If you meant a whole column or a partial match, do not say "
        "yes.",
    "bulk_email_from_excel":
        "Every row gets the same subject and text, one email per row of the sheet the workbook opens on, hidden and "
        "filtered-out rows too. A row without an address may stop the run part way, and running again emails the "
        "earlier rows again. If each email must be personalised or carry a file, do not say yes.",
    "sheets_to_csv":
        "Hidden sheets, rows and columns are saved too, written as Excel shows them. A CSV file with the same name "
        "as a sheet is overwritten. A sheet whose name has < > | or a quote mark may stop the run.",
    "sharepoint_text_to_csv":
        "This saves that one column for every item of the list (up to 100000 items). If you meant one item only, or "
        "more columns, do not say yes.",
    "backup_folder_emails_to_drive":
        "This reads the folder from your mail server, not from Thunderbird itself. It works only if the folder is also "
        "on the server (not under Local Folders). Emails with the same subject get files with the same name in Drive.",
    "copy_by_type_recursive":
        "All copies go into one folder, without the sub-folders; a repeated name gets a number. On Linux, names ending "
        "in capitals (such as .JPG) may be missed.",
    "copy_all_from_subfolders":
        "Files lying directly in the main folder are copied too. All copies go into one folder; a repeated name gets "
        "a number. Choose a target folder outside the main folder.",
    "pdf_split_pages":
        "You can only choose how the names start; they end in _part1, _part2 and so on. If you need your own numbering "
        "pattern, do not say yes.",
    "local_to_onedrive":
        "This works only if the shared OneDrive folder is synced on this computer. It copies one file and stops if a "
        "file with that name is already there.",
}


def reviewed(family, text):
    shape = REVIEWED.get(family)
    plain = " ".join(text.split()).rstrip(" .!?")
    return bool(shape and re.fullmatch(shape, plain, _I))


def draft(text):
    got = candidate(text)
    return got if got and reviewed(got[0], text) else None


def candidate(text):
    """The one matching template's flow, reviewed or not. Never a draft on its own."""
    found = matches(text)
    if len(found) != 1:
        return None
    family, fn = found[0]
    f = Flow(family)
    fn(f, text)
    return family, f.done()


class Flow:
    """A small builder: inputs are declared once, step ids are numbered, sessions are closed by the template."""

    def __init__(self, name):
        self.name, self.vars, self.steps, self.n = name, {}, [], 0

    def var(self, name, typ, direction, text=None, **kw):
        if name not in self.vars:
            v = {"name": name, "type": typ, "direction": direction}
            if direction == "input":
                v.update(required="default" not in kw, description=text)
            elif text:
                v["description"] = text
            v.update(kw)
            self.vars[name] = v
        return "$" + name

    def ask(self, name, text, typ="String", **kw):
        return self.var(name, typ, "input", text, **kw)

    def local(self, name, typ="String", **kw):
        self.var(name, typ, "local", **kw)
        return name

    def result(self, name, typ, text):
        self.var(name, typ, "output", text)
        return name

    def s(self, action, description, args=None, out=None, children=None):
        self.n += 1
        st = {"id": f"s{self.n}", "action": action, "description": description, "args": args or {}}
        if out:
            st["out"] = out
        if children is not None:
            st["children"] = children
        return st

    def add(self, *a, **kw):
        self.steps.append(self.s(*a, **kw))

    def each(self, over, item, description, body, typ="String", iterator="list", **extra):
        """A loop step; body() returns the steps inside (numbered after the loop step)."""
        self.local(item, typ)
        args = {"iterator": iterator, "over": over, "as": item}
        if over is None:            # a toolkit iterator takes iterator_args instead
            del args["over"]
        st = self.s("core/loop", description, dict(args, **extra), children=[])
        st["children"] = body()
        return st

    def done(self):
        title = self.name.replace("_", " ")
        return {"kind": "TaskBot", "id": self.name, "name": title, "description": title,
                "variables": list(self.vars.values()), "steps": self.steps}

    # ---- shared pieces
    def mail_connect(self, send=False):
        args = {"imap_host": self.ask("mail_server", "Your incoming mail server (ask IT)."),
                "user": self.ask("mail_user", "Your mailbox user name."),
                "password": self.ask("mail_password", "Your mailbox password.", "Credential")}
        if send:
            args["smtp_host"] = self.ask("send_server", "Your outgoing mail server (ask IT).")
        self.add("ooa.email/connect", "Sign in to your mailbox", args)

    def mail_disconnect(self):
        self.add("ooa.email/disconnect", "Sign out of the mailbox")

    def token(self, service):
        return self.ask("access_token", f"The sign-in token for {service} (ask IT).", "Credential")

    def open_book(self, path, description, **args):
        self.add("ooa.excel/open", description, dict({"path": path}, **args))

    def close_book(self):
        self.add("ooa.excel/close", "Close the workbook")


# ---------------------------------------------------------------- PDF
@template("pdf_merge", [r"\bmerge\b|\bconcatenate\b", r"\blist of PDF files\b"], handles={"merge"})
def pdf_merge(f, text):
    args = {"files": f.ask("pdf_files", "The PDF files to join, in the order you want them.", "List"),
            "target": f.ask("result_pdf", "Where to save the joined PDF.")}
    if re.search(r"\bgiven pages\b", text, _I):
        args["pages"] = f.ask("page_ranges", "Which pages to take from each file, one entry per file, in the same "
                                             "order (for example 1-3).", "List")
        desc = "Take the pages you listed from each PDF in your list and join them into one new PDF"
    else:
        desc = "Join all the PDF files in your list, in order, into one new PDF"
    f.add("ooa.pdf/merge", desc, args)


@template("pdf_split_pages", [r"\bsplit each page\b", r"\bPDF\b", r"\bseparate file\b"], handles={"split"})
def pdf_split(f, text):
    f.add("ooa.pdf/split", "Save every page of your PDF as its own file, named with your prefix and a number",
          {"path": f.ask("pdf_file", "The PDF to split."), "mode": "pages_per_file", "pages_per_file": 1,
           "target_folder": f.ask("target_folder", "Folder for the new files."),
           "file_prefix": f.ask("name_prefix", "How each new file name should start.")})


@template("pdf_extract_pages", [r"\bextract pages (\d[\d\-, and]*\d) from a PDF\b", r"\bsave them as\b"])
def pdf_pages(f, text):
    spec = re.search(r"\bextract pages (\d[\d\-, and]*\d) from", text, _I).group(1)
    pages = ",".join(re.findall(r"\d+(?:-\d+)?", spec))
    f.add("ooa.pdf/split", f"Copy pages {pages} of your PDF into one new file in the folder you choose",
          {"path": f.ask("pdf_file", "The PDF to take pages from."), "mode": "selected_pages", "pages": pages,
           "target_folder": f.ask("target_folder", "Folder for the new PDF."),
           "file_prefix": f.ask("name_prefix", "Name for the new PDF.")})


@template("pdf_text_to_excel", [r"\bextract text from PDF\b", r"\bsave\b", r"\bexcel\b"])
def pdf_to_excel(f, text):
    f.add("ooa.pdf/extract_text", "Read all the text of your PDF", {"path": f.ask("pdf_file", "The PDF to read.")},
          {"text": f.local("pdf_text")})
    f.add("ooa.excel/create_workbook", "Start a new Excel file", {"path": f.ask("excel_file", "New Excel file to save.")})
    f.add("ooa.excel/set_cell", "Write the PDF text into the cell you choose",
          {"cell": f.ask("target_cell", "Cell that receives the text."), "value": "$pdf_text"})
    f.add("ooa.excel/save", "Save the Excel file")
    f.close_book()


@template("pdf_tables_to_sheet", [r"\bextract data from PDF\b", r"\badd to worksheet\b"])
def pdf_tables(f, text):
    f.add("ooa.pdf/extract_tables", "Read the data in the tables of your PDF",
          {"path": f.ask("pdf_file", "The PDF to read.")}, {"table": f.local("pdf_table", "Table")})
    f.open_book(f.ask("excel_file", "The Excel file to add to."), "Open your Excel file")
    f.add("ooa.excel/write_table", "Add the PDF table to your worksheet, starting at the cell you choose",
          {"table": "$pdf_table", "sheet": f.ask("sheet_name", "The worksheet to add to."),
           "start_cell": f.ask("start_cell", "First empty cell where the data should go.")})
    f.add("ooa.excel/save", "Save the Excel file")
    f.close_book()


# ---------------------------------------------------------------- CSV / Excel
@template("csv_to_excel_table", [r"\bconvert CSV to Excel\b", r"\bformat as a table\b"], handles={"convert"})
def csv_to_excel(f, text):
    f.add("ooa.csv/read", "Read your CSV file", {"path": f.ask("csv_file", "The CSV file to convert.")},
          {"table": f.local("rows", "Table"), "row_count": f.local("row_total", "Number")})
    f.add("ooa.excel/create_workbook", "Start a new Excel file", {"path": f.ask("excel_file", "New Excel file to save.")})
    f.add("ooa.excel/write_table", "Put the CSV rows into the sheet, with the column names on top",
          {"table": "$rows", "include_header": True})
    f.add("ooa.excel/create_table", "Format the filled area as an Excel table",
          {"range": f.ask("data_range", "The filled area, for example the first to the last cell with data."),
           "name": f.ask("table_name", "A name for the table.")})
    f.add("ooa.excel/save", "Save the Excel file")
    f.close_book()


@template("sheets_to_csv", [r"\bsave each sheet\b", r"\bseparate CSV files\b"])
def sheets_to_csv(f, text):
    f.open_book(f.ask("excel_file", "The workbook to export."), "Open your workbook", read_only=True)
    f.add("ooa.excel/get_sheet_names", "Get the names of all sheets", out={"names": f.local("sheet_names", "List")})
    f.ask("target_folder", "Folder for the CSV files.")
    f.steps.append(f.each("$sheet_names", "sheet_name", "For each sheet in the workbook", lambda: [
        # every row as it is shown: no header guessing, blank rows kept, values as Excel's own CSV export writes them
        f.s("ooa.excel/get_all_cells", "Read everything on this sheet",
            {"sheet": "$sheet_name", "header": False, "keep_blank_rows": True, "read_as": "text"},
            {"table": f.local("sheet_rows", "Table")}),
        f.s("ooa.csv/write", "Save it as a CSV file named after the sheet, in your folder",
            {"table": "$sheet_rows", "path": "${target_folder}/${sheet_name}.csv", "header": False})]))
    f.close_book()


@template("workbook_to_pdf", [r"\bsave multiple sheets\b", r"\.?pdf\b"])
def workbook_pdf(f, text):
    f.add("ooa.excel_desktop/export_pdf", "Save all the sheets of your workbook into one PDF file",
          {"path": f.ask("excel_file", "The workbook to export."), "target": f.ask("pdf_file", "PDF file to create.")})


@template("copy_excel_values", [r"^copy cell values from one excel to another\b"])
def copy_cells(f, text):
    f.open_book(f.ask("source_file", "The Excel file to copy from."), "Open the Excel file you copy from",
                read_only=True)
    f.add("ooa.excel/get_range", "Read the cells you want to copy",
          {"range": f.ask("source_range", "Cells to copy.")}, {"table": f.local("copied", "Table")})
    f.close_book()
    f.open_book(f.ask("target_file", "The Excel file to copy into."), "Open the Excel file you copy into")
    f.add("ooa.excel/write_table", "Write the copied values starting at the cell you choose",
          {"table": "$copied", "start_cell": f.ask("target_cell", "Top left cell for the copied values.")})
    f.add("ooa.excel/save", "Save the second Excel file")
    f.close_book()


@template("excel_cells_from_files", [r"\blooping through all excel files\b", r"\bpulling data from specific cells\b"])
def cells_from_files(f, text):
    f.add("ooa.file/list", "Find all the Excel files in your folder",
          {"folder": f.ask("source_folder", "Folder with the Excel files."),
           "pattern": f.ask("file_pattern", "Which files to read, by name ending.")},
          {"files": f.local("excel_files", "List")})
    cells = f.ask("cell_list", "The cells to read from every file.", "List")
    f.result("results", "List", "One entry per file and cell: file, cell and value.")
    f.vars["results"]["default"] = []

    def per_file():
        opened = f.s("ooa.excel/open", "Open this Excel file", {"path": "$excel_file", "read_only": True})
        cell_loop = f.each(cells, "cell_name", "For each cell in your list of cells", lambda: [
            f.s("ooa.excel/get_cell", "Read that cell", {"cell": "$cell_name"}, {"value": f.local("cell_value")}),
            f.s("ooa.list/add_item", "Add the file name, cell and value to the results",
                {"list": "$results", "item": {"file": "$excel_file", "cell": "$cell_name", "value": "$cell_value"}},
                {"list": "results"})])
        return [opened, cell_loop, f.s("ooa.excel/close", "Close this Excel file")]

    f.steps.append(f.each("$excel_files", "excel_file", "For each Excel file found", per_file))


@template("csv_filter_columns", [r"\blines in a CSV file\b", r"\bends with\b", r"\bextract the \w+ and \w+ columns\b"])
def csv_filter(f, text):
    ending = re.search(r"ends with ['\"]([^'\"]+)['\"]", text, _I).group(1)
    f.add("ooa.csv/read", "Read your CSV file", {"path": f.ask("csv_file", "The CSV file to search.")},
          {"table": f.local("rows", "Table"), "row_count": f.local("row_total", "Number")})
    cols = [f.ask("third_column", "The name of the third column."), f.ask("sixth_column", "The name of the sixth column.")]
    f.add("ooa.datatable/filter", f"Keep the lines whose second column ends with {ending}, and only the third and "
                                  "sixth columns",
          {"table": "$rows", "column": f.ask("second_column", "The name of the second column."), "operator": "ends_with",
           "value": ending, "columns": cols},
          {"table": f.result("matching_lines", "Table", "The third and sixth columns of the matching lines.")})


@template("excel_current_sheet_to_csv", [r"\bexport the current sheet to a csv file\b"], handles={"cond"},
          never=r"\bif\b|\bwhen\b|\bunless\b")
def sheet_to_csv(f, text):
    f.open_book(f.ask("excel_file", "The Excel file, with the sheet to export saved as the active one."),
                "Open your Excel file", read_only=True)
    f.add("ooa.excel/save_as", "Save the current sheet as a CSV file",
          {"path": f.ask("csv_file", "CSV file to create: same folder and name as the Excel file, ending .csv."),
           "format": "csv"})
    f.close_book()


@template("excel_to_html_chrome", [r"\bconvert a \.xlsx file\b", r"\.html file\b", r"\bChrome\b"],
          handles={"convert", "browser"})
def excel_html(f, text):
    f.open_book(f.ask("excel_file", "The Excel file to convert."), "Open your Excel file", read_only=True)
    f.add("ooa.excel/get_all_cells", "Read everything on the sheet", out={"table": f.local("rows", "Table")})
    f.close_book()
    f.add("ooa.datatable/to_html", "Convert the sheet into a web page table", {"table": "$rows"},
          {"html": f.local("page_html")})
    f.add("ooa.file/write_text", "Save it as an .html file",
          {"path": f.ask("html_file", "The .html file to create."), "text": "$page_html"})
    f.add("ooa.browser/open", "Open the .html file in Chrome to view it",
          {"browser": "chrome", "url": f.ask("html_address", "The address of that .html file, as typed in Chrome.")})


@template("web_to_excel", [r"^extract data from web ?page to excel\b"], handles={"browser"})
def web_excel(f, text):
    f.add("ooa.browser/open", "Open the web page", {"url": f.ask("page_url", "Address of the web page.")})
    f.add("ooa.browser/extract_table", "Read the table of data on the page",
          {"selector": f.ask("table_selector", "Which table on the page to read (picked in the editor).")},
          {"table": f.local("page_table", "Table")})
    f.add("ooa.browser/close", "Close the browser")
    f.add("ooa.excel/create_workbook", "Start a new Excel file", {"path": f.ask("excel_file", "New Excel file to save.")})
    f.add("ooa.excel/write_table", "Put the data into the sheet", {"table": "$page_table"})
    f.add("ooa.excel/save", "Save the Excel file")
    f.close_book()


# ---------------------------------------------------------------- files and folders
@template("add_extension", [r"\badd the extension,? (\w{2,5}),? to\b", r"\bfiles\b"])
def add_extension(f, text):
    ext = re.search(r"\badd the extension,? (\w{2,5})", text, _I).group(1)
    f.add("ooa.file/list", "Find the files in your folder",
          {"folder": f.ask("source_folder", "Folder with the files."),
           "pattern": f.ask("file_pattern", "Which files to change, by name (use * for all).")},
          {"files": f.local("found_files", "List")})
    f.steps.append(f.each("$found_files", "file_path", "For each file found", lambda: [
        f.s("ooa.file/get_name", "Get the file's current name", {"path": "$file_path"},
            {"name": f.local("old_name")}),
        f.s("ooa.file/rename", f"Rename it to the same name with .{ext} added at the end",
            {"path": "$file_path", "new_name": "${old_name}." + ext})]))


@template("copy_tree_without_files", [r"\bcopy directory structure without copying files\b"], handles={"cond"},
          never=r"\bif\b|\bwhen\b|\bunless\b|\bexclud")
def copy_tree(f, text):
    source = f.ask("source_folder", "Folder whose folder structure you want.")
    target = f.ask("target_folder", "Where to build the empty copy.")
    f.add("ooa.folder/create", "Create the target folder", {"path": target})
    f.steps.append(f.each(None, "sub_folder", "For each folder inside the source folder, at any depth", lambda: [
        f.s("ooa.string/replace", "Work out the matching folder name under the target folder",
            {"text": "$sub_folder", "find": source, "replace_with": target}, {"result": f.local("new_folder")}),
        f.s("ooa.folder/create", "Create that folder, without any files", {"path": "$new_folder"})],
        iterator="ooa.folder/subfolders", iterator_args={"path": source, "include_subfolders": True}))


def _copy_flat(f, pattern, what, source="your folder", target="Folder to copy into."):
    """Copy matching files from a folder and all its sub-folders into one folder (file/copy with include_subfolders
    would rebuild the sub-folders under the target, so each file is copied on its own)."""
    f.add("ooa.file/list", f"Find {what} in {source} and all its sub-folders",
          {"folder": f.ask("source_folder", "Folder to search, including its sub-folders."), "pattern": pattern,
           "include_subfolders": True}, {"files": f.local("found_files", "List")})
    f.ask("target_folder", target)
    f.steps.append(f.each("$found_files", "file_path", "For each file found", lambda: [
        f.s("ooa.file/get_name", "Get the file's name", {"path": "$file_path"}, {"name": f.local("file_name")}),
        f.s("ooa.file/copy", "Copy it into your target folder (a file with the same name is kept too)",
            {"source": "$file_path", "target": "${target_folder}/${file_name}", "keep_both": True})]))


@template("copy_by_type_recursive", [r"\brecursively\b", r"\bcopy any \.(\w+) files\b", r"\bdirectory named\b"])
def copy_by_type(f, text):
    ext = re.search(r"\bany \.(\w+) files", text, _I).group(1)
    source = re.search(r"folders of the ['\"]?([\w-]+)['\"]? directory", text, _I)
    target = re.search(r"directory named ['\"]?([\w-]+)", text, _I)
    _copy_flat(f, "*." + ext, f"every .{ext} file",
               f"your '{source.group(1)}' folder" if source else "your folder",
               f"The '{target.group(1)}' folder to copy into." if target else "Folder to copy into.")


@template("copy_all_from_subfolders", [r"^copy all files from multiple subfolders into a folder\b"])
def flatten(f, text):
    _copy_flat(f, "*", "every file")


@template("find_folder_named_in_cell", [r"\bread text in exc?ell? cell\b", r"\bfind corresponding folder\b"])
def cell_folder(f, text):
    f.open_book(f.ask("excel_file", "The Excel file with the text."), "Open your Excel file", read_only=True)
    f.add("ooa.excel/get_cell", "Read the text in the cell you choose", {"cell": f.ask("cell", "Cell to read.")},
          {"value": f.local("cell_text")})
    f.close_book()
    f.add("ooa.folder/list_subfolders", "List the folders inside your main folder",
          {"path": f.ask("main_folder", "Folder in which to look.")}, {"folders": f.local("folders", "List")})
    f.add("ooa.list/filter", "Keep the folders whose name or path contains the text from the cell",
          {"list": "$folders", "operator": "contains", "value": "$cell_text"},
          {"list": f.result("matching_folders", "List", "The folders that match.")})


@template("local_to_onedrive", [r"\bcopy file from local share to\b", r"\bone ?drive folder\b"], handles={"onedrive"})
def to_onedrive(f, text):
    f.add("ooa.file/copy", "Copy the file from the local share into the shared OneDrive folder on this computer",
          {"source": f.ask("local_file", "The file on the local share."),
           "target": f.ask("onedrive_file", "Where it goes in the OneDrive folder that syncs on this computer "
                                            "(folder and file name).")})


# ---------------------------------------------------------------- email
@template("bulk_email_from_excel", [r"\bsending bulk emails from an excel file\b"], handles={"email"})
def bulk_email(f, text):
    f.open_book(f.ask("excel_file", "Excel file with one row per person."), "Open your list of people", read_only=True)
    f.add("ooa.excel/get_all_cells", "Read all the rows", out={"table": f.local("people", "Table")})
    f.close_book()
    f.mail_connect(send=True)
    f.ask("address_column", "Name of the column that holds the email address.")
    subject, body = f.ask("email_subject", "Subject of the email."), f.ask("email_body", "Text of the email.")

    def per_row():
        return [f.s("ooa.email/send", "Send your email to the address in this row",
                    {"to": {"expr": "$person[$address_column]"}, "subject": subject, "body": body})]

    f.steps.append(f.each("$people", "person", "For each row of the Excel file", per_row, typ="Dictionary",
                          iterator="table_rows"))
    f.mail_disconnect()


@template("email_on_cell_value", [r"^send email if a cell value matches\b"], handles={"email", "cond"})
def cell_email(f, text):
    f.open_book(f.ask("excel_file", "The Excel file to check."), "Open your Excel file", read_only=True)
    f.add("ooa.excel/get_cell", "Read the cell you choose",
          {"cell": f.ask("cell", "Cell to check."), "read_as": "text"}, {"value": f.local("cell_value")})
    f.close_book()
    f.ask("expected_value", "The value that should trigger the email.")

    def send():
        out = []
        keep, f.steps = f.steps, out
        f.mail_connect(send=True)
        f.add("ooa.email/send", "Send your email",
              {"to": f.ask("recipient", "Who gets the email."), "subject": f.ask("email_subject", "Subject."),
               "body": f.ask("email_body", "Text of the email.")})
        f.mail_disconnect()
        f.steps = keep
        return out

    st = f.s("core/if", "If the cell holds the value you expect",
             {"condition": {"op": "==", "left": "$cell_value", "right": "$expected_value"}}, children=[])
    st["children"] = send()
    f.steps.append(st)


@template("sharepoint_addresses_email", [r"\bsend an email\b", r"\baddresses from share ?point list\b"],
          handles={"email", "sharepoint"})
def sharepoint_email(f, text):
    f.add("ooa.microsoft365/get_list_items", "Read the items of your SharePoint list",
          {"access_token": f.token("Microsoft 365"), "site": f.ask("site", "Address of the SharePoint site."),
           "list": f.ask("list_name", "Name of the list with the addresses.")}, {"table": f.local("items", "Table")})
    f.add("ooa.datatable/column_to_list", "Take the email addresses from the address column",
          {"table": "$items", "column": f.ask("address_column", "Column that holds the email addresses."),
           "skip_empty": True}, {"list": f.local("addresses", "List")})
    f.add("ooa.list/join", "Put the addresses together, separated by semicolons",
          {"list": "$addresses", "separator": ";"}, {"text": f.local("to_line")})
    f.mail_connect(send=True)
    f.add("ooa.email/send", "Send your email to all those addresses",
          {"to": "$to_line", "subject": f.ask("email_subject", "Subject."), "body": f.ask("email_body", "Text.")})
    f.mail_disconnect()


def _list_mail(f, description, folder, **args):
    f.add("ooa.email/list", description, dict({"folder": folder}, **args), {"table": f.local("emails", "Table")})


def _each_mail(f, body, description="For each email found"):
    f.steps.append(f.each("$emails", "mail", description, body, typ="Dictionary", iterator="table_rows"))


@template("attachment_add_receive_time", [r"\brename a file'?s attachment with the mail receive time\b"],
          handles={"email", "rename"})
def receive_time(f, text):
    f.mail_connect()
    _list_mail(f, "Find the emails that have attachments", f.ask("mail_folder", "Mail folder to look in."),
               has_attachments_only=True,
               subject_contains=f.ask("subject_words", "Words in the subject of the emails you mean."))
    folder = f.ask("save_folder", "Folder where the attachments are stored.")

    def per_mail():
        return [
            f.s("ooa.email/save_attachments", "Save this email's attachments into your folder",
                {"id": "$mail.id", "folder": "$mail.folder", "target_folder": folder},
                {"files": f.local("saved", "List")}),
            f.s("ooa.datetime/format", "Write the time the email was received in a form allowed in file names",
                {"value": "$mail.received", "time_zone": "local",
                 "pattern": f.ask("time_format", "How to write the time (no characters a file name cannot hold).")},
                {"text": f.local("received_text")}),
            f.each("$saved", "saved_file", "For each saved attachment", lambda: [
                f.s("ooa.file/get_name", "Get its file name", {"path": "$saved_file"}, {"name": f.local("file_name")}),
                f.s("ooa.file/rename", "Rename it to the receive time followed by its old name",
                    {"path": "$saved_file", "new_name": "${received_text}_${file_name}"})])]

    _each_mail(f, per_mail)
    f.mail_disconnect()


@template("two_attachments_two_folders", [r"\bone email with two attachments\b", r"\beach attachment into a different "
                                          r"folder\b"], handles={"email"})
def two_folders(f, text):
    f.mail_connect()
    _list_mail(f, "Find the newest email with your subject words", f.ask("mail_folder", "Mail folder to look in."),
               has_attachments_only=True, max_results=1,
               subject_contains=f.ask("subject_words", "Words in the subject of the email."))
    first, second = f.ask("first_folder", "Folder for the first attachment."), \
        f.ask("second_folder", "Folder for the second attachment.")

    def per_mail():
        return [
            f.s("ooa.email/save_attachments", "Save both attachments into the first folder",
                {"id": "$mail.id", "folder": "$mail.folder", "target_folder": first},
                {"files": f.local("saved", "List")}),
            f.s("ooa.list/get_item", "Take the second saved file", {"list": "$saved", "position": 2},
                {"item": f.local("second_file")}),
            f.s("ooa.file/move", "Move the second file into the second folder",
                {"source": "$second_file", "target": "${second_folder}/"})]

    _each_mail(f, per_mail, "For the email found")
    f.mail_disconnect()


@template("open_attachment_in_excel", [r"\bdownload attachment from outlook and open in excel\b"],
          handles={"email", "download"})
def open_attachment(f, text):
    f.mail_connect()
    _list_mail(f, "Find the newest email with your subject words", "INBOX", max_results=1, has_attachments_only=True,
               subject_contains=f.ask("subject_words", "Words in the subject of the email."))

    def per_mail():
        return [
            f.s("ooa.email/save_attachments", "Download its attachment into your folder",
                {"id": "$mail.id", "target_folder": f.ask("save_folder", "Folder to save into.")},
                {"files": f.local("saved", "List")}),
            f.s("ooa.list/get_item", "Take the first saved file", {"list": "$saved", "position": 1},
                {"item": f.local("first_file")}),
            f.s("ooa.application/open_file", "Open it with Excel", {"path": "$first_file"})]

    _each_mail(f, per_mail, "For the email found")
    f.mail_disconnect()


@template("back_up_emails", [r"\bback ?up all the email files in my inbox\b", r"\beml\b"], handles={"email"})
def backup_inbox(f, text):
    f.mail_connect()
    _list_mail(f, "Find every email in your inbox", "INBOX", max_results=0)
    f.ask("backup_folder", "The backup folder.")
    _each_mail(f, lambda: [f.s("ooa.email/save_email_as_eml", "Save this email as its own .eml file in the backup folder",
                               {"id": "$mail.id", "local_path": "${backup_folder}/"})])
    f.mail_disconnect()


@template("star_folder_emails", [r"^add a star to every email in (?:local )?(\w+) folder\b"], handles={"email"})
def star(f, text):
    folder = re.search(r"\bin (?:local )?(\w+) folder", text, _I).group(1)
    f.mail_connect()
    _list_mail(f, f"Find every email in the {folder} folder", folder, max_results=0)
    _each_mail(f, lambda: [f.s("ooa.email/mark", "Add the star (follow-up flag) to this email",
                               {"id": "$mail.id", "folder": folder, "flagged": True})])
    f.mail_disconnect()


@template("latest_emails_report", [r"\blatest (\d+) emails in (\w+) folder\b", r"\breport\b", r"\bsender_name\b"],
          handles={"email", "sort"})
def email_report(f, text):
    m = re.search(r"\blatest (\d+) emails in (\w+) folder", text, _I)
    count, folder = int(m.group(1)), m.group(2)
    f.mail_connect()
    _list_mail(f, f"Get the latest {count} emails of the {folder} folder, oldest of them first", folder,
               max_results=count)
    f.add("ooa.datatable/sort", "Sort them by time, earliest first", {"table": "$emails", "column": "received"},
          {"table": "emails"})
    f.add("ooa.excel/create_workbook", "Start the report file",
          {"path": f.ask("report_file", "The report file to create, on your desktop.")})
    f.add("ooa.excel/write_table", "Write sender, subject, CC and number of attachments into the report",
          {"table": "$emails"})
    f.add("ooa.excel/save", "Save the report")
    f.close_book()
    f.mail_disconnect()


# ---------------------------------------------------------------- cloud
@template("csv_link_to_drive", [r"\bdownload a CSV file via a link in email\b", r"\bGoogle Drive\b"],
          handles={"email", "download", "upload", "gdrive"})
def link_to_drive(f, text):
    f.mail_connect()
    _list_mail(f, "Find the newest email with your subject words", "INBOX", max_results=1,
               subject_contains=f.ask("subject_words", "Words in the subject of the email with the link."))

    def per_mail():
        return [
            f.s("ooa.email/get", "Read that email", {"id": "$mail.id"}, {"email": f.local("message", "Dictionary")}),
            f.s("ooa.string/extract_pattern", "Pick the web link ending in .csv out of the email text",
                {"text": "$message.body", "pattern": f.ask("link_pattern", "How the link looks (a search pattern).")},
                {"match": f.local("link")}),
            f.s("ooa.browser/download_url", "Download the CSV file behind that link",
                {"url": "$link", "save_to": f.ask("csv_file", "Where to keep the downloaded file.")}),
            f.s("ooa.google/drive_upload", "Upload the CSV file to Google Drive",
                {"access_token": f.token("Google Drive"), "local_path": "$csv_file",
                 "folder_id": f.ask("drive_folder_id", "ID of the Drive folder (from its web address).")})]

    _each_mail(f, per_mail, "For the email found")
    f.mail_disconnect()


@template("docx_to_pdf_drive", [r"\bconvert\b", r"[\"']?[\w-]+\.docx\b", r"\bpdf\b", r"\bGoogle Drive\b"],
          handles={"convert", "upload", "gdrive"})
def docx_drive(f, text):
    name = re.search(r"[\w-]+\.docx", text, _I).group(0)
    folder = re.search(r"(?:folder ['\"]([\w ]+)['\"]|the (\w+)/ folder)", text, _I)
    folder = (folder.group(1) or folder.group(2)) if folder else "you want"
    f.add("ooa.word/open", f"Open {name}", {"path": f.ask("word_file", f"Full path of {name}."), "read_only": True})
    f.add("ooa.word/save_as", "Save it as a PDF file",
          {"path": f.ask("pdf_file", "PDF file to create."), "format": "pdf"})
    f.add("ooa.word/close", "Close the document")
    f.add("ooa.google/drive_upload", f"Upload the PDF to the {folder} folder in Google Drive",
          {"access_token": f.token("Google Drive"), "local_path": "$pdf_file",
           "folder_id": f.ask("drive_folder_id", f"ID of your Drive folder {folder} (from its web address).")})


@template("backup_folder_emails_to_drive", [r"\bbackup my emails in [\"'](\w+)[\"'] folder\b", r"\beml\b",
                                            r"\bGoogle Drive folder\b"], handles={"email", "gdrive"})
def backup_to_drive(f, text):
    folder = re.search(r"emails in [\"'](\w+)[\"']", text, _I).group(1)
    f.mail_connect()
    _list_mail(f, f"Find every email in the {folder} folder", folder, max_results=0)
    name = re.search(r"Google Drive folder called [\"'](\w+)[\"']", text, _I)
    name = name.group(1) if name else "you want"
    token = f.token("Google Drive")
    drive = f.ask("drive_folder_id", f"ID of your Google Drive folder {name} (from its web address).")
    f.ask("work_folder", "A folder on this computer to hold the files before upload.")
    _each_mail(f, lambda: [
        f.s("ooa.email/save_email_as_eml", "Save this email as an .eml file named with its subject",
            {"id": "$mail.id", "folder": folder, "local_path": "${work_folder}/"}, {"path": f.local("eml_file")}),
        f.s("ooa.google/drive_upload", f"Upload that file to the {name} folder in your Google Drive",
            {"access_token": token, "local_path": "$eml_file", "folder_id": drive})])
    f.mail_disconnect()


@template("excel_to_teams", [r"^read from excel and post message to teams channel\b"], handles={"teams"})
def excel_teams(f, text):
    f.open_book(f.ask("excel_file", "The Excel file to read."), "Open your Excel file", read_only=True)
    f.add("ooa.excel/get_all_cells", "Read the rows of the sheet", out={"table": f.local("rows", "Table")})
    f.close_book()
    f.add("ooa.datatable/to_html", "Turn the rows into a table for the message", {"table": "$rows"},
          {"html": f.local("message_html")})
    f.add("ooa.microsoft365/teams_message", "Post it as a message in your Teams channel",
          {"access_token": f.token("Microsoft 365"), "team_name": f.ask("team_name", "Name of the team."),
           "channel_name": f.ask("channel_name", "Name of the channel."), "message": "$message_html", "html": True})


@template("sharepoint_text_to_csv", [r"\bsingle line of text from share ?point list\b", r"\bsave it as CSV\b"],
          handles={"sharepoint"})
def sharepoint_csv(f, text):
    f.add("ooa.microsoft365/get_list_items", "Get the text column of your SharePoint list",
          {"access_token": f.token("Microsoft 365"), "site": f.ask("site", "Address of the SharePoint site."),
           "list": f.ask("list_name", "Name of the list."),
           "columns": [f.ask("text_column", "Name of the single line of text column.")],
           "use_display_names": True, "max_results": 100000},
          {"table": f.local("items", "Table")})
    f.add("ooa.datatable/delete_column", "Leave out the item number column SharePoint adds",
          {"table": "$items", "column": "id"}, {"table": "items"})
    f.add("ooa.csv/write", "Save the values as a CSV file",
          {"table": "$items", "path": f.ask("csv_file", "CSV file to create.")})


# ---------------------------------------------------------------- websites
@template("password_site_download", [r"\bdownload xlsx file from password protected website\b"],
          handles={"download", "password", "browser"})
def site_download(f, text):
    f.add("ooa.browser/open", "Open the website's sign-in page", {"url": f.ask("login_url", "Sign-in page address.")})
    f.add("ooa.browser/type_text", "Type your user name",
          {"selector": f.ask("user_box", "The user name box (picked in the editor)."),
           "text": f.ask("site_user", "Your user name.")})
    f.add("ooa.browser/type_text", "Type your password and press Enter",
          {"selector": f.ask("password_box", "The password box (picked in the editor)."),
           "text": f.ask("site_password", "Your password.", "Credential"), "press_enter": True})
    f.add("ooa.browser/download", "Click the download link and save the xlsx file into your folder",
          {"selector": f.ask("download_link", "The download link (picked in the editor)."),
           "folder": f.ask("save_folder", "Folder to save the file in.")})
    f.add("ooa.browser/close", "Close the browser")
