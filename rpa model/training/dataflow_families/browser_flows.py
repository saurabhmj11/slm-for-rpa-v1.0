"""Browser flows: a web portal driven step by step with the selectors and addresses the request names.

Teaches: signing in with a saved Windows credential (credential_manager/read_credential with the target the request
names) or with a username input and a Credential input (never a password typed as text), then type_text into the named
selectors, click the sign-in button, wait_for the page the request says shows after login, export / download into the
download folder, wait_for_file on what was downloaded, log out, close the browser and email the downloaded file.
Per-row work opens the browser ONCE, loops over the rows a csv/read or excel/get_all_cells step produced, types the
row's key into the search box (or opens the row's address), waits for the result, reads it with get_text and adds a row
to a results table made before the loop (datatable/from_csv_text with the column names), then writes the results after
the loop; the browser is closed in a finally (or after a per-row try / catch). Forms are filled from rows (type_text per
column, select_option for a dropdown column, click submit, wait for the confirmation, log it), optionally only for the
rows the request filters. Paged tables are scraped with extract_table, a Next click while the Next button exists, merge,
and written to CSV."""
import re

from gen_targeted import pick, style, snake, PEOPLE
from dataflow_families import format_phrases as FP   # OOA_DISJOINT_FORMATS (off: not read)

_PEOPLE = dict(PEOPLE)
_PEOPLE.update({"the logistics team": "Logistics team email address.", "the compliance team": "Compliance team email address."})


def _who(rng, names):
    p = rng.choice(names)
    return p, snake(p.replace("the ", "").replace("my ", "")) + "_email", _PEOPLE.get(p, f"Email address of {p}.")


def fld(col, var="row"):
    return f"${var}." + col if " " not in col else f"${var}['" + col + "']"


def tpl(col, var="row"):
    return "${" + var + "." + col + "}" if " " not in col else "${" + var + "['" + col + "']}"


# ------------------------------------------------------------------------------------------------------------ slots

# portals with a login page: address, user / password / sign-in selectors, what shows after login, the export button,
# the report it gives (file type, file name), the logout link, the saved credential name, who gets it
PORTALS = [
    dict(name="the supplier portal", url="https://portal.acme-supply.com/login", user="#username", pw="#password",
         btn="#loginButton", home="#dashboard", exp="#exportCsv", report="open orders report", ext="csv",
         fname="open_orders.csv", out="a#logout", target="AcmeSupplierPortal", page="https://portal.acme-supply.com/orders/open",
         to=["procurement", "the operations lead", "my manager"], table="table#orders", col="Status", words=["Pending", "Delayed", "Backordered"]),
    dict(name="the bank portal", url="https://netbanking.sunrisebank.in/login", user="input[name='userId']",
         pw="input[name='password']", btn="button[type='submit']", home=".account-summary", exp="#downloadStatement",
         report="account statement", ext="pdf", fname="statement.pdf", out="#signOut", target="SunriseBank",
         page="https://netbanking.sunrisebank.in/accounts/transactions", to=["the finance team", "the accounts team", "my boss"],
         table="table.txn-list", col="Type", words=["Debit", "Credit", "Reversal"]),
    dict(name="the payroll site", url="https://payroll.contoso.in/signin", user="#email", pw="#pwd", btn="#signInBtn",
         home="nav.main-menu", exp="button#exportExcel", report="payroll register", ext="xlsx", fname="payroll_register.xlsx",
         out="#logoutLink", target="ContosoPayroll", page="https://payroll.contoso.in/employees", to=["the payroll team", "the HR team"],
         table="table#employees", col="Department", words=["Sales", "Finance", "Operations"]),
    dict(name="the courier portal", url="https://business.shipfast.co/login", user="#loginId", pw="#loginPassword",
         btn="#btnLogin", home="#shipmentsGrid", exp="a.export-link", report="pending shipments report", ext="csv",
         fname="pending_shipments.csv", out="#logout", target="ShipFastBusiness", page="https://business.shipfast.co/shipments",
         to=["the logistics team", "the operations lead", "the client"], table="#shipmentsGrid table", col="Delivery Status",
         words=["Delayed", "Returned", "In Transit"]),
    dict(name="our CRM", url="https://crm.tailspin.io/login", user="input#user", pw="input#pass", btn="#login",
         home=".crm-home", exp="#exportLeads", report="leads export", ext="csv", fname="leads.csv", out="a.sign-out",
         target="TailspinCRM", page="https://crm.tailspin.io/leads", to=["the sales team", "my boss", "Priya"],
         table="table.leads", col="Stage", words=["New", "Qualified", "Hot"]),
    dict(name="the tax portal", url="https://gst.taxdesk.in/login", user="#userName", pw="#userPassword",
         btn="#signin", home="#welcomeBanner", exp="#downloadLedger", report="cash ledger", ext="xlsx",
         fname="cash_ledger.xlsx", out="#logoutBtn", target="TaxDeskGST", page="https://gst.taxdesk.in/returns/filed",
         to=["the accounts team", "the auditors", "the compliance team"], table="table#returns", col="Return Status",
         words=["Filed", "Pending", "Late"]),
    dict(name="the vendor site", url="https://vendors.globex.net/account/login", user="#vendorId", pw="#vendorPass",
         btn="input[type='submit']", home="#vendorHome", exp="#exportPayments", report="payment advice", ext="pdf",
         fname="payment_advice.pdf", out="#logoutLink", target="GlobexVendor", page="https://vendors.globex.net/invoices",
         to=["the accounts team", "the finance team", "Rahul"], table="table#invoices", col="Payment Status",
         words=["Paid", "On Hold", "Rejected"]),
]
REPORT_PATHS = {"csv": "csv", "xlsx": "xlsx", "pdf": "pdf"}

# per-row lookups on a site: key column, result column, search box, result element, status words (None: free value)
LOOKUPS = [
    dict(site="the courier website", url="https://track.shipfast.co/track", q="https://track.shipfast.co/track?awb=",
         things="shipments", one="shipment", key="Tracking No", res="Delivery Status", search="#trackingNumber",
         result="#statusText", words=["Delivered", "In Transit", "Delayed", "Returned"], file="shipments",
         to=["the logistics team", "the client", "the operations lead"]),
    dict(site="the GST portal", url="https://gst.taxdesk.in/search/taxpayer", q=None, things="vendors", one="vendor",
         key="GSTIN", res="Registration Status", search="input[name='gstin']", result=".gst-status",
         words=["Active", "Cancelled", "Suspended"], file="vendors", to=["the accounts team", "the compliance team", "procurement"]),
    dict(site="the vendor portal", url="https://vendors.globex.net/invoices/search", q="https://vendors.globex.net/invoices/view?no=",
         things="invoices", one="invoice", key="Invoice No", res="Payment Status", search="#invoiceSearch",
         result="td.payment-status", words=["Paid", "Pending", "On Hold"], file="invoices", to=["the finance team", "the accounts team"]),
    dict(site="the PIN code lookup site", url="https://pincode.indiapost-info.in/search", q=None, things="addresses",
         one="address", key="Pincode", res="District", search="#pinInput", result="#districtName", words=None,
         file="addresses", to=["the logistics team", "my manager"]),
    dict(site="the supplier portal", url="https://portal.acme-supply.com/po/search", q="https://portal.acme-supply.com/po/",
         things="purchase orders", one="PO", key="PO Number", res="Order Status", search="#poSearch", result=".order-status",
         words=["Dispatched", "Backordered", "Cancelled"], file="purchase_orders", to=["procurement", "the operations lead"]),
    dict(site="the insurer's site", url="https://policy.securelife.in/check", q=None, things="policies", one="policy",
         key="Policy No", res="Policy Status", search="#policyNumber", result="#policyStatus",
         words=["Active", "Lapsed", "Expired"], file="policies", to=["the HR team", "my manager"]),
    dict(site="the company registry", url="https://registry.mca-lookup.in/company", q="https://registry.mca-lookup.in/company/",
         things="customers", one="customer", key="CIN", res="Company Status", search="#cinInput", result="span.company-status",
         words=["Active", "Struck Off", "Dormant"], file="customers", to=["the compliance team", "the finance team"]),
    dict(site="the vehicle registry", url="https://vahan.transport-info.in/search", q=None, things="vehicles", one="vehicle",
         key="Vehicle No", res="Insurance Valid Till", search="#regNo", result="#insuranceExpiry", words=None,
         file="vehicles", to=["the operations lead", "my manager"]),
    dict(site="the price checker", url="https://shop.vertex-labs.com/search", q="https://shop.vertex-labs.com/item/",
         things="products", one="product", key="SKU", res="Web Price", search="input#q", result="span.price", words=None,
         file="products", to=["the sales team", "my boss"]),
]

# forms filled from rows: page, (column, selector) fields, a dropdown column, submit, confirmation, a status filter
FORMS = [
    dict(things="vendors", one="vendor", url="https://erp.initech.co/vendors/new", fields=[("Vendor Name", "#vendorName"),
         ("GSTIN", "#gstin"), ("Email", "#email"), ("City", "#city")], drop=("Category", "select#category"),
         submit="#saveVendor", ok=".alert-success", fcol="Status", fvals=["New", "Approved"], file="new_vendors", label="Vendor Name"),
    dict(things="leads", one="lead", url="https://crm.tailspin.io/leads/new", fields=[("First Name", "#firstName"),
         ("Last Name", "#lastName"), ("Company", "#company"), ("Phone", "#phone")], drop=("Lead Source", "#leadSource"),
         submit="button[type='submit']", ok="#toastSuccess", fcol="Stage", fvals=["New", "Hot"], file="leads", label="Company"),
    dict(things="expense claims", one="claim", url="https://hr.contoso.in/claims/new", fields=[("Employee ID", "#empId"),
         ("Amount", "#amount"), ("Description", "textarea#desc")], drop=("Category", "#category"), submit="#submitClaim",
         ok=".claim-ref", fcol="Approval", fvals=["Approved", "Pending"], file="claims", label="Employee ID"),
    dict(things="tickets", one="ticket", url="https://helpdesk.globex.net/tickets/new", fields=[("Customer", "#customer"),
         ("Subject", "#subject"), ("Details", "textarea#details")], drop=("Priority", "#priority"), submit="#createTicket",
         ok=".ticket-number", fcol="Priority", fvals=["High", "Critical"], file="tickets", label="Subject"),
    dict(things="new joiners", one="joiner", url="https://hrms.fabrikam.com/employees/add", fields=[("Employee Name", "#name"),
         ("Email", "#email"), ("Joining Date", "#doj"), ("Mobile", "#mobile")], drop=("Department", "#department"),
         submit="#btnSave", ok=".success-message", fcol="Location", fvals=["Pune", "Delhi", "Mumbai"], file="joiners",
         label="Employee Name"),
    dict(things="orders", one="order", url="https://portal.acme-supply.com/orders/create", fields=[("Item Code", "#itemCode"),
         ("Quantity", "#qty"), ("Delivery Date", "#deliveryDate")], drop=("Warehouse", "#warehouse"), submit="#placeOrder",
         ok="#orderConfirmation", fcol="Approved", fvals=["Yes"], file="orders_to_place", label="Item Code"),
]

# tables split over pages: address, table, next button, what the rows are, an optional column to keep one value of.
# spin: None when Next is a link that loads a new page (click then_wait_for page_load); otherwise Next pages in place
# (JavaScript) and spin is the loading indicator shown while the new rows come, waited away with element_gone.
# Never wait for the table itself after Next: it is already visible, so the wait ends at once and the old page is read.
PAGED = [
    dict(things="products", url="https://shop.vertex-labs.com/products?category=laptops", table="table#products",
         nxt="a.next", spin=None, dcol="SKU", fcol="Availability", fvals=["In Stock", "Out of Stock"]),
    dict(things="tenders", url="https://tenders.gov-portal.in/active", table="table.tender-list", nxt="li.next > a",
         spin=None, dcol="Tender ID", fcol="Department", fvals=["Railways", "Health", "Education"]),
    dict(things="job postings", url="https://jobs.tailspin.io/openings", table="#jobsTable", nxt="button[aria-label='Next']",
         spin="div.loading-overlay", dcol="Job ID", fcol="Location", fvals=["Pune", "Bangalore", "Remote"]),
    dict(things="exchange rates", url="https://rates.fabrikam.com/fx/history", table="table.rates", nxt="#nextPage",
         spin="#ratesLoading", dcol="Date", fcol="Currency", fvals=["USD", "EUR", "GBP"]),
    dict(things="customer reviews", url="https://reviews.contoso.in/product/4471", table="table#reviews", nxt="a[rel='next']",
         spin=None, dcol="Review ID", fcol="Rating", fvals=["1", "2", "5"]),
    dict(things="listed companies", url="https://markets.sunrisetraders.in/companies", table="table.companies",
         nxt=".pagination a.next", spin=None, dcol="Symbol", fcol="Sector", fvals=["Banking", "IT", "Pharma"]),
    dict(things="open tickets", url="https://helpdesk.globex.net/tickets?status=open", table="table#ticketList",
         nxt="#btnNext", spin=".spinner", dcol="Ticket ID", fcol="Priority", fvals=["High", "Critical"]),
]
# documents downloaded per row: key column, address of the row's page, the download button
DOCS = [
    dict(things="invoices", key="Invoice No", page="https://vendors.globex.net/invoices/", btn="#downloadPdf", doc="invoice PDF",
         folder="Invoices", file="invoices"),
    dict(things="shipments", key="Tracking No", page="https://business.shipfast.co/shipments/", btn="#downloadPod",
         doc="proof of delivery", folder="Delivery Notes", file="shipments"),
    dict(things="employees", key="Employee ID", page="https://payroll.contoso.in/payslips/", btn="a.payslip-download",
         doc="payslip", folder="Payroll", file="employees"),
    dict(things="purchase orders", key="PO Number", page="https://portal.acme-supply.com/po/", btn="button#printPo",
         doc="PO copy", folder="Purchase Orders", file="purchase_orders"),
    dict(things="policies", key="Policy No", page="https://policy.securelife.in/documents/", btn="#downloadCertificate",
         doc="policy certificate", folder="Contracts", file="policies"),
]
SHEETS = ["Sheet1", "Data", "List", "Master", "Input", "To Check", "Pending", "Week 42"]
OUT_SHEETS = ["Results", "Status", "Lookup", "Checked", "Output"]
DL_FOLDERS = ["Downloads", "Reports", "Portal Exports", "Statements", "Incoming"]
RETRY = [(3, 30000, "30 seconds"), (3, 60000, "a minute"), (5, 10000, "10 seconds"), (2, 120000, "2 minutes")]
# a step retry policy without codes retries only errors marked retryable; BROWSER.NO_DOWNLOAD (the click started no
# download, the usual failure) is not, so a browser/download retry names the codes it retries
DL_CODES = ["BROWSER.NO_DOWNLOAD", "BROWSER.TIMEOUT"]
# words whose one-letter slip is another real word that changes the meaning ("blank form" -> "bank form"): no typos
KEEP_WORDS = {"blank", "where", "there", "these", "every", "never", "after", "close", "closed", "first", "until",
              "unless", "empty", "older", "newer", "since", "spinner", "loading", "rename", "named", "files", "stops"}


def _dl_retry(b, step, n, ms):
    b.retry(step, n, ms)
    step["retry"]["codes"] = list(DL_CODES)
    return step


def _vocab():
    v = set(SHEETS) | set(OUT_SHEETS) | set(DL_FOLDERS) | {"Not found", "Not Found", "Chrome", "Excel", "CSV", "PDF",
                                                           "Priya", "Rahul", "John", "Next"}
    for group in (PORTALS, LOOKUPS, FORMS, PAGED, DOCS):
        for d in group:
            for k, x in d.items():
                if isinstance(x, str) and k not in ("things", "one", "name", "site", "report", "doc", "file"):
                    v.add(x)
                elif isinstance(x, list):
                    for y in x:
                        if isinstance(y, str):
                            v.add(y)
                        elif isinstance(y, tuple):
                            v |= set(y)
                elif isinstance(x, tuple):
                    v |= set(x)
    return {w for w in v if w}


_VOCAB = _vocab()


def sty(core, rng, hing, lits=()):
    """style() with the literals (columns, selectors, addresses, sheets, words) kept exactly as written."""
    words = sorted(_VOCAB | KEEP_WORDS | {x for x in lits if isinstance(x, str) and x}, key=len, reverse=True)
    pat = re.compile(r"(?<![A-Za-z0-9_#.\-])(" + "|".join(re.escape(w) for w in words) + r")(?![A-Za-z0-9_])")
    keep = []

    def rep(m):
        keep.append(m.group(0))
        return f"§{len(keep) - 1}§"
    r = style(pat.sub(rep, core), rng, [pat.sub(rep, h) for h in hing])
    return re.sub(r"§(\d+)§", lambda m: keep[int(m.group(1))], r)


def _open_row_page(b, prefix, key, what):
    """The row's own page: the address the request gives plus the row's key (made safe for an address with uriEncode),
    built first, then opened."""
    b.local("page_url", "String")
    expr = f"concat('{prefix}', uriEncode({fld(key)}))"
    return [b.s("core/set", f"Build the address of {what}", {"variable": "page_url", "value": {"expr": expr}}),
            b.s("ooa.browser/navigate", f"Open {what}", {"url": "$page_url"})]


def _mail(b, to, subject, attach=None, body=None, desc=None):
    a = {"to": to, "subject": subject}
    if attach:
        a["attachments"] = attach
    if body:
        a["body"] = body
    return b.s("ooa.email/send", desc or "Send the email", a)


# ------------------------------------------------------------------------------------------------------ building blocks

def read_rows(b, rng, things, file, kind=None, var="rows"):
    """Read the rows to work through: csv/read, or excel/open + get_all_cells(sheet) + close."""
    kind = kind or rng.choice(["csv", "xlsx", "xlsx"])
    if kind == "csv":
        p = b.inp(file + "_csv", f"The {things} CSV file.", ext="csv")
        steps = [b.s("ooa.csv/read", f"Read the {things} CSV", {"path": p, "header": True}, {"table": var})]
        said = pick(rng, [f"the {things} CSV", f"{file}.csv", f"the {things} csv file"])
        return steps, said, f"{things} wali csv"
    sheet = rng.choice(SHEETS)
    p = b.inp(file + "_workbook", f"The {things} Excel workbook.", ext="xlsx")
    steps = [b.s("ooa.excel/open", f"Open the {things} workbook", {"path": p, "read_only": True}),
             b.s("ooa.excel/get_all_cells", f"Read the {sheet} sheet", {"sheet": sheet, "header": True}, {"table": var}),
             b.s("ooa.excel/close", "Close the workbook", {"save": False})]
    said = pick(rng, [f"the {sheet} sheet of the {things} workbook", f"the {things} Excel file (sheet {sheet})",
                      f"sheet {sheet} in the {things} xlsx"])
    return steps, said, f"{things} wali excel ki {sheet} sheet"


def login(b, rng, P, via=None, url=None, dl_folder=None, dl_name=None):
    """Sign in. via 'cred': a saved Windows credential named in the request; 'inputs': username + Credential inputs.
    dl_folder / dl_name: the folder input (and its name as said) the browser saves downloads into."""
    via = via or rng.choice(["cred", "cred", "inputs"])
    steps = []
    if via == "cred":
        steps.append(b.s("ooa.credential_manager/read_credential", f"Read the saved {P['target']} login",
                         {"target": P["target"]}, {"username": "portal_user", "password": "portal_password"}))
        u, pw = "$portal_user", "$portal_password"
        said = pick(rng, [f"use the saved Windows credential '{P['target']}'", f"take the login from Credential Manager ({P['target']})",
                          f"get the username and password from the stored credential {P['target']}"])
        hs = f"Credential Manager se {P['target']} wala login lo"
    else:
        u = b.inp("portal_username", f"Username for {P['name']}.")
        pw = b.inp("portal_password", f"Password for {P['name']}.", "Credential")
        said = pick(rng, ["the username and password are inputs", "ask for the username and password as inputs",
                          "take the login as inputs (password as a credential)"])
        hs = "username aur password input me lo"
    oa = {"url": url or P["url"]}
    chrome = rng.random() < 0.25
    if chrome:
        oa["browser"] = "chrome"
    ds = hds = ""
    if dl_folder:
        oa["download_folder"] = dl_folder
        ds = pick(rng, [f" with downloads saved to the {dl_name} folder", f" (browser downloads go to the {dl_name} folder)"])
        hds = f" (downloads {dl_name} folder me)"
    steps.append(b.s("ooa.browser/open", f"Open the {P['name']} login page", oa))
    steps.append(b.s("ooa.browser/type_text", "Type the username", {"selector": P["user"], "text": u}))
    steps.append(b.s("ooa.browser/type_text", "Type the password", {"selector": P["pw"], "text": pw}))
    steps.append(b.s("ooa.browser/click", "Click sign in", {"selector": P["btn"], "then_wait_for": "page_load"}))
    wt = b.s("ooa.browser/wait_for", "Wait until the login has worked", {"selector": P["home"], "state": "visible",
                                                                        "timeout_ms": rng.choice([30000, 60000])})
    steps.append(wt)
    phr = pick(rng, [f"open {url or P['url']}{' in Chrome' if chrome else ''}{ds}, {said}, type them into {P['user']} and "
                     f"{P['pw']}, click {P['btn']} and wait for {P['home']} to show",
                     f"log in to {url or P['url']}{' (Chrome)' if chrome else ''}{ds} - {said}; username goes in {P['user']}, "
                     f"password in {P['pw']}, then click {P['btn']} and wait till {P['home']} appears"])
    hphr = f"{url or P['url']}{hds} kholo, {hs}, {P['user']} aur {P['pw']} me daalo, {P['btn']} dabao aur {P['home']} ka wait karo"
    return steps, phr, hphr, wt


def write_results(b, rng, var, things, cols_said, kind=None):
    """Write a table: a new workbook (create_workbook + write_table + close save) or csv/write. -> steps, path, phrase."""
    kind = kind or rng.choice(["xlsx", "xlsx", "csv"])
    if kind == "csv":
        p = b.inp("results_csv", "Where to save the results CSV.", ext="csv")
        st = [b.s("ooa.csv/write", "Write the results CSV", {"table": "$" + var, "path": p, "header": True})]
        if FP.on():
            return (st, p) + FP.csv_write(rng, f"the results{cols_said}")
        return st, p, \
            pick(rng, [f"save the results{cols_said} as a CSV", f"write them{cols_said} to a csv file"]), "csv me save karo"
    sh = rng.choice(OUT_SHEETS)
    p = b.inp("results_workbook", "Where to save the results workbook.", ext="xlsx")
    steps = [b.s("ooa.excel/create_workbook", "Create the results workbook", {"path": p, "overwrite": True, "sheet": sh}),
             b.s("ooa.excel/write_table", f"Write the results to the {sh} sheet", {"table": "$" + var, "sheet": sh}),
             b.s("ooa.excel/close", "Save and close the workbook", {"save": True})]
    return steps, p, pick(rng, [f"write the results{cols_said} to a new Excel file, sheet {sh}",
                                f"save the results{cols_said} in a new workbook on a sheet called {sh}"]), f"nayi excel ki {sh} sheet me likho"


# ------------------------------------------------------------------------------------------ 1. login, export, email

def f_login_export_email(B, rng):
    b = B()
    P = rng.choice(PORTALS)
    who, var, desc = _who(rng, P["to"])
    to = b.inp(var, desc)
    folder = rng.choice(DL_FOLDERS)
    fv = b.inp(snake(folder) + "_folder", f"Folder to save the report in ({folder}).")
    mode = rng.choice(["download", "download", "click"])
    # click mode: the browser itself saves the file, so it must be told where (download_folder on browser/open)
    steps, lphr, hphr, _ = login(b, rng, P, dl_folder=fv if mode == "click" else None, dl_name=folder)
    nav = rng.random() < 0.5
    if nav:
        steps.append(b.s("ooa.browser/navigate", "Go to the report page", {"url": P["page"]}))
    retry = rng.choice([None, None] + RETRY)
    ready = mode == "click" or rng.random() < 0.6     # handle "the file never arrives"
    subj = f"{P['report'].capitalize()} from {P['name'].replace('the ', '').replace('our ', '')}"
    mail = _mail(b, to, subj, ["$report_file"], f"Attached is the latest {P['report']}.", f"Email the {P['report']} to {who}")
    fail = _mail(b, to, f"{P['report'].capitalize()} not downloaded",
                 body=f"The {P['report']} did not arrive in the {folder} folder.", desc="Say the download failed")
    flag = None
    if mode == "download":
        # browser/download fails (BROWSER.NO_DOWNLOAD / timeout) when nothing comes: a try catches that
        dl = b.s("ooa.browser/download", f"Click {P['exp']} and save the {P['report']}", {"selector": P["exp"], "folder": fv},
                 {"path": "report_file"}, ext=P["ext"])
        if retry:
            _dl_retry(b, dl, retry[0], retry[1])
        if ready:
            flag = b.local("downloaded", "Boolean")
            steps.append(b.s("core/set", "Not downloaded yet", {"variable": flag, "value": False}))
            steps.append(b.try_([dl, b.s("core/set", "Remember the download worked", {"variable": flag, "value": True})],
                                [b.log(f"The {P['report']} did not download: ${{error_message}}", "Log the failure", "error")],
                                f"Download the {P['report']}"))
        else:
            steps.append(dl)
    else:
        # the browser saves under the site's name (a second copy may become name (1).ext) and an old copy from an
        # earlier run would end the wait at once: delete old copies first, then wait for name*.ext (newest wins)
        stem, _, ext_ = P["fname"].rpartition(".")
        glob = f"{stem}*.{ext_}"
        steps.append(b.s("ooa.file/delete", f"Delete old {glob} copies", {"path": fv, "pattern": glob}))
        ck = b.s("ooa.browser/click", f"Click {P['exp']}", {"selector": P["exp"]})
        path = "${" + fv[1:] + "}\\" + glob
        if retry:
            # the click AND the wait are retried together: a missing file is what fails
            n = retry[0]
            wf = b.s("ooa.file/wait_for_file", f"Wait for a new {glob} to arrive", {"path": path, "timeout_seconds": 120},
                     {"path": "report_file"}, ext=P["ext"])
            flag = b.local("downloaded", "Boolean")
            b.local("attempt", "Number")
            dsec = retry[1] // 1000
            delay = (b.s("core/delay", f"Wait {retry[2]}", {"seconds": dsec // 60, "unit": "minutes"}) if dsec >= 120 else
                     b.s("core/delay", f"Wait {retry[2]}", {"seconds": dsec}))
            tr = b.try_([ck, wf, b.s("core/set", "Remember the file arrived", {"variable": flag, "value": True}),
                         b.s("core/break", "Got the file, stop retrying", {})],
                        [b.log("Attempt ${attempt} of " + str(n) + " failed: ${error_message}", "Log the failed attempt", "warning"),
                         b.if_(f"$attempt < {n}", [delay], "Wait unless this was the last attempt")], "Export and wait for the file")
            steps.append(b.s("core/set", "Not downloaded yet", {"variable": flag, "value": False}))
            steps.append({"id": "", "action": "core/loop", "description": f"Up to {n} attempts",
                          "args": {"iterator": "times", "count": n, "start": 1, "index": "attempt"}, "children": [tr]})
        else:
            steps.append(ck)
            steps.append(b.s("ooa.file/wait_for_file", f"Wait for a new {glob} to arrive",
                             {"path": path, "timeout_seconds": 120, "fail_on_timeout": False},
                             {"path": "report_file", "found": "file_ready"}, ext=P["ext"]))
            flag = "file_ready"
    steps.append(b.s("ooa.browser/click", "Log out", {"selector": P["out"]}))
    steps.append(b.s("ooa.browser/close", "Close the browser", {}))
    if ready:
        # a catch already logged the error (with its message) when the failure came from a try
        els = [fail] if flag == "downloaded" else [b.log(f"The {P['report']} did not arrive", "Log the failure", "error"), fail]
        steps.append(b.if_("$" + flag, [mail], "If the file arrived", els))
    else:
        steps.append(mail)
    navs = f", go to {P['page']}" if nav else ""
    if mode == "download":
        exs = pick(rng, [f"click {P['exp']} to download the {P['report']} into the {folder} folder",
                         f"download the {P['report']} with the {P['exp']} button into {folder}"])
        rts = f" (if that fails, retry up to {retry[0]} times, {retry[2]} apart)" if retry else ""
        hex_ = f"{P['exp']} se {P['report']} {folder} folder me download karo"
    else:
        exs = pick(rng, [f"first delete any old {glob} files from the {folder} folder, then click {P['exp']} and wait for "
                         f"a new {glob} to show up there (newest one wins)",
                         f"delete the old {glob} copies in {folder}, press the {P['exp']} button, then wait until a fresh "
                         f"{glob} lands in {folder}"])
        rts = (f" (if the file does not come, click and wait again, up to {retry[0]} tries, {retry[2]} apart)"
               if retry else "")
        hex_ = (f"pehle {folder} folder se purani {glob} files delete karo, phir {P['exp']} dabao aur nayi {glob} ke "
                f"aane ka wait karo")
    hrts = f" (na aaye to {retry[0]} baar tak dobara try karo, har baar {retry[2]} ruk ke)" if retry else ""
    outs = pick(rng, [f"log out with {P['out']}, close the browser", f"sign out ({P['out']}) and close the browser"])
    ms = pick(rng, [f"email the file to {who} as an attachment", f"send the {P['report']} to {who}", f"mail it to {who}"])
    hms = f"file {who} ko email kar do"
    if ready:
        ms += pick(rng, [f" - if the file never arrives, log an error and email {who} that it failed instead",
                         f"; if it did not download, log an error and tell {who} by email"])
        hms += f"; file na aaye to error log karke {who} ko email karo ki download fail hua"
    core = pick(rng, [f"{lphr}{navs}, {exs}{rts}, {outs} and {ms}",
                      f"{lphr}{navs}; then {exs}{rts}; {outs}; finally {ms}"])
    hing = [f"{hphr}{navs}, {hex_}{hrts}, {P['out']} se logout karke browser band karo aur {hms}"]
    return sty(core, rng, hing, [folder, P["fname"]] + ([glob] if mode == "click" else [])), b.flow(f"Download the {P['report']} and email it", steps)


# ----------------------------------------------------------------------------------- 2. look up every row on a site

def _lookup_body(b, rng, L, mode, found_mode, results_var="results", add=True):
    """Steps for one row: search (or open the row's page), wait, read the result. Returns (steps, phrase, wait step).
    Search mode reloads the search page first, so the previous row's result is gone before this row's is awaited."""
    body = []
    if mode == "navigate":
        body += _open_row_page(b, L["q"], L["key"], f"the {L['one']}'s page")
        ph = f"open {L['q']}<{L['key']}>"
    else:
        body.append(b.s("ooa.browser/navigate", "Reload the search page", {"url": L["url"]}))
        body.append(b.s("ooa.browser/type_text", f"Search for the {L['key']}", {"selector": L["search"], "text": fld(L["key"]),
                                                                              "press_enter": True}))
        ph = pick(rng, [f"go back to {L['url']}, type the {L['key']} into {L['search']} and press Enter",
                        f"reload {L['url']} (so the old result is gone), put the {L['key']} in the search box {L['search']} "
                        f"and hit enter"])
    wt = b.s("ooa.browser/wait_for", "Wait for the result", {"selector": L["result"], "state": "visible", "timeout_ms": 20000})
    if found_mode:
        body.append(b.s("ooa.browser/get_text", "Read the result", {"selector": L["result"], "if_not_found": "continue",
                                                                    "timeout_ms": 15000}, {"text": "result_text", "found": "found"}))
        ph += f", read {L['result']}"
    else:
        body.append(wt)
        body.append(b.s("ooa.browser/get_text", "Read the result", {"selector": L["result"]}, {"text": "result_text"}))
        ph += pick(rng, [f", wait for {L['result']} and read it", f", wait till {L['result']} shows and take its text"])
    return body, ph, wt


def f_per_row_lookup(B, rng):
    b = B()
    L = rng.choice(LOOKUPS)
    rs, src, hsrc = read_rows(b, rng, L["things"], L["file"])
    steps = list(rs)
    steps.append(b.s("ooa.datatable/from_csv_text", "Start an empty results table",
                     {"text": f"{L['key']},{L['res']}", "header": True}, {"table": "results"}))
    mode = "navigate" if L["q"] and rng.random() < 0.4 else "search"
    home = L["url"] if mode == "search" else "/".join(L["url"].split("/")[:3])
    steps.append(b.s("ooa.browser/open", f"Open {L['site']}", {"url": home}))
    found_mode = rng.random() < 0.35
    body, ph, _ = _lookup_body(b, rng, L, mode, found_mode)
    if found_mode:
        body.append(b.if_("$found", [b.s("ooa.datatable/add_row", "Add the result", {"table": "$results", "values": {
            L["key"]: fld(L["key"]), L["res"]: "$result_text"}}, {"table": "results"})], "If the result showed",
            [b.s("ooa.datatable/add_row", "Add 'Not found'", {"table": "$results", "values": {
                L["key"]: fld(L["key"]), L["res"]: "Not found"}}, {"table": "results"})]))
        ph += f" and add the {L['key']} with it to the results (write Not found when nothing shows)"
    else:
        body.append(b.s("ooa.datatable/add_row", "Add the row to the results", {"table": "$results", "values": {
            L["key"]: fld(L["key"]), L["res"]: "$result_text"}}, {"table": "results"}))
        ph += f", then add the {L['key']} and the text as {L['res']} to a results table"
    guard = rng.choice(["finally", "per_row", "per_row", "none"])
    close = b.s("ooa.browser/close", "Close the browser", {})
    if guard == "per_row":
        body = [b.try_(body, [b.log(f"Could not look up {tpl(L['key'])}: ${{error_message}}", "Log the failure", "warning")],
                       f"Look up this {L['one']}")]
    lp = b.loop("$rows", "row", body, f"For each {L['one']}", "Dictionary", "table_rows")
    if guard == "finally":
        tr = b.try_([lp], [b.log("Lookup stopped: ${error_message}", "Log the error", "error")], "Look up every row")
        tr["finally"] = [close]
        steps.append(tr)
    else:
        steps += [lp, close]
    ws, wpath, wph, hw = write_results(b, rng, "results", L["things"], f" ({L['key']}, {L['res']})")
    steps += ws
    mailed = rng.random() < 0.35
    if mailed:
        who, var, desc = _who(rng, L["to"])
        steps.append(_mail(b, b.inp(var, desc), f"{L['res']} lookup results", [wpath], "Results attached.", f"Email the results to {who}"))
    gs = {"finally": ", and make sure the browser is closed even if something fails",
          "per_row": f"; if one {L['one']} fails, log a warning and carry on",
          "none": ""}[guard]
    ms = f" and email it to {who}" if mailed else ""
    cs = "" if guard == "finally" else ", close the browser"
    core = pick(rng, [f"for every {L['one']} in {src}, look it up: open {home} only once, then for each one {ph}{gs}{cs}, "
                      f"then {wph}{ms}",
                      f"read {src}, open {home} once, and for each row {ph}{gs}{cs}; {wph}{ms}"])
    hstep = (f"har row ke liye {L['q']}<{L['key']}> kholo" if mode == "navigate" else
             f"har row ke liye {L['url']} dobara kholo, {L['key']} {L['search']} me daal ke enter dabao")
    hf = " (kuch na dikhe to Not found likho)" if found_mode else ""
    hg = {"finally": ", kuch fail ho tab bhi browser zaroor band karo",
          "per_row": f", koi {L['one']} fail ho to warning log karke aage badho", "none": ""}[guard]
    hm = f" aur {who} ko email karo" if mailed else ""
    hing = [f"{hsrc} padho, {home} ek baar kholo, {hstep}, "
            f"{L['result']} se {L['res']} lo aur results table me add karo{hf}{hg}, phir browser band karke {hw}{hm}"]
    return sty(core, rng, hing, [L["key"], L["res"]]), b.flow(f"Look up {L['res']} for each {L['one']}", steps)


# ------------------------------------------------------------------- 3. check every row, alert on the bad ones

def f_status_check_alert(B, rng):
    b = B()
    L = rng.choice([x for x in LOOKUPS if x["words"]])
    word = rng.choice(L["words"])
    rs, src, hsrc = read_rows(b, rng, L["things"], L["file"])
    steps = list(rs)
    steps.append(b.s("ooa.datatable/from_csv_text", f"Start an empty table for the {word} ones",
                     {"text": f"{L['key']},{L['res']}", "header": True}, {"table": "flagged"}))
    mode = "navigate" if L["q"] and rng.random() < 0.4 else "search"
    home = L["url"] if mode == "search" else "/".join(L["url"].split("/")[:3])
    steps.append(b.s("ooa.browser/open", f"Open {L['site']}", {"url": home}))
    body, ph, wt = _lookup_body(b, rng, L, mode, False)
    cond = rng.choice([{"condition": "ooa.string/contains", "args": {"text": "$result_text", "find": word, "ignore_case": True}},
                       f"contains(lower($result_text), '{word.lower()}')"])
    body.append(b.if_(cond, [b.s("ooa.datatable/add_row", f"Keep this {L['one']}", {"table": "$flagged", "values": {
        L["key"]: fld(L["key"]), L["res"]: "$result_text"}}, {"table": "flagged"})], f"If it says {word}"))
    retry = rng.random() < 0.4
    if retry:
        n, ms_, said = rng.choice(RETRY)
        b.retry(wt, n, ms_)
    body = [b.try_(body, [b.log(f"{tpl(L['key'])} failed: ${{error_message}}", "Log the failure", "warning")], "Check this row")]
    steps.append(b.loop("$rows", "row", body, f"For each {L['one']}", "Dictionary", "table_rows"))
    steps.append(b.s("ooa.browser/close", "Close the browser", {}))
    who, var, desc = _who(rng, L["to"])
    to = b.inp(var, desc)
    out = b.inp("flagged_csv", f"Where to save the {word} list.", ext="csv")
    yes = [b.s("ooa.csv/write", f"Write the {word} list", {"table": "$flagged", "path": out, "header": True}),
           _mail(b, to, f"{L['things'].capitalize()} that are {word}", [out], f"These {L['things']} show {word}.", f"Email {who}")]
    no = [b.log(f"No {L['things']} are {word}", "Log that all is fine")]
    steps.append(b.if_({"condition": "ooa.datatable/is_empty", "args": {"table": "$flagged"}}, no, "If none were flagged", yes))
    rs_ = f" (retry the wait up to {n} times, {said} apart)" if retry else ""
    core = pick(rng, [f"check every {L['one']} in {src}: open {home} once, then for each one {ph}{rs_}. If the {L['res']} says "
                      f"{word}, add it to a list. Skip a row that errors (log a warning). Close the browser, then if the list has any "
                      f"rows save it as a CSV and email it to {who}; otherwise just log that none are {word}",
                      f"read {src}, open {home} one time and for each {L['key']}: {ph}{rs_}; collect the ones whose "
                      f"{L['res']} contains {word}; if a row errors, log a warning and skip it; close the browser; only if "
                      f"something was collected, write a CSV and mail it to {who}"])
    hstep = (f"{L['q']}<{L['key']}> kholo" if mode == "navigate" else
             f"{L['url']} dobara kholo, {L['key']} {L['search']} me daal ke enter dabao")
    hr = f", result na aaye to wait {n} baar tak retry karo, {said} ruk ke" if retry else ""
    hing = [f"{hsrc} padho, {home} ek baar kholo, har {L['key']} ko check karo ({hstep}, {L['result']} padho{hr}), jo {word} "
            f"hai unki list banao; koi row error de to warning log karke skip karo; browser band karo aur agar list khali "
            f"nahi hai to csv bana ke {who} ko bhejo, warna log likh do"]
    return sty(core, rng, hing, [L["key"], L["res"], word]), b.flow(f"Find {word} {L['things']}", steps)


# ------------------------------------------------------------------------------------------- 4. fill a form per row

def f_form_fill_from_rows(B, rng):
    b = B()
    F = rng.choice(FORMS)
    rs, src, hsrc = read_rows(b, rng, F["things"], F["file"])
    steps = list(rs)
    flt = rng.random() < 0.45
    over = "$rows"
    fv = None
    if flt:
        fv = rng.choice(F["fvals"])
        how = rng.choice(["filter", "filter", "if"])
        if how == "filter":
            steps.append(b.s("ooa.datatable/filter", f"Keep rows where {F['fcol']} is {fv}",
                             {"table": "$rows", "column": F["fcol"], "operator": "eq", "value": fv}, {"table": "todo"}))
            over = "$todo"
    else:
        how = None
    nf = rng.randint(2, len(F["fields"]))
    fields = F["fields"][:nf]
    P = next((p for p in PORTALS if F["url"].split("/")[2] in p["url"]), None)
    login_ = P is not None and rng.random() < 0.6
    if login_:
        ls, lphr, hphr, _ = login(b, rng, P)
        steps += ls
    else:
        steps.append(b.s("ooa.browser/open", "Open the form", {"url": F["url"]}))
    body = [b.s("ooa.browser/navigate", "Open a blank form", {"url": F["url"]})]
    for col, sel in fields:
        body.append(b.s("ooa.browser/type_text", f"Type the {col}", {"selector": sel, "text": fld(col)}))
    drop = rng.random() < 0.5
    if drop:
        body.append(b.s("ooa.browser/select_option", f"Pick the {F['drop'][0]}", {"selector": F["drop"][1], "option": fld(F["drop"][0])}))
    body.append(b.s("ooa.browser/click", "Submit the form", {"selector": F["submit"], "then_wait_for": "element_visible",
                                                           "wait_selector": F["ok"]}))
    conf = rng.random() < 0.5
    if conf:
        body.append(b.s("ooa.browser/get_text", "Read the confirmation", {"selector": F["ok"]}, {"text": "confirmation"}))
        body.append(b.log(f"Saved {tpl(F['label'])}: ${{confirmation}}", "Log the confirmation"))
    else:
        body.append(b.log(f"Submitted {tpl(F['label'])}", "Log the row"))
    guard = rng.random() < 0.6
    if guard:
        body = [b.try_(body, [b.log(f"Could not submit {tpl(F['label'])}: ${{error_message}}", "Log the failure", "error")],
                       f"Fill this {F['one']}")]
    if how == "if":
        body = [b.if_(f"{fld(F['fcol'])} == '{fv}'", body, f"Only when {F['fcol']} is {fv}")]
    steps.append(b.loop(over, "row", body, f"For each {F['one']}", "Dictionary", "table_rows"))
    steps.append(b.s("ooa.browser/close", "Close the browser", {}))
    fs = ", ".join(f"{c} into {s}" for c, s in fields)
    ds = f", choose the {F['drop'][0]} in the {F['drop'][1]} dropdown" if drop else ""
    cs = f", wait for {F['ok']} and log what it says" if conf else f", wait for {F['ok']} and log the {F['label']}"
    gs = "; if a row fails, log the error and go on with the next one" if guard else ""
    fl = f" (only the rows where {F['fcol']} is {fv})" if flt else ""
    lg = f"{lphr}, then " if login_ else f"open {F['url']} once, then "
    core = pick(rng, [f"enter the {F['things']} from {src}{fl} into the web form: {lg}for each row open a blank form at "
                      f"{F['url']}, type {fs}{ds}, click {F['submit']}{cs}{gs}. Close the browser at the end",
                      f"read {src}; {lg}fill the form at {F['url']} once per {F['one']}{fl}: reopen {F['url']} for every "
                      f"row so the form is empty, type {fs}{ds} and press {F['submit']}{cs}{gs}; close the browser when done"])
    hl = f"pehle {hphr}, phir " if login_ else f"{F['url']} ek baar kholo, phir "
    hfl = f" (sirf jin rows me {F['fcol']} {fv} hai)" if flt else ""
    hfs = ", ".join(f"{c} ko {s} me" for c, s in fields)
    hds = f", {F['drop'][1]} dropdown me {F['drop'][0]} chuno" if drop else ""
    hcs = (f", {F['ok']} ka wait karke uska text log karo" if conf else f", {F['ok']} ka wait karke {F['label']} log karo")
    hgs = "; koi row fail ho to error log karke agli row pe jao" if guard else ""
    hing = [f"{hsrc} padho{hfl}, {hl}har row ke liye {F['url']} naya khol ke form bharo ({hfs} likho){hds}, {F['submit']} "
            f"dabao{hcs}{hgs}, aakhir me browser band karo"]
    return sty(core, rng, hing, [F["fcol"], fv, F["label"]] + [c for c, _ in fields]), b.flow(f"Enter {F['things']} on the web form", steps)


# ------------------------------------------------------------------------------------- 5. scrape a paged web table

def f_scrape_paginate(B, rng):
    b = B()
    T = rng.choice(PAGED)
    n = rng.randint(2, 10)
    oa = {"url": T["url"]}
    steps = [b.s("ooa.browser/open", f"Open the {T['things']} page", oa),
             b.s("ooa.browser/wait_for", "Wait for the table", {"selector": T["table"], "state": "visible", "timeout_ms": 30000}),
             b.s("ooa.browser/extract_table", "Read page 1", {"selector": T["table"]}, {"table": "all_rows"})]
    if T["spin"]:
        nxt = b.s("ooa.browser/click", "Go to the next page", {"selector": T["nxt"], "then_wait_for": "element_gone",
                                                               "wait_selector": T["spin"]})
    else:
        nxt = b.s("ooa.browser/click", "Go to the next page", {"selector": T["nxt"], "then_wait_for": "page_load"})
    page = [b.s("ooa.browser/extract_table", "Read this page", {"selector": T["table"]}, {"table": "page_rows"}),
            b.s("ooa.datatable/merge", "Add its rows to the rest", {"tables": ["$all_rows", "$page_rows"]}, {"table": "all_rows"})]
    stop = rng.random() < 0.6
    b.local("page", "Number")
    if stop:
        body = [b.if_({"condition": "ooa.browser/element_exists", "args": {"selector": T["nxt"]}}, [nxt] + page,
                      "If there is a next page", [b.s("core/break", "No more pages", {})])]
    else:
        body = [nxt] + page
    steps.append({"id": "", "action": "core/loop", "description": f"Up to {n - 1} more pages",
                  "args": {"iterator": "times", "count": n - 1, "index": "page"}, "children": body})
    src = "all_rows"
    extra, hx = [], []
    if rng.random() < 0.4:
        steps.append(b.s("ooa.datatable/remove_duplicates", f"Drop repeated {T['dcol']}s",
                         {"table": "$" + src, "columns": [T["dcol"]]}, {"table": "unique_rows"}))
        src = "unique_rows"
        extra.append(f"remove duplicates by {T['dcol']}")
    fv = None
    hextra = [f"{T['dcol']} ke duplicates hatao"] if extra else []
    if rng.random() < 0.4:
        fv = rng.choice(T["fvals"])
        hextra.append(f"sirf {T['fcol']} {fv} wali rows rakho")
        steps.append(b.s("ooa.datatable/filter", f"Keep {fv} rows", {"table": "$" + src, "column": T["fcol"], "operator": "eq",
                                                                    "value": fv}, {"table": "kept_rows"}))
        src = "kept_rows"
        extra.append(f"keep only the rows where {T['fcol']} is {fv}")
    steps.append(b.s("ooa.browser/close", "Close the browser", {}))
    out = b.inp("output_csv", f"Where to save the {T['things']} CSV.", ext="csv")
    # the request says only "as a CSV" / "write a csv": with OOA_DISJOINT_FORMATS that is csv/write (the draw is kept)
    if rng.random() < 0.5 or FP.on():
        steps.append(b.s("ooa.csv/write", "Write the CSV", {"table": "$" + src, "path": out, "header": True}))
    else:
        steps.append(b.s("ooa.datatable/write_to_file", "Write the CSV", {"table": "$" + src, "path": out, "format": "csv"}))
    cnt = rng.random() < 0.5
    if cnt:
        steps.append(b.s("ooa.datatable/row_count", "Count the rows", {"table": "$" + src}, {"count": "row_count"}))
        steps.append(b.log(f"Saved ${{row_count}} {T['things']}", "Log how many rows were saved"))
    xs = (", " + " and ".join(extra)) if extra else ""
    hxs = (", " + " aur ".join(hextra)) if hextra else ""
    ss = f" (stop early when {T['nxt']} is gone)" if stop else ""
    hss = f"; {T['nxt']} na dikhe to wahin ruk jao" if stop else ""
    cs = " and log how many rows were saved" if cnt else ""
    hcs = " aur kitni rows save hui wo log karo" if cnt else ""
    if T["spin"]:
        ws = pick(rng, [f"wait for the loading spinner {T['spin']} to go away", f"wait till {T['spin']} disappears"])
        wn = f"it pages in place, so after each click wait for {T['spin']} to go away"
        hws = f"har click ke baad {T['spin']} ke hatne ka wait karo"
    else:
        ws = pick(rng, ["wait for the new page to load", "let the next page load"])
        wn = "it opens a new page, so wait for it to load after each click"
        hws = "har click ke baad naya page load hone do"
    core = pick(rng, [f"open {T['url']}, wait for {T['table']}, read the table, then click {T['nxt']}, {ws} and read the next "
                      f"page, up to {n} pages in all{ss}; merge all the pages into one table{xs}, close the browser and save it "
                      f"as a CSV{cs}",
                      f"scrape the {T['things']} from {T['url']} across {n} pages (table: {T['table']}; next button: {T['nxt']}; "
                      f"{wn}){ss}, combine them{xs}, close the browser, write a csv{cs}"])
    hing = [f"{T['url']} kholo, {T['table']} wali table padho, {T['nxt']} daba ke {n} pages tak sab padho ({hws}{hss}), sab ek "
            f"table me jodo{hxs}, browser band karo aur csv me save karo{hcs}"]
    return sty(core, rng, hing, [T["dcol"], T["fcol"], fv, str(n), T["spin"]]), b.flow(f"Scrape {T['things']} across pages", steps)


# --------------------------------------------------------------------- 6. log in, read a web table, report it

def f_login_scrape_report(B, rng):
    b = B()
    P = rng.choice(PORTALS)
    who, var, desc = _who(rng, P["to"])
    steps, lphr, hphr, _ = login(b, rng, P)
    steps.append(b.s("ooa.browser/navigate", "Go to the list page", {"url": P["page"]}))
    steps.append(b.s("ooa.browser/wait_for", "Wait for the table", {"selector": P["table"], "state": "visible", "timeout_ms": 30000}))
    steps.append(b.s("ooa.browser/extract_table", "Read the table", {"selector": P["table"]}, {"table": "web_rows"}))
    w = rng.choice(P["words"])
    steps.append(b.s("ooa.datatable/filter", f"Keep rows where {P['col']} is {w}",
                     {"table": "$web_rows", "column": P["col"], "operator": "eq", "value": w}, {"table": "matches", "count": "match_count"}))
    steps.append(b.s("ooa.browser/click", "Log out", {"selector": P["out"]}))
    steps.append(b.s("ooa.browser/close", "Close the browser", {}))
    to = b.inp(var, desc)
    kind = rng.choice(["xlsx", "csv"])
    ws, wpath, wph, hw = write_results(b, rng, "matches", P["page"], "", kind)
    yes = ws + [_mail(b, to, f"{w} rows: ${{match_count}}", [wpath], f"{'${match_count}'} rows have {P['col']} = {w}.",
                      f"Email {who}")]
    no = [b.log(f"No rows with {P['col']} {w}", "Log that nothing matched")]
    cond = rng.choice(["$match_count > 0", {"condition": "ooa.number/compare", "args": {"value": "$match_count",
                                                                                         "operator": "greater", "other": 0}}])
    steps.append(b.if_(cond, yes, "If any rows matched", no))
    core = pick(rng, [f"{lphr}, then go to {P['page']}, wait for {P['table']} and read that table; keep only the rows where "
                      f"{P['col']} is {w}; log out ({P['out']}) and close the browser. If any rows are left, {wph} and email it to "
                      f"{who} with the count in the subject, otherwise just log that none matched",
                      f"{lphr}; open {P['page']}, read the table at {P['table']}, filter {P['col']} = {w}, sign out with {P['out']}, "
                      f"close the browser; only if there are matches {wph} and mail it to {who}"])
    hing = [f"{hphr}, phir {P['page']} pe {P['table']} wali table padho, sirf {P['col']} {w} wali rows rakho, {P['out']} se logout "
            f"karo, browser band karo; agar rows hain to {hw} aur {who} ko bhejo, warna log likho"]
    return sty(core, rng, hing, [P["col"], w]), b.flow(f"Report {w} rows from {P['name']}", steps)


# ----------------------------------------------------------------------------- 7. download one document per row

def f_download_per_row(B, rng):
    b = B()
    D = rng.choice(DOCS)
    rs, src, hsrc = read_rows(b, rng, D["things"], D["file"])
    steps = list(rs)
    fv = b.inp(snake(D["folder"]) + "_folder", f"The {D['folder']} folder to save into.")
    P = next((p for p in PORTALS if D["page"].split("/")[2] in p["url"]), None)
    lg = P is not None and rng.random() < 0.6
    if lg:
        ls, lphr, hphr, _ = login(b, rng, P)
        steps += ls
    else:
        steps.append(b.s("ooa.browser/open", "Open the browser", {"url": D["page"].rsplit("/", 2)[0]}))
    # browser/download keeps the site's file name and replaces a file of that name: when the site gives every row the
    # same name, only the last would be left, so the file is renamed to the row's key right after it is saved
    ren = rng.random() < 0.55
    dl = b.s("ooa.browser/download", f"Download the {D['doc']}", {"selector": D["btn"], "folder": fv},
             {"path": "saved_file"} if ren else None, ext="pdf" if ren else None)
    n, ms_, said = rng.choice(RETRY)
    retry = rng.choice(["step", "try", "none"])
    if retry == "step":
        _dl_retry(b, dl, n, ms_)
    body = _open_row_page(b, D["page"], D["key"], f"the {D['key']} page") + [
            b.s("ooa.browser/wait_for", "Wait for the download button", {"selector": D["btn"], "state": "visible", "timeout_ms": 30000}),
            dl]
    if ren:
        body.append(b.s("ooa.file/rename", f"Name it after the {D['key']}", {"path": "$saved_file",
                                                                         "new_name": tpl(D["key"]) + ".pdf", "overwrite": True}))
    body.append(b.log(f"Downloaded the {D['doc']} for {tpl(D['key'])}", "Log it"))
    if retry == "try":
        body = [b.try_(body, [b.log(f"{tpl(D['key'])} failed: ${{error_message}}", "Log the failure", "error")], "Get this one")]
    steps.append(b.loop("$rows", "row", body, f"For each {D['key']}", "Dictionary", "table_rows"))
    if lg:
        steps.append(b.s("ooa.browser/click", "Log out", {"selector": P["out"]}))
    steps.append(b.s("ooa.browser/close", "Close the browser", {}))
    rs_ = {"step": f" (retry a failed download up to {n} times, {said} apart)",
           "try": "; if one fails, log an error and move on", "none": ""}[retry]
    hrs = {"step": f" (fail ho to {n} baar tak retry karo, {said} ruk ke)",
           "try": ", koi fail ho to error log karke aage badho", "none": ""}[retry]
    ls_ = f"{lphr}; then " if lg else ""
    if ren:
        ns = pick(rng, [f", rename each file to <{D['key']}>.pdf (replacing an older file of that name) since the site "
                        f"gives them all the same name", f" and name each saved file <{D['key']}>.pdf, replacing any old copy"])
        hns = f", har file ka naam <{D['key']}>.pdf rakho (purani ho to replace karo)"
    else:
        ns = pick(rng, [" (the site gives each file its own name)", " - each one keeps the unique name the site gives it -"])
        hns = "; site har file ko alag naam deti hai"
    lo = f", log out with {P['out']}" if lg else ""
    core = pick(rng, [f"{ls_}for each {D['key']} in {src}, open {D['page']}<{D['key']}>, wait for {D['btn']}, click it to download "
                      f"the {D['doc']} into the {D['folder']} folder{ns} and log it{rs_}{lo} and close the browser at the end",
                      f"read {src}; {ls_}for every row go to {D['page']} plus the {D['key']}, download the {D['doc']} with "
                      f"{D['btn']} into {D['folder']}{ns}{rs_}; log each one{lo}, then close the browser"])
    hing = [f"{hsrc} padho, {('pehle ' + hphr + ', ') if lg else ''}har {D['key']} ke liye {D['page']}<{D['key']}> kholo, "
            f"{D['btn']} se {D['doc']} {D['folder']} folder me download karo{hrs}{hns}, aakhir me browser band karo"]
    return sty(core, rng, hing, [D["key"], D["folder"]]), b.flow(f"Download the {D['doc']} for each row", steps)


FAMILIES = {
    "login_export_email": (f_login_export_email, 1.3),
    "per_row_lookup": (f_per_row_lookup, 1.4),
    "status_check_alert": (f_status_check_alert, 1.0),
    "form_fill_from_rows": (f_form_fill_from_rows, 1.2),
    "scrape_paginate": (f_scrape_paginate, 1.0),
    "login_scrape_report": (f_login_scrape_report, 0.9),
    "download_per_row": (f_download_per_row, 0.9),
}
