"""App swaps for the round-2c data: the same process in another app the platform supports, so training covers the apps
office requests name (Outlook / Microsoft 365, Gmail, Teams, Slack, Google Sheets) and not only the 140 actions the
rule-based generator uses (measured: 46 of the 84 actions the set-3 test requests need never appear in its output).

swap(record, rng, cat) -> a new record (request + flow changed together) or None when no swap fits. The new flow must
pass the same checker as every generated flow (ooa_reward.problems) and flow_refine must leave it unchanged.

  mail      ooa.email/send        -> ooa.microsoft365/send_mail (Outlook)  | ooa.google/gmail_send (Gmail)
                                     (same to / subject / body / cc / bcc / attachments; a sign-in token input)
  chat      ooa.email/send        -> ooa.microsoft365/teams_message | ooa.slack/post_message
                                     (only a send to one fixed address variable, not to $row.Email: a channel post)
  sheets    ooa.csv/read  / write -> ooa.google/sheets_read / sheets_write_data_table (the request says Google Sheet)

Mail swaps drop an email/connect (and email/disconnect) that only served the sends; a flow that also reads mail keeps
its mailbox sign-in."""
import copy, json, re

import ooa_reward as R
import flow_refine

MAIL_KEEP = ("to", "subject", "body", "cc", "bcc", "attachments", "html", "importance", "reply_to")
MAIL_SAY = {
    "ooa.microsoft365/send_mail": [" Send the email from Outlook.", " Use our Microsoft 365 (Outlook) mailbox for the email.",
                                   " Send it through Outlook.", " Outlook se mail bhejna."],
    "ooa.google/gmail_send": [" Send the email from Gmail.", " Use Gmail for the email.", " Send it through our Gmail account.",
                              " Gmail se bhejna."],
}
TOKENS = {"ooa.microsoft365/send_mail": ("m365_token", "Microsoft 365 sign-in token."),
          "ooa.microsoft365/teams_message": ("m365_token", "Microsoft 365 sign-in token."),
          "ooa.google/gmail_send": ("google_token", "Google sign-in token."),
          "ooa.google/sheets_read": ("google_token", "Google sign-in token."),
          "ooa.google/sheets_write_data_table": ("google_token", "Google sign-in token."),
          "ooa.slack/post_message": ("slack_bot_token", "Slack bot token.")}
NAMES_MAIL = re.compile(r"\b(?:smtp|relay|mail server|outlook|gmail|microsoft 365|office 365|m365|exchange|teams|slack)\b", re.I)
TEAMS = ["finance", "ap", "operations", "support", "sales", "it", "hr", "accounts", "logistics", "payroll"]
CSV_WORD = re.compile(r"\b(csv)( file)?\b", re.I)


def _walk(steps):
    for s in steps if isinstance(steps, list) else []:
        if isinstance(s, dict):
            yield s
            for b in flow_refine._bodies(s):
                yield from _walk(b)


def _token(flow, action):
    name, desc = TOKENS[action]
    vs = flow.setdefault("variables", [])
    if not any(v.get("name") == name for v in vs if isinstance(v, dict)):
        vs.append({"name": name, "type": "Credential", "direction": "input", "required": True, "description": desc})
    return "$" + name


def _input(flow, name, type_, desc):
    vs = flow.setdefault("variables", [])
    if not any(v.get("name") == name for v in vs if isinstance(v, dict)):
        vs.append({"name": name, "type": type_, "direction": "input", "required": True, "description": desc})
    return "$" + name


def _drop_unused_inputs(flow):
    text = json.dumps(flow.get("steps"), ensure_ascii=False)
    flow["variables"] = [v for v in flow.get("variables", []) if not (
        isinstance(v, dict) and v.get("direction") == "input"
        and not re.search(r"\$\{?" + re.escape(str(v.get("name"))) + r"(?![A-Za-z0-9_])", text))]


def _drop_mail_session(flow):
    """email/connect + email/disconnect when no other email/* step remains (they only served the sends)."""
    acts = [s.get("action") for s in _walk(flow["steps"])]
    if any(a and a.startswith("ooa.email/") and a not in ("ooa.email/connect", "ooa.email/disconnect") for a in acts):
        return

    def visit(nodes):
        nodes[:] = [n for n in nodes if not (isinstance(n, dict) and n.get("action") in ("ooa.email/connect", "ooa.email/disconnect"))]
        for n in nodes:
            if isinstance(n, dict):
                for b in flow_refine._bodies(n):
                    visit(b)
    visit(flow["steps"])


def _say(request, extra):
    """The request with one more sentence (a full stop first when the request has none)."""
    r = request.rstrip()
    return (r if r.endswith((".", "!", "?")) else r + ".") + extra


def _mail(record, rng, cat):
    sends = [s for s in _walk(record["flow"]["steps"]) if s.get("action") == "ooa.email/send"]
    if not sends or NAMES_MAIL.search(record["request"]):
        return None
    target = rng.choice(["ooa.microsoft365/send_mail", "ooa.google/gmail_send"])
    if target not in cat:
        return None
    rec = copy.deepcopy(record)
    flow = rec["flow"]
    tok = _token(flow, target)
    for s in _walk(flow["steps"]):
        if s.get("action") != "ooa.email/send":
            continue
        args = {k: v for k, v in (s.get("args") or {}).items() if k in MAIL_KEEP}
        args["access_token"] = tok
        s["action"], s["args"] = target, args
        outs = {o["name"] for o in cat[target]["outputs"]}
        if isinstance(s.get("out"), dict):
            s["out"] = {k: v for k, v in s["out"].items() if k in outs}
            if not s["out"]:
                s.pop("out")
    _drop_mail_session(flow)
    _drop_unused_inputs(flow)
    rec["request"] = _say(record["request"], rng.choice(MAIL_SAY[target]))
    return rec


def _chat(record, rng, cat):
    sends = [s for s in _walk(record["flow"]["steps"]) if s.get("action") == "ooa.email/send"]
    if len(sends) != 1 or NAMES_MAIL.search(record["request"]):
        return None
    to = (sends[0].get("args") or {}).get("to")
    if not (isinstance(to, str) and re.fullmatch(r"\$[A-Za-z_][A-Za-z0-9_]*", to)):   # one fixed address, not $row.Email
        return None
    target = rng.choice(["ooa.microsoft365/teams_message", "ooa.slack/post_message"])
    if target not in cat:
        return None
    team = rng.choice(TEAMS)
    rec = copy.deepcopy(record)
    flow = rec["flow"]
    s = next(x for x in _walk(flow["steps"]) if x.get("action") == "ooa.email/send")
    a = s.get("args") or {}
    text = a.get("body") or a.get("subject") or "Done."
    s["action"] = target
    if target == "ooa.slack/post_message":
        channel = f"#{team}-updates"
        s["args"] = {"bot_token": _token(flow, target), "channel": channel, "text": text}
        say = rng.choice([f" Instead of an email, post it in the {channel} Slack channel.",
                          f" Post the message in Slack ({channel}) instead of emailing.",
                          f" Email ki jagah Slack ke {channel} channel me post karna."])
    else:
        channel = f"{team.upper() if len(team) <= 2 else team.title()} Updates"
        s["args"] = {"access_token": _token(flow, target), "channel_name": channel, "message": text}
        if a.get("subject"):
            s["args"]["subject"] = a["subject"]
        say = rng.choice([f" Instead of an email, post it in the '{channel}' Teams channel.",
                          f" Send it as a Teams message in the '{channel}' channel, not by email.",
                          f" Email ki jagah Teams ke '{channel}' channel me message karna."])
    outs = {o["name"] for o in cat[target]["outputs"]}
    if isinstance(s.get("out"), dict):
        s["out"] = {k: v for k, v in s["out"].items() if k in outs}
        if not s["out"]:
            s.pop("out")
    _drop_mail_session(flow)
    _drop_unused_inputs(flow)
    rec["request"] = _say(record["request"], say)
    return rec


def _sheets(record, rng, cat):
    steps = [s for s in _walk(record["flow"]["steps"]) if s.get("action") in ("ooa.csv/read", "ooa.csv/write")]
    if not steps or not CSV_WORD.search(record["request"]):
        return None
    if any(not (isinstance((s.get("args") or {}).get("path"), str) and
                re.fullmatch(r"\$[A-Za-z_][A-Za-z0-9_]*", s["args"]["path"])) for s in steps):
        return None                                        # only a CSV named by an input variable
    in_loop = {id(x) for lp in _walk(record["flow"]["steps"]) if lp.get("action") == "core/loop"
               for x in _walk(lp.get("children") or [])}
    if any(s["action"] == "ooa.csv/write" and (id(s) in in_loop or (s.get("args") or {}).get("append")) for s in steps):
        return None                                        # a sheet write replaces the sheet: no row-by-row append
    rec = copy.deepcopy(record)
    flow = rec["flow"]
    tok = _token(flow, "ooa.google/sheets_read")
    for s in _walk(flow["steps"]):
        a = s.get("action")
        if a not in ("ooa.csv/read", "ooa.csv/write"):
            continue
        var = s["args"]["path"][1:]
        sid = _input(flow, re.sub(r"_(csv|path|file)$", "", var) + "_sheet_id", "String", "The Google Sheet's id.")
        if a == "ooa.csv/read":
            s["action"], s["args"] = "ooa.google/sheets_read", {"access_token": tok, "spreadsheet_id": sid, "header": True}
        else:
            s["action"] = "ooa.google/sheets_write_data_table"
            s["args"] = {"access_token": tok, "spreadsheet_id": sid, "table": s["args"].get("table"), "clear_sheet_first": True}
        outs = {o["name"] for o in cat[s["action"]]["outputs"]}
        if isinstance(s.get("out"), dict):
            s["out"] = {k: v for k, v in s["out"].items() if k in outs}
            if not s["out"]:
                s.pop("out")
    _drop_unused_inputs(flow)
    rec["request"] = CSV_WORD.sub("Google Sheet", record["request"])
    return rec


KINDS = (("mail", _mail, 0.4), ("chat", _chat, 0.3), ("sheets", _sheets, 0.3))


def swap(record, rng, cat):
    """One app swap for a flow record (kind order shuffled), checked; None when none fits or none passes."""
    if record.get("flow") is None:
        return None
    kinds = sorted(KINDS, key=lambda k: -rng.random() ** (1.0 / k[2]))     # weighted order (mail 40%, chat 30%, sheets 30%)
    for name, fn, _w in kinds:
        try:
            rec = fn(record, rng, cat)
        except (KeyError, TypeError, StopIteration):
            rec = None
        if rec is None:
            continue
        flow_text = json.dumps(rec["flow"], ensure_ascii=False)
        if R.problems(flow_text):
            continue
        probe = copy.deepcopy(rec["flow"])
        if flow_refine.refine(probe, cat):            # the refiner would still change it: not a clean flow
            continue
        rec["swap"] = name
        return rec
    return None
