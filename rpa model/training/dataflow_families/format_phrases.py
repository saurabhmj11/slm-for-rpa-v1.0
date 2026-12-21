"""Disjoint wording banks for the two CSV writers (round 4, notes/ROUND4_FIX_PLAN.md 4b: "no overlap between actions").

Before, near-identical phrases had contradictory gold across the generators: "write the table to a csv file" was
ooa.csv/write in files_loops but "save the table to a csv file" was ooa.datatable/write_to_file; "CSV me save karo"
was csv/write in one family and "csv file me save karo" write_to_file in the next (44 of round 3's 131 composed
failures were a wrong format word). With OOA_DISJOINT_FORMATS=1 the families draw from these banks instead:

  ooa.csv/write                 a CSV-noun wording ("save X as a CSV", "CSV me save karo"); never the word "format"
  ooa.datatable/write_to_file   always its own cue: "in CSV format" / "csv format me" (and, where the step sets
                                create_folders, "create the folder if needed" / "folder na ho to bana do")

and the families that drew the writer at random under one shared phrase (browser_flows, regex_backup, files_age,
email_flows) write with csv/write, the action that phrase names. Off (the default) nothing is read here: every family
draws exactly as before, so the generated records are byte for byte round 3's.

The rule a test checks (test_format_phrases.py): no masked, lowercased phrase is in two banks, every write_to_file
phrase has "format", and no csv/write phrase does.
"""
import os

FAMILIES = {}        # a wording module, no family (gen_dataflow.load_families imports every module here)
ENV = "OOA_DISJOINT_FORMATS"

# English: {what} is the thing written ("the result", "it", "the table" ...)
CSV_WRITE_EN = ["save {what} as a CSV", "write {what} out to a CSV", "export {what} to a CSV", "save {what} to a new CSV",
                "write {what} to a CSV", "put {what} in a CSV", "make a CSV of {what}", "turn {what} into a CSV",
                "dump {what} into a CSV", "store {what} in a CSV", "create a CSV with {what}", "save {what} into a .csv"]
TABLE_FILE_EN = ["write {what} to a file in CSV format", "save {what} to a file in csv format",
                 "store {what} as a file in CSV format", "save {what} to a file, format csv",
                 "write {what} out as a file, csv format", "save {what} to a file using the CSV format",
                 "put {what} in a file in csv format", "write {what} to disk in CSV format",
                 "export {what} to a file with format csv", "save {what} as a file (format: csv)",
                 "write {what} into a file, CSV format", "keep {what} in a file in csv format"]
FOLDER_CUE_EN = [" (create the folder if needed)", ", creating the folder if it is missing",
                 " (make the folder first if it isn't there)"]
# Hinglish: an object-less tail ("CSV me save karo"); a caller puts "<thing> ko " before it when it names the thing
CSV_WRITE_HI = ["CSV me save karo", "nayi CSV me likho", "CSV me export karo", "CSV me daal do", "CSV me likh do",
                "ek nayi CSV file me save karo", "CSV me store karo", ".csv me save karo", "csv file me save karo",
                "CSV bana ke usme likho"]
TABLE_FILE_HI = ["csv format me file me likho", "file me csv format me save karo", "csv format wali file me daalo",
                 "file me likho, format csv", "csv format me file bana ke save karo", "csv format me ek file me store karo",
                 "file me save karo (format csv)", "csv format me file me export karo", "csv format me disk pe likho",
                 "csv format ki file me daal do"]
FOLDER_CUE_HI = [" (folder na ho to bana do)", ", folder na ho to pehle bana lo"]

BANKS = {"ooa.csv/write": (CSV_WRITE_EN, CSV_WRITE_HI),
         "ooa.datatable/write_to_file": (TABLE_FILE_EN + [p + c for p in TABLE_FILE_EN for c in FOLDER_CUE_EN],
                                         TABLE_FILE_HI + [p + c for p in TABLE_FILE_HI for c in FOLDER_CUE_HI])}


def on():
    """OOA_DISJOINT_FORMATS=1: the families draw their CSV-writer wording here (read at each call)."""
    return os.environ.get(ENV, "0").strip() == "1"


def csv_write(rng, what="it", hi_obj=""):
    """(English, Hinglish) for ooa.csv/write. hi_obj: put before the Hinglish tail ("result ko ")."""
    return rng.choice(CSV_WRITE_EN).format(what=what), hi_obj + rng.choice(CSV_WRITE_HI)


def table_file(rng, what="it", hi_obj="", folder=False):
    """(English, Hinglish) for ooa.datatable/write_to_file as CSV. folder: the step sets create_folders."""
    en, hi = rng.choice(TABLE_FILE_EN).format(what=what), hi_obj + rng.choice(TABLE_FILE_HI)
    if folder:
        en, hi = en + rng.choice(FOLDER_CUE_EN), hi + rng.choice(FOLDER_CUE_HI)
    return en, hi
