# Test cases: admin activities, developer steps and office admin use cases

Built 12 Dec 2026 for testing the platform and the model.

| File | What |
| --- | --- |
| `test_cases_admin_developer.xlsx` | README, 84 office admin use cases (for the model), 10 more to add, 142 One CommandCenter admin activities, 47 OneAgentStudio developer steps, pairwise tests (2,563 admin, 1,032 developer: every pair of option values at least once), combination counts. Result, Notes, Tested by and Date columns to fill. |
| `all_combinations.zip` | Every combination of role x every option: `admin_combinations.csv` (205,935 rows), `developer_combinations.csv` (68,637 rows). For automated runs or filtering. |
| `src/` | The sources and the builder: `python3 src/build_testbook.py test_cases` rebuilds both files (needs openpyxl). |

Sources: the admin inventory comes from the platform repo (OneOfficeAutomation-Platform: docs/functional, docs/user-guide, Command Center code; each row names its file). The developer steps are written from docs/functional/14-studio-features.md and the Studio user guides. The office use cases use real action ids from `rpa model/data/catalog/catalog.jsonl`, checked to exist and not to copy any test request.

The office requests were written by an AI assistant: use them as a checklist of what to test, and have people retype each request in their own words for the real test (`rpa model/training/gold_set.py`). Never train on them.
