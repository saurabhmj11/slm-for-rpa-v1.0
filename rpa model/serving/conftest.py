"""pytest settings for the serving tests: test_server.py is a script (python test_server.py PLATFORM_REPO); it runs
its own server checks in __main__ and reads its platform folder from the command line, so pytest does not collect it."""
collect_ignore = ["test_server.py"]
