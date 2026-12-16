"""pytest settings for the PC app's tests: the answer cache (serving/ooa_server.AnswerCache) is off here, since these
tests send the same request again on purpose (the queue, time budgets, model scripts) and expect the model to run.
serving/test_answer_cache.py tests the cache itself."""
import os

os.environ["OOA_CACHE_SIZE"] = "0"
