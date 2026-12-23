import os
import subprocess
import sys

from conftest import API_DIR

COUNT_HITS = """
import sys
from limits import parse
from app.middleware.rate_limit import limiter
allowed = sum(limiter.limiter.hit(parse("30/minute"), sys.argv[1]) for _ in range(25))
print(allowed)
"""


def test_api_processes_share_one_limit():
    key = os.urandom(8).hex()
    processes = [
        subprocess.Popen([sys.executable, "-c", COUNT_HITS, key], cwd=API_DIR, stdout=subprocess.PIPE, text=True)
        for _ in range(2)
    ]
    allowed = [int(process.communicate(timeout=60)[0].splitlines()[-1]) for process in processes]
    assert sum(allowed) == 30  # 50 requests in total; separate counters would allow all 50
