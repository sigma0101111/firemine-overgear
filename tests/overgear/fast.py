"""The short waits the tests give the arms, the series, the launcher client, the numerical checks, the code jobs, the batch runner and the repair of an engine so that a fake engine does not
cost seconds of polling and sampling, and the one long bound of a test that waits for something to happen (`HANG_S`, `until`), which is also the bound of the waits
of the code under test that a fake ends by itself (an engine that gets ready, a `--help` that is printed, a launcher that answers).

`ArmsBase`, `SeriesBase`, `NumericsBase`, `CodeBase`, `BatchBase` and `MendBase` patch these into the modules in the test process; `job_env/sitecustomize.py` does the same in the
detached jobs that test_jobs.py starts, which are processes of their own."""

import http.client
import json
import time

# How long a test waits for what must happen (a file that is written, a line of a log, a process that ends): only a hang gets there. When it happens is the business of the machine, which
# often has a load of 60: a session with a limit of 1 s was seen to be stopped after 146.7 s, and the test that allowed 15 s failed with nothing wrong. A long bound costs nothing,
# because the wait ends with the event.
HANG_S = 900.0
# How long a process lives that a test stops, or looks at while it runs, or that the code under test stops at a limit of its own (an engine that never gets ready, a check that hangs): longer than any
# wait, so that one that a broken stop left running is still there when the wait gives up, and none ends by itself before a loaded machine comes to look at it.
LIVES_S = 3600


def until(condition, seconds: float = HANG_S):
    """What `condition()` returns, as soon as it is true; what it returns after `seconds` when it never was."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        found = condition()
        if found:
            return found
        time.sleep(0.05)
    return condition()


def paced(stream):
    """`arms._stream` for a test of which of two fake engines is faster, or that neither is: the decode speed of each request is the one that its engine was told to have (`GET /pace`), not what
    a busy machine made of it. The clock says that two equal engines differ by more than the 3 % of a verdict as soon as the machine lets one of them wait."""
    def paced_stream(port, *args, **kwargs):
        answer = stream(port, *args, **kwargs)
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=HANG_S)
        try:
            connection.request("GET", "/pace")
            return {**answer, "decode_tok_s": json.loads(connection.getresponse().read())["tok_s"]}
        finally:
            connection.close()
    return paced_stream


ARMS = dict(KILL_GRACE_S=1.0, STOP_POLL_S=0.01, READY_POLL_S=0.01, LOG_SETTLE_S=0.0, LOG_SETTLE_MAX_S=0.0, CARD_FREE_WAIT_S=0.3, CARD_FREE_POLL_S=0.05,
            QUIET_SECONDS=0.01, SETTLE_S=0.2, GUARD_PERIOD_S=0.05,
            MODEL_ON_CARD_MIN_BYTES=0,  # a fake engine loads no model: the card's VRAM stays as it was (`ModelOnTheCardTest` sets the real 1 GiB)
            REQUIRE_BUILD_STAMP=False)  # and has no build script that stamped it (`PinnedBuildStampTest` turns it on)
# `LAUNCHER_BACK_WAIT_S` 0: a test that makes a hold with no launcher must not wait for the launcher of the machine it runs on (its unit is `active` there)
SERIES = dict(CARD_WAIT_S=0.3, CARD_POLL_S=0.05, QUIET_WAIT_S=0.2, QUIET_SECONDS=0.01, LAUNCHER_BACK_WAIT_S=0.0)
LAUNCHER = dict(BUSY_POLL_S=0.1, LOAD_WAIT_S=HANG_S, LOAD_MARGIN_S=1.0, LOAD_POLL_S=0.05, STOP_WAIT_S=HANG_S)
IMPROVE = dict(CARD_BACK_S=0.2, CARD_BACK_POLL_S=0.02)
# The fake engine's `--help` starts a shell and a Python: at a load of 60 that took longer than the 20 s that `flags` waits, and `same` then says "not checked".
FLAGS = dict(HELP_TIMEOUT_S=HANG_S)
NUMERICS = dict(READY_POLL_S=0.05, READY_TIMEOUT_S=HANG_S, GUARD_PERIOD_S=0.05)
# A fake session or a fake build ends in milliseconds and `systemctl` answers in as many: these only bound one that hangs.
CODE = dict(BUILD_TIMEOUT_S=HANG_S, SESSION_TIMEOUT_S=HANG_S, SYSTEMCTL_TIMEOUT_S=HANG_S)
# The batch runner counts its turns and its budget on a clock that the tests move (`batch._clock`): a brain turn lasts this long before it makes room
# for the checks that wait (the tests tick that far), and a session starts with at least a second of the budget left. Its watcher looks for a pause and
# for the window's end this often, and a batch outside its window looks again this often (the tests of the window replace the wait itself).
BATCH = dict(BRAIN_TURN_MINUTES=60, MIN_SESSION_S=1.0, PAUSE_POLL_S=0.05, WINDOW_POLL_S=0.05)
# The repair of an engine asks again this often for the lab and for a clock limit that is missing.
MEND = dict(POLL_S=0.05)
