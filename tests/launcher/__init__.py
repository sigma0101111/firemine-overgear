"""The tests of the launcher."""

import os

from firemine import config

# A configuration that names no port means the launcher at the default one, which on the user's machine is his, with his engine: a command that a test expects to fail (`stop`, `start`) would act on it when the code under
# test has a defect. On 2026-12-22 a copy of `cli.py` that was changed on purpose stopped the engine in the middle of a video. For the tests the default is a port that nobody listens on; the default itself is
# tested in `test_hardware_config`.
DEFAULTS = config.defaults
config.defaults = lambda: {**DEFAULTS(), "port": 1}

# No test shows a notice on the desktop of the machine it runs on, and neither does what a test starts (`firemine.notice`). The tests of the notice switch it on, with a `notify-send` of their own.
os.environ["FIREMINE_NOTICES"] = "off"
