"""The tests of overgear."""

import tests.launcher  # noqa: F401  (no test reaches the launcher of the machine it runs on or shows a notice on its desktop, and neither does a job that it starts)
from overgear import powerlog, series

# A hold that a test takes never waits for the launcher of the machine the tests run on: its unit may be active there, and a port that nobody listens on would then be waited for
# for a minute at every hold (`series.wait_for_launcher`). The tests of the wait itself give the constant a value of their own.
series.LAUNCHER_BACK_WAIT_S = 0.0

# The load log and the record of a power-off (`overgear.powerlog`) belong to the machine the tests run on: a hold that a test takes must not write its lab, and a power-off that the machine really
# had must not stop a test. The tests of the log and of the holds' part in it switch it on, with a lab of their own.
powerlog.ACTIVE = False

# So do the clock limits against the power-offs (`firemine.limits`): one that this machine lacks must not stop a hold that a test takes with the log switched on. A made-up root is read as it is.
_missing = powerlog.limits.missing
powerlog.limits.missing = lambda root="/": [] if root == "/" else _missing(root)
