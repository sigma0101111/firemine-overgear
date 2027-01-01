from __future__ import annotations

import sys

from overgear import cli, jobs

sys.exit(jobs.tracked(cli.main))
