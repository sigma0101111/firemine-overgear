"""Python imports this at start-up in every process whose PYTHONPATH holds this directory: the detached jobs of test_jobs.py.
It gives the arms, the flags, the series, the launcher client, the numerical checks, the code jobs, the batch runner and the repair of the job the waits of tests/overgear/fast.py."""
import json
import os

from overgear import arms, batch, code, flags, launcher, mend, numerics, series, trees
from tests.overgear import fast

for module, values in ((arms, fast.ARMS), (flags, fast.FLAGS), (series, fast.SERIES), (launcher, fast.LAUNCHER), (numerics, fast.NUMERICS), (code, fast.CODE),
                       (batch, fast.BATCH), (mend, fast.MEND)):
    for name, value in values.items():
        setattr(module, name, value)

if os.environ.get("OVERGEAR_TEST_PACED"):  # a test of which engine is faster (`ArmsBase.at_the_engines_pace`)
    arms._stream = fast.paced(arms._stream)

# A test that runs the batch runner as a job on the fake engine checkout of test_trees.py hands the job its family (test_batch.py).
if os.environ.get("OVERGEAR_TEST_FAMILIES"):
    trees.FAMILIES = {name: trees.Family(name, **fields) for name, fields in json.loads(os.environ["OVERGEAR_TEST_FAMILIES"]).items()}
