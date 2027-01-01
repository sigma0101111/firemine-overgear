"""The exactness probe of one arm outside a series: `probe` and its job `probe-run`.

A change that is claimed exact (an engine patch, an environment variable, a variant) is judged by six greedy answers with logprobs, the workload `x3`, compared with
the answers of the arm it changes (`exact`). The screen makes that probe for the knobs of the catalog, inside its series. A change that no series judges needs it too, and
`confirm` cannot run it (its workloads are the judged ones), so this module runs one arm alone:

- `probe <slug> <arm file> --name <name>` checks that the campaign exists and has its intake done, that the file is an arm of llama.cpp (a Strata arm has no probe), that
  the model that drives the command is not the campaign's own, that the registry and the matrix accept the arm, and that nothing has the name yet, then submits the job
  `probe-run <slug> <arm file> <name>`. A refusal leaves no job and no directory.
- `probe-run` holds the GPU like a series (`series.gpu_hold`: the GPU lock, then the launcher's reservation), waits for a quiet machine, and runs the arm with the
  workloads `["x3"]` (`arms.run_arm`, the rules of the defaults as a series that froze them would hold them, the campaign's invariants) into
  `<campaign>/series/probes/arms/<name>/`. It prints the `exact` command that compares the answers with those of the arm the change is measured against.

`series/probes/` has no `SERIES.json`: the listings of the series (`Campaign.next_step`, the commands that read a finished series) skip a directory without one, and no
series may be named `probes` (`series.PROBES_SID`). `exact` reads the arm as `probes/<name>`, as it reads `<sid>/<arm>` of a series.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import os
from collections.abc import Callable

from firemine import config as firemine_config
from overgear import arms, cli, handoff, jobs, launcher, paths, phases, rules, series
from overgear.campaign import Campaign
from overgear.common import say as _say
from overgear.workloads import PROBE_FILE

# The one workload of a probe: six greedy answers with their logprobs, saved in `probe.json` (`arms._run_probe`).
PROBE_WORKLOAD = "x3"


class ProbeError(ValueError):
    pass


ERRORS = phases.ERRORS + (ProbeError,)


def arms_dir(campaign: Campaign) -> str:
    """The directory of the campaign's probes: one directory for each, named as the probe."""
    return os.path.join(campaign.dir, "series", series.PROBES_SID, "arms")


def _intake_done(campaign: Campaign) -> None:
    """ProbeError unless the campaign's intake is done: the files of the model that every arm is checked against (`arms.check_invariants`) are recorded by it."""
    status = campaign.state["phases"]["intake"]["status"]
    if status != "done":
        raise ProbeError("intake is %s: the arm is checked against the files of the model, which a finished intake recorded; next: %s" % (status, campaign.next_step()))


def _spec(arm_file: str, name: str) -> arms.ArmSpec:
    """The arm of the file under the name of the probe, with the workload `x3` and no other: a file that was made for a series may name its workloads, and they are not the
    probe's. ArmError for a name that is not one directory name, for an engine whose answers are not comparable (Strata's) and for the rest that `arms.check_spec` refuses."""
    spec = dataclasses.replace(series.spec_file(arm_file, [PROBE_WORKLOAD], replace_workloads=True), name=name)
    arms.check_spec(spec)
    return spec


def submit(campaign: Campaign, config: dict, arm_file: str, name: str, root: str = "/") -> dict:
    """The command `probe`: check everything that can be checked before the GPU is asked for, then submit `probe-run`. Returns {"job", "warnings"}: `warnings` maps the arm
    to what the memory left now says against it when the card is not free (`phases.check_arms`).

    The model that drives the command is refused first (`handoff.refuse_own_driver`: the job's reservation would stop it), as for `confirm`; the arm is checked against the
    registry and the matrix as the hold will check it, so that a model that is not registered or an engine that is not built is refused here and not after the launcher's
    engine was stopped. A name that has a directory is refused, whether it holds a result or what a killed job left: another name, or `probe-run` by hand, goes on."""
    handoff.refuse_own_driver(campaign, config, os.environ)
    _intake_done(campaign)
    spec = _spec(arm_file, name)
    directory = os.path.join(arms_dir(campaign), name)
    if os.path.exists(directory):
        raise ProbeError("probe %r exists: %s: give another name (a probe that was started and killed is run again by hand: scripts/overgear run %s -- probe-run %s <arm file> %s)"
                         % (name, directory, campaign.state["slug"], campaign.state["slug"], name))
    warned = phases.check_arms(config, [spec], root, campaign)
    job = jobs.submit(campaign, ["probe-run", campaign.state["slug"], os.path.abspath(arm_file), name])
    return {"job": job, "warnings": warned}


def run_probe(campaign: Campaign, config: dict, arm_file: str, name: str, root: str = "/", note: Callable[[str], None] = print) -> dict:
    """The job `probe-run`: run the arm of `arm_file` as the probe `name` and return its `arm.json`. A probe that has its `arm.json` already is not run again (a result is never
    written over): it is said, the GPU is not held, and the record is returned.

    The arm runs inside one hold of the GPU, after the wait for a quiet machine, as a series' arm does. The answers of an arm do not depend on how quiet the machine is, so a machine
    that stays busy is said (`series._wait_for_quiet` notes it) and the arm runs. The rules are the defaults, as a series that froze them has them (the probe reads the memory guard
    and `ready_timeout_s` of them). The run is journaled (`probe`). ProbeError when the probe failed (an engine that was not ready, one that died, a request that failed: the arm's
    `failed` has the words); its `arm.json` stays, with the reason, and another name runs it again."""
    _intake_done(campaign)
    spec = _spec(arm_file, name)
    result_path = os.path.join(arms_dir(campaign), name, "arm.json")
    if os.path.exists(result_path):
        note("probe %s: done before, skipped" % name)
        with open(result_path, encoding="utf-8") as stream:
            result = json.load(stream)
    else:
        with series.gpu_hold(campaign, config, "overgear probe %s of %s" % (name, campaign.state["slug"]), note) as rid:
            series._wait_for_quiet(root, name, note)
            launcher.check_held(rid)  # the wait can be long: an engine that starts after the launcher dropped the reservation starts beside whatever it loaded
            jobs.set_status("probe %s" % name)
            result = arms.run_arm(spec, arms_dir(campaign), copy.deepcopy(rules.DEFAULTS), config, root=root, note=note, invariants=campaign.state["invariants"])
        if not result["failed"] and result["probe"] is not None:
            campaign.journal("probe", "%s: %d answers of the arm file %s (engine %s)\nfile: %s"
                             % (name, result["probe"]["requests"], os.path.abspath(arm_file), spec.engine, answers_file(campaign, name)))
    if result["failed"] or result["probe"] is None:
        raise ProbeError("probe %s failed: %s; its record is %s, and another name runs it again" % (name, result["failed"] or "no answers were saved", result_path))
    return result


def answers_file(campaign: Campaign, name: str) -> str:
    return os.path.join(arms_dir(campaign), name, PROBE_FILE)


def compare_line(slug: str, name: str) -> str:
    """The command that compares the probe with the answers of the arm the change is measured against: `<sid>/<arm>` is for the driver to fill in (the baseline's arm that ran
    `x3`, or `screen/base1`, or another probe)."""
    return "scripts/overgear exact %s %s/<arm> %s/%s" % (slug, phases.BASELINE_SID, series.PROBES_SID, name)


# ------------------------------------------------------------------ commands

def _cmd_probe(args) -> int:
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    found = submit(campaign, firemine_config.load(), args.arm_file, args.name, root=args.root)
    for arm, why in found["warnings"].items():
        print(phases.memory_warning("arm %s: %s" % (arm, why)))
    jobs.announce(campaign, found["job"])
    return 0


def _cmd_run(args) -> int:
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    with jobs.sigterm_unwinds():  # a kill leaves the GPU lock and the reservation
        result = run_probe(campaign, firemine_config.load(), args.arm_file, args.name, root=args.root, note=_say)
    print("probe %s: %d answers are saved (the engine was ready in %s s)" % (args.name, result["probe"]["requests"], result["ready_s"]))
    print("file: %s" % answers_file(campaign, args.name))
    print("next: %s" % compare_line(args.slug, args.name))
    return 0


def register(subparsers) -> None:
    probe_ = cli.add_command(subparsers, "probe", "the exactness probe of one arm outside a series: check it and submit the job probe-run", cli.guarded(_cmd_probe, ERRORS))
    probe_.add_argument("slug")
    probe_.add_argument("arm_file", metavar="arm-file", help="the arm, as a JSON object with the fields of an ArmSpec (its workloads, if it names any, are replaced by x3)")
    probe_.add_argument("--name", required=True, help="the name of the probe, one directory name under series/probes/arms/ that nothing has yet; `exact` reads it as probes/<name>")
    probe_.add_argument("--root", default="/", help=argparse.SUPPRESS)  # a fake sysfs/procfs tree, for the tests

    run_ = cli.add_command(subparsers, "probe-run", "the job of `probe`: hold the GPU, run the arm with the workload x3, write probe.json", cli.guarded(_cmd_run, ERRORS))
    run_.add_argument("slug")
    run_.add_argument("arm_file", metavar="arm-file")
    run_.add_argument("name")
    run_.add_argument("--root", default="/", help=argparse.SUPPRESS)
