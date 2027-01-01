"""Benchmark runner against the active engine's /v1/chat/completions (streaming).

Per run it measures, on the client side: TTFT (request sent -> first content or reasoning token)
and decode speed ((completion tokens - 1) / (last token time - first token time)). An answer that
was cut is no run. Warm-up runs are discarded; at least three runs are measured per workload and
reported as a distribution. A suite that lacks a run of its first workload, whose median the
matrix chooses engines by, is no measurement: its job ends `failed` and nothing is stored.
Each record also states the hardware, toolchain, launch command, workloads, run conditions and
the exceptions that occurred, as AGENTS.md requires for performance reports.
"""
from __future__ import annotations

import http.client
import json
import threading
import time
import uuid
from dataclasses import dataclass

from .engines.base import LOOPBACK

RUN_TIMEOUT_S = 900.0
SCHEMA_VERSION = 1
FILLER = ("Sentence {n}: the river carried a small wooden boat past the old mill, where a miller counted "
          "sacks of grain and wrote the number on a slate by the door. ")


@dataclass(frozen=True)
class Workload:
    name: str
    prompt: str
    max_tokens: int

    def describe(self) -> dict:
        return {"name": self.name, "prompt_chars": len(self.prompt), "max_tokens": self.max_tokens}


def _document_prompt(sentences: int) -> str:
    text = "".join(FILLER.format(n=n) for n in range(1, sentences + 1))
    return text + "\nIn one sentence, what does the miller do?"


DECODE_PROMPT = ("Explain step by step how a hash table works: hashing, collisions, chaining, open addressing "
                 "and resizing. Use examples.")
SUITES = {
    "quick": {"warmup": 1, "runs": 3, "workloads": [Workload("decode-128", DECODE_PROMPT, 128)]},
    "standard": {"warmup": 2, "runs": 5, "workloads": [
        Workload("decode-256", DECODE_PROMPT, 256),
        Workload("prompt-1k", _document_prompt(30), 64),   # about 1,000 prompt tokens
        Workload("prompt-4k", _document_prompt(120), 64),  # about 4,000 prompt tokens
    ]},
}


class BenchError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def distribution(values: list) -> dict | None:
    """n, median, p10, p90 (linear interpolation between ranks), min, max, mean."""
    data = sorted(v for v in values if v is not None)
    if not data:
        return None

    def quantile(q):
        position = q * (len(data) - 1)
        low = int(position)
        high = min(low + 1, len(data) - 1)
        return data[low] + (data[high] - data[low]) * (position - low)

    return {"n": len(data), "median": round(quantile(0.5), 3), "p10": round(quantile(0.1), 3),
            "p90": round(quantile(0.9), 3), "min": round(data[0], 3), "max": round(data[-1], 3),
            "mean": round(sum(data) / len(data), 3)}


def _delta_text(event: dict) -> str:
    choices = event.get("choices") or []
    delta = (choices[0].get("delta") or {}) if choices and isinstance(choices[0], dict) else {}
    return (delta.get("content") or "") + (delta.get("reasoning_content") or "")


def _events(response):
    """Parsed JSON objects of an SSE stream, with their arrival time, up to its [DONE]. BenchError for a stream
    that was cut. It says so in an `error` event (Strata's server sends one when its engine dies, then a [DONE]
    of its own), or it ends without [DONE]: a reply that ends with its connection, HTTP/1.0 as Strata's is,
    ends in the same way when the server is gone."""
    while True:
        line = response.readline()
        if not line:
            raise BenchError("stream_cut", "the stream ended before its [DONE]")
        arrived = time.perf_counter()
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            return
        try:
            event = json.loads(payload)
        except ValueError:
            continue
        failure = event.get("error")
        if failure:
            raise BenchError("stream_failed", "the engine's answer failed: %s"
                             % (failure.get("message") if isinstance(failure, dict) else failure))
        yield arrived, event


def measure(port: int, model: str, workload: Workload, timeout: float = RUN_TIMEOUT_S) -> dict:
    """One streamed request; the timings of its tokens."""
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": workload.prompt}],
                       "max_tokens": workload.max_tokens, "temperature": 0, "stream": True,
                       "stream_options": {"include_usage": True}})
    connection = http.client.HTTPConnection(LOOPBACK, port, timeout=timeout)
    try:
        sent = time.perf_counter()
        connection.request("POST", "/v1/chat/completions", body=body,
                           headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
        response = connection.getresponse()
        if response.status != 200:
            raise BenchError("http_%d" % response.status, response.read(2000).decode("utf-8", "replace"))
        token_times, usage, timings = [], None, None
        for arrived, event in _events(response):
            if _delta_text(event):
                token_times.append(arrived)
            usage = event.get("usage") or usage
            timings = event.get("timings") or timings
    finally:
        connection.close()
    return _run_result(sent, token_times, usage, timings)


def _run_result(sent: float, token_times: list, usage, timings) -> dict:
    if not token_times:
        raise BenchError("no_tokens", "the stream carried no tokens")
    tokens = (usage or {}).get("completion_tokens") or len(token_times)
    span = token_times[-1] - token_times[0]
    return {"ttft_ms": round((token_times[0] - sent) * 1000, 2),
            "decode_tok_s": round((tokens - 1) / span, 3) if tokens > 1 and span > 0 else None,
            "completion_tokens": tokens, "prompt_tokens": (usage or {}).get("prompt_tokens"),
            "token_source": "usage" if usage and usage.get("completion_tokens") else "chunks",
            "chunks": len(token_times), "total_s": round(token_times[-1] - sent, 3),
            "engine_timings": timings}


def served_model(port: int) -> str | None:
    connection = http.client.HTTPConnection(LOOPBACK, port, timeout=10)
    try:
        connection.request("GET", "/v1/models")
        data = json.loads(connection.getresponse().read().decode("utf-8"))
        return data["data"][0]["id"]
    except (OSError, http.client.HTTPException, ValueError, KeyError, IndexError, TypeError):
        return None
    finally:
        connection.close()


class BenchRunner:
    """Runs one suite at a time in a background thread and stores the record in the BenchDB."""

    def __init__(self, benchdb, measure_fn=measure):
        self._benchdb = benchdb
        self._measure = measure_fn
        self._lock = threading.Lock()
        self._job = None

    def job(self):
        with self._lock:
            return dict(self._job) if self._job else None

    def start(self, suite: str, context: dict) -> dict:
        """`context`: port, engine, model_id, hardware, hardware_key, toolchain, launch."""
        if suite not in SUITES:
            raise BenchError("unknown_suite", "suite must be one of %s" % ", ".join(SUITES))
        plan = SUITES[suite]
        total = plan["warmup"] + plan["runs"] * len(plan["workloads"])
        with self._lock:
            if self._job and self._job["state"] == "running":
                raise BenchError("bench_running", "a benchmark is already running")
            self._job = {"id": uuid.uuid4().hex[:12], "suite": suite, "state": "running",
                         "model_id": context["model_id"], "engine": context["engine"],
                         "progress": {"done": 0, "total": total, "workload": None},
                         "started_at": time.time(), "record": None, "error": None}
            job = dict(self._job)
        threading.Thread(target=self._run, args=(suite, context), daemon=True, name="bench").start()
        return job

    def _progress(self, workload: str) -> None:
        with self._lock:
            self._job["progress"]["done"] += 1
            self._job["progress"]["workload"] = workload

    def _run(self, suite: str, context: dict) -> None:
        record = error = None
        try:
            record = self._suite(suite, context)
            self._check(record, SUITES[suite]["runs"])
            self._benchdb.add(record)  # stored before the job reports "done"
        except Exception as failure:  # report every failure through the job, never kill the thread silently
            error = str(failure) or type(failure).__name__
        with self._lock:
            self._job.update(state="done" if error is None else "failed", record=record, error=error,
                             finished_at=time.time())

    @staticmethod
    def _check(record: dict, planned: int) -> None:
        """BenchError unless every planned run of the first workload succeeded: the matrix chooses engines by that
        workload's median, and what an engine did before it crashed or was stopped is no measurement of it."""
        first = record["workloads"][0]
        if len(first["runs"]) < planned:
            raise BenchError("runs_failed", "%d of the %d runs of %s succeeded: %s"
                             % (len(first["runs"]), planned, first["name"], "; ".join(record["exceptions"][:3])))

    def _suite(self, suite: str, context: dict) -> dict:
        plan = SUITES[suite]
        model = served_model(context["port"]) or context["model_id"]
        exceptions = []
        first = plan["workloads"][0]
        for index in range(plan["warmup"]):
            self._attempt(context["port"], model, first, exceptions, "warm-up %d" % (index + 1))
            self._progress("warm-up")
        results = []
        for workload in plan["workloads"]:
            runs = []
            for index in range(plan["runs"]):
                label = "%s run %d" % (workload.name, index + 1)
                run = self._attempt(context["port"], model, workload, exceptions, label)
                if run:
                    runs.append(run)
                self._progress(workload.name)
            results.append({**workload.describe(), "runs": runs,
                            "summary": {"ttft_ms": distribution([r["ttft_ms"] for r in runs]),
                                        "decode_tok_s": distribution([r["decode_tok_s"] for r in runs])}})
        return _record(suite, plan, context, model, results, exceptions)

    def _attempt(self, port: int, model: str, workload: Workload, exceptions: list, label: str):
        try:
            return self._measure(port, model, workload)
        except (BenchError, OSError, http.client.HTTPException, ValueError) as error:
            exceptions.append("%s: %s" % (label, error))
            return None


def _record(suite: str, plan: dict, context: dict, model: str, results: list, exceptions: list) -> dict:
    return {
        "id": uuid.uuid4().hex[:12], "schema_version": SCHEMA_VERSION, "created_at": time.time(),
        "suite": suite, "model_id": context["model_id"], "served_model": model, "engine": context["engine"],
        "hardware": context.get("hardware"), "hardware_key": context.get("hardware_key"),
        "toolchain": context.get("toolchain"), "launch": context.get("launch"),
        "workloads": results,
        "summary": {**results[0]["summary"], "workload": results[0]["name"]},
        "conditions": {"warmup_runs": plan["warmup"], "measured_runs_per_workload": plan["runs"],
                       "order": "sequential, one request at a time", "temperature": 0, "stream": True,
                       "endpoint": "http://%s:%d/v1/chat/completions (engine, not through the proxy)"
                                   % (LOOPBACK, context["port"]),
                       "client": "firemine bench, Python http.client on the same machine",
                       "metrics": "TTFT = request sent to first content/reasoning token; decode tok/s = "
                                  "(completion tokens - 1) / (last token - first token); reasoning tokens "
                                  "count as decode tokens; client-side stream timing",
                       "aggregation": "median, p10, p90 (linear interpolation), min, max, mean over measured runs"},
        "exceptions": exceptions,
    }
