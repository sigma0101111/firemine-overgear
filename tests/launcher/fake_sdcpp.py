"""A stand-in for stable-diffusion.cpp's sd-server native job API, for the launcher tests (no GPU).

    python3 fake_sdcpp.py --listen-port P [any other sd-server flag, ignored]

/sdcpp/v1/capabilities answers once it "loaded" (FAKE_SDCPP_LOAD_S seconds after start, its port closed until then
like the real server); POST /sdcpp/v1/vid_gen starts a job that walks through conditioning, sampling (one step per
tick), vae_decode, audio_decode and encoding; GET /sdcpp/v1/jobs/<id> reports it; POST .../cancel cancels it.
FAKE_SDCPP_MODE: ok (default), error (fails while sampling), refuse (400 on submit), slow (0.3 s per step).
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CLIP = b"\x1aE\xdf\xa3fake webm clip"


class FakeSdcpp:
    def __init__(self, mode: str = "ok", steps=None):
        self.mode = mode
        self.steps = steps
        self.jobs = {}
        self.requests = []  # every vid_gen body, for the tests to inspect
        self.lock = threading.Lock()

    def run(self, job_id: str, body: dict) -> None:
        job = self.jobs[job_id]
        steps = self.steps or body["sample_params"]["sample_steps"]
        delay = 0.3 if self.mode == "slow" else 0.02

        def stage(name, completed=None, total=None, unit=None):
            with self.lock:
                job.update(status="generating", progress={"stage": name, "detail": "", "pass": 1, "completed": completed,
                                                          "total": total, "unit": unit})
            time.sleep(delay)

        job["started"] = int(time.time() * 1000)
        stage("conditioning")
        for step in range(steps + 1):
            if job.get("cancel"):
                job.update(status="cancelled", error={"code": "cancelled", "message": "job cancelled by client"})
                return
            if self.mode == "error" and step == 2:
                job.update(status="failed", error={"code": "generation_failed", "message": "generate_video returned no results"})
                return
            stage("sampling", step, steps, "steps")
        stage("vae_decode")
        stage("audio_decode")
        stage("encoding", 0, 1, None)
        payload = CLIP + json.dumps(body, sort_keys=True).encode()
        job.update(status="completed", completed=int(time.time() * 1000),
                   result={"output_format": "webm", "mime_type": "video/webm", "fps": body["fps"],
                           "frame_count": body["video_frames"], "b64_json": base64.b64encode(payload).decode()})


def make_handler(fake: FakeSdcpp):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def reply(self, status: int, payload) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/sdcpp/v1/capabilities":
                self.reply(200, {"model": {"name": "fake"}, "supported_modes": ["vid_gen"], "current_mode": "vid_gen"})
            elif self.path.startswith("/sdcpp/v1/jobs/"):
                job = fake.jobs.get(self.path.rsplit("/", 1)[1])
                if job is None:
                    self.reply(404, {"error": {"code": "not_found", "message": "no such job"}})
                    return
                with fake.lock:
                    self.reply(200, dict(job))
            else:
                self.reply(404, {"error": "not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}")
            if self.path == "/sdcpp/v1/vid_gen":
                fake.requests.append(body)
                if fake.mode == "refuse":
                    self.reply(400, {"error": {"code": "invalid_request", "message": "width must be a multiple of 32"}})
                    return
                job_id = "job_%d" % len(fake.requests)
                fake.jobs[job_id] = {"id": job_id, "kind": "vid_gen", "status": "queued", "created": int(time.time() * 1000),
                                     "started": None, "completed": None, "queue_position": 0, "result": None,
                                     "error": None, "progress": {"stage": "queued"}}
                threading.Thread(target=fake.run, args=(job_id, body), daemon=True).start()
                self.reply(202, {"id": job_id, "kind": "vid_gen", "status": "queued", "poll_url": "/sdcpp/v1/jobs/" + job_id})
            elif self.path.startswith("/sdcpp/v1/jobs/") and self.path.endswith("/cancel"):
                job = fake.jobs.get(self.path.split("/")[-2])
                if job is None:
                    self.reply(404, {"error": {"code": "not_found"}})
                    return
                job["cancel"] = not getattr(fake, "deaf", False)  # deaf: a stop is acknowledged and not obeyed
                self.reply(200, {"id": job["id"], "cancel_requested": True})
            else:
                self.reply(404, {"error": "not found"})

    return Handler


def serve(port: int, fake: FakeSdcpp) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(fake))
    server.daemon_threads = True
    return server


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--listen-port", type=int, required=True)
    args, _ = parser.parse_known_args()
    time.sleep(float(os.environ.get("FAKE_SDCPP_LOAD_S", "0.3")))  # "loading the model": the port opens after
    steps = os.environ.get("FAKE_SDCPP_STEPS")
    fake = FakeSdcpp(os.environ.get("FAKE_SDCPP_MODE", "ok"), int(steps) if steps else None)
    serve(args.listen_port, fake).serve_forever()


if __name__ == "__main__":
    main()
