#!/usr/bin/env python3
"""Deterministic subprocess runtime; exercises real sockets, streaming and signals."""

import argparse
import json
import time
import signal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int)
parser.add_argument("-c", type=int, default=4096)
parser.add_argument("--metrics", action="store_true")
for flag in [
    "-ctk",
    "-ctv",
    "-m",
    "--host",
    "--alias",
    "-b",
    "-ub",
    "-np",
    "-t",
    "-ngl",
    "--mmproj",
    "--media-path",
]:
    parser.add_argument(flag)
args, _ = parser.parse_known_args()
if args.c == 130:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
if args.c == 129:
    raise SystemExit(12)
if args.c == 131:
    time.sleep(0.15)
    print(
        "W [ggml_backend_rpc_buffer_type_alloc_buffer] endpoint: 192.0.2.10:50052, device: 0, size: 960.00 MiB -> failed",
        flush=True,
    )
    print(
        "E llama_init_from_model: failed to initialize the context: failed to allocate buffer for kv cache",
        flush=True,
    )
    print(
        "E common_init: failed to create context with model '/private/models/example.gguf'",
        flush=True,
    )
    raise SystemExit(17)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        if self.path == "/metrics":
            data = (
                (
                    b"llamacpp:prompt_tokens_total 120\n"
                    b"llamacpp:tokens_predicted_total 24\n"
                    b"llamacpp:prompt_tokens_cached_total 13\n"
                    b"llamacpp:prompt_tokens_seconds 80\n"
                    b"llamacpp:predicted_tokens_seconds 12.5\n"
                    b"llamacpp:requests_processing 0\n"
                    b"llamacpp:requests_deferred 0\n"
                )
                if args.metrics
                else b""
            )
            self.send_response(200 if args.metrics else 501)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        data = json.dumps(
            {"modalities": {"vision": bool(args.mmproj)}}
            if self.path == "/props"
            else {"status": "ok"}
        ).encode()
        self.send_response(503 if args.c == 128 else 200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = body["messages"][-1]["content"]
        if isinstance(prompt, list):
            from pathlib import Path

            for p in prompt:
                if p["type"] == "image_url":
                    assert p["image_url"]["url"].startswith("file://")
                    assert (Path(args.media_path) / p["image_url"]["url"][7:]).is_file()
            prompt = next(
                (p["text"] for p in prompt if p["type"] == "text"), "image-request"
            )
        if prompt == "delay-headers":
            time.sleep(5)
        if prompt == "upstream-error":
            self.send_response(500)
            self.send_header("Content-Length", "4")
            self.end_headers()
            self.wfile.write(b"oops")
        elif not body.get("stream"):
            data = json.dumps(
                {"choices": [{"message": {"role": "assistant", "content": "Hello"}}]}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                if prompt == "monitor-live":
                    assert body.get("timings_per_token") and body.get("return_progress")
                    events = [
                        {"prompt_progress": {"processed": 12, "cache": 4, "total": 20}},
                        {
                            "choices": [{"delta": {"reasoning_content": "think"}}],
                            "timings": {"prompt_n": 16, "predicted_n": 3},
                        },
                        {
                            "choices": [{"delta": {"content": "Hello"}}],
                            "timings": {"prompt_n": 16, "predicted_n": 5},
                        },
                        {"timings": {"prompt_n": 16, "predicted_n": 5}},
                    ]
                    for event in events:
                        frame = ("data: " + json.dumps(event) + "\r\n\r\n").encode()
                        # Some engine/proxy combinations split SSE mid-frame.
                        self.wfile.write(frame[:17])
                        self.wfile.flush()
                        time.sleep(0.02)
                        self.wfile.write(frame[17:])
                        self.wfile.flush()
                        time.sleep(0.75)
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    self.close_connection = True
                    return
                for content in ["Hello", " world"]:
                    data = json.dumps({"choices": [{"delta": {"content": content}}]})
                    self.wfile.write(f"data: {data}\n\n".encode())
                    self.wfile.flush()
                    time.sleep(5 if prompt == "stall" else 0.15)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            self.close_connection = True


ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
