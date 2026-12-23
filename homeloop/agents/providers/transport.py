"""HTTP runs outside Isaac's process, which reloads shared Python dependencies."""

import json
import os
import select
import subprocess
import sys
from datetime import datetime, timezone
from time import monotonic, sleep
from urllib.parse import quote, urlsplit

from homeloop import config
from homeloop.errors import ProviderError


class Client:
    def __init__(self, provider, key, base_url, timeout, max_retries):
        url = urlsplit(base_url)
        if url.username or url.password or url.query or url.fragment:
            raise ValueError("base_url must not contain credentials, query parameters, or fragments")
        self.wait_s = timeout * (max_retries + 1) + 60 * max_retries + 10
        self.buffer = b""
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(config.CONFIGS.parent) + os.pathsep + environment.get("PYTHONPATH", "")
        self.process = subprocess.Popen(
            [sys.executable, "-m", "homeloop.agents.providers.transport"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0,
            cwd=config.CONFIGS.parent, env=environment,
        )
        try:
            self.metadata = self.exchange({"provider": provider, "api_key": key, "base_url": base_url,
                                           "timeout": timeout, "max_retries": max_retries})
        except Exception:
            self.close()
            raise

    def exchange(self, value, emit=lambda event: None):
        try:
            pending = memoryview((json.dumps(value, allow_nan=False) + "\n").encode())
            while pending:
                pending = pending[self.process.stdin.write(pending):]
            self.process.stdin.flush()
            deadline = monotonic() + self.wait_s
            while True:
                while b"\n" not in self.buffer:
                    if not select.select([self.process.stdout], [], [], max(0, deadline - monotonic()))[0]:
                        raise ProviderError("WorkerTimeout", message="provider worker exceeded its request deadline")
                    chunk = os.read(self.process.stdout.fileno(), 65536)
                    if not chunk:
                        raise ProviderError("WorkerExited", message="provider worker exited without a response")
                    self.buffer += chunk
                line, self.buffer = self.buffer.split(b"\n", 1)
                response = json.loads(line)
                if "event" in response:
                    emit(response["event"])
                elif "error" in response:
                    raise ProviderError(**response["error"])
                else:
                    return response["result"]
        except (BrokenPipeError, OSError) as error:
            raise ProviderError(type(error).__name__) from error

    def create(self, payload, emit):
        return self.exchange(payload, emit)

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process.stdout.close()


def respond(value):
    print(json.dumps(value, allow_nan=False), flush=True)


def endpoint(provider, base_url, payload, key):
    headers = {}
    if provider == "gemini":
        payload = dict(payload)
        model = payload.pop("model")
        path = f"/models/{quote(model, safe='')}:generateContent"
        headers["x-goog-api-key"] = key
    elif provider == "anthropic":
        path = "/v1/messages"
        headers.update({"x-api-key": key, "anthropic-version": "2023-06-01"})
    else:
        path = "/responses" if provider == "openai" else "/chat/completions"
        headers["Authorization"] = f"Bearer {key}"
    return base_url.rstrip("/") + path, headers, payload


def generate(client, options, payload, emit):
    import httpx

    url, headers, body = endpoint(options["provider"], options["base_url"], payload, options["api_key"])
    for attempt in range(1, options["max_retries"] + 2):
        start = monotonic()
        emit({"kind": "attempt_started", "attempt": attempt,
              "provider_wall_time": datetime.now(timezone.utc).isoformat(), "url": url})
        try:
            response = client.post(url, headers=headers, json=body)
            request_id = next((response.headers[name] for name in ("x-request-id", "request-id", "x-goog-request-id")
                               if name in response.headers), None)
            metadata = {"attempt": attempt, "status": response.status_code, "provider_request_id": request_id,
                        "latency_s": monotonic() - start,
                        "provider_wall_time": datetime.now(timezone.utc).isoformat()}
            if response.is_success:
                try:
                    result = response.json()
                except ValueError as error:
                    emit({"kind": "attempt_failed", **metadata, "error_type": "InvalidJSON",
                          "body": response.text.replace(options["api_key"], "[REDACTED]")})
                    raise ProviderError("InvalidJSON", request_id=request_id) from error
                emit({"kind": "attempt_completed", **metadata})
                return result
            raw = response.text.replace(options["api_key"], "[REDACTED]")
            try:
                details = json.loads(raw).get("error", {})
            except (ValueError, AttributeError):
                details = {}
            if not isinstance(details, dict):
                details = {}
            error = {"error_type": "HTTPError", "status_code": response.status_code,
                     "code": (details.get("metadata") or {}).get("error_type") or details.get("code") or details.get("status") or details.get("type"),
                     "message": details.get("message") or raw, "request_id": request_id}
            retry = response.status_code in (408, 409, 429) or response.status_code >= 500
            emit({"kind": "attempt_failed", **metadata, "error": error, "body": raw})
            delay = min(2 ** (attempt - 1), 30)
            retry_after = response.headers.get("retry-after", "")
            if retry_after.replace(".", "", 1).isdigit():
                delay = min(float(retry_after), 60)
        except (httpx.TransportError, ValueError) as failure:
            error = {"error_type": type(failure).__name__,
                     "message": str(failure).replace(options["api_key"], "[REDACTED]")}
            retry = isinstance(failure, httpx.TransportError)
            delay = min(2 ** (attempt - 1), 30)
            emit({"kind": "attempt_failed", "attempt": attempt, "error": error,
                  "latency_s": monotonic() - start})
        if not retry or attempt > options["max_retries"]:
            raise ProviderError(**error)
        emit({"kind": "retry_scheduled", "attempt": attempt, "delay_s": delay})
        sleep(delay)


def serve():
    import httpx

    try:
        options = json.loads(sys.stdin.readline())
        with httpx.Client(timeout=options["timeout"]) as client:
            respond({"result": {"httpx": httpx.__version__, "python": sys.version,
                                "endpoint": options["base_url"], "provider": options["provider"]}})
            for line in sys.stdin:
                try:
                    result = generate(client, options, json.loads(line), lambda event: respond({"event": event}))
                    respond({"result": result})
                except ProviderError as error:
                    respond({"error": {"error_type": error.error_type, "status_code": error.status_code,
                                       "code": error.code, "message": str(error), "request_id": error.request_id}})
                except Exception as error:
                    respond({"error": {"error_type": type(error).__name__}})
    except Exception as error:
        respond({"error": {"error_type": type(error).__name__}})


if __name__ == "__main__":
    serve()
