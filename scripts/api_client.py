"""A small client for the ModelBench API. Standard library only, so the scripts
in this folder run without installing anything."""

import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

FINAL_STATUSES = {"completed", "failed", "cancelled"}
POLL_SECONDS = 2
REQUEST_TIMEOUT_SECONDS = 60
MAX_RATE_LIMIT_WAITS = 5


class ApiError(RuntimeError):
    pass


def _message(error: urllib.error.HTTPError) -> str:
    try:
        return json.load(error)["error"]
    except (ValueError, KeyError, TypeError):
        return f"HTTP {error.code}"


class Client:
    def __init__(self, base_url: str) -> None:
        self._base_url = f"{base_url.rstrip('/')}/api/v1"
        self._token: str | None = None

    @classmethod
    def from_environment(cls) -> "Client":
        """Signs in with MODELBENCH_EMAIL and MODELBENCH_PASSWORD."""
        email = os.environ.get("MODELBENCH_EMAIL")
        password = os.environ.get("MODELBENCH_PASSWORD")
        if not email or not password:
            raise SystemExit("Set MODELBENCH_EMAIL and MODELBENCH_PASSWORD to an admin account.")
        client = cls(os.environ.get("MODELBENCH_API_URL", "http://127.0.0.1:8000"))
        login = client.post("/auth/login", {"email": email, "password": password})
        client._token = login["access_token"]
        return client

    def request(self, method: str, path: str, body: dict | None = None) -> Any:
        headers = {"Content-Type": "application/json"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        data = json.dumps(body).encode() if body is not None else None
        for _ in range(MAX_RATE_LIMIT_WAITS):
            request = urllib.request.Request(
                self._base_url + path, data=data, headers=headers, method=method
            )
            try:
                with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
                    return json.load(response)["data"]
            except urllib.error.HTTPError as error:
                if error.code == 429:
                    time.sleep(int(error.headers.get("Retry-After", "10")))
                    continue
                raise ApiError(f"{method} {path}: {_message(error)}") from error
        raise ApiError(f"{method} {path}: still rate limited")

    def get(self, path: str) -> Any:
        return self.request("GET", path)

    def post(self, path: str, body: dict) -> Any:
        return self.request("POST", path, body)

    def run(self, path: str, body: dict, label: str) -> str:
        """Starts a run, waits for its end and returns its id."""
        run_id = self.post(path, body)["id"]
        print(f"{label}: started")
        while True:
            state = self.get(f"{path}/{run_id}")
            if state["status"] in FINAL_STATUSES:
                break
            time.sleep(POLL_SECONDS)
        print(f"{label}: {state['status']}")
        if state["status"] != "completed":
            raise ApiError(f"{label} {state['status']}: {state['error_message']}")
        return run_id

    def ensure(
        self, path: str, matches: Callable[[dict], bool], body: dict, create: str = ""
    ) -> str:
        """The id of an existing item, or of a new one made from `body`."""
        found = next((item for item in self.get(path) if matches(item)), None)
        return (found or self.post(create or path.split("?")[0], body))["id"]
