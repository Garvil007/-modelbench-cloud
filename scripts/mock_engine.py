"""A stand-in for a vLLM server, for demos without a model or a GPU.

It speaks the part of the OpenAI API that ModelBench uses and answers with fixed
text at a fixed pace. NOTHING IT PRODUCES SAYS ANYTHING ABOUT A REAL MODEL.
Register it as a demo engine (`is_demo: true`), so that every result is labelled.

    python scripts/mock_engine.py --port 9000
"""

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import islice, repeat

MODEL_NAME = "demo-model"
FIRST_TOKEN_SECONDS = 0.08
TOKEN_SECONDS = 0.01
# More requests than this wait for each other, so load tests have a shape.
CAPACITY = 4
FILLER = "This is sample text from the demo engine, not from a language model.".split()
# Lets the sample dataset show passed and failed examples.
ANSWERS = {
    "What is 17 + 25? Only the number.": "42",
    "What is the capital of Japan? One word.": "Tokyo",
    "How many minutes are in two hours? Only the number.": "120",
    "Spell the word 'cat' backwards. One word.": "tca",
}

_slots = threading.Semaphore(CAPACITY)


def answer_tokens(prompt: str, max_tokens: int) -> list[str]:
    words = ANSWERS[prompt].split() if prompt in ANSWERS else None
    if words is None:
        words = [word for sentence in repeat(FILLER, max_tokens) for word in sentence]
    return [word if i == 0 else f" {word}" for i, word in enumerate(islice(words, max_tokens))]


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args: object) -> None:
        """Keeps the console free of one line per request."""

    def _send_json(self, body: dict, status: int = 200) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path == "/v1/models":
            self._send_json({"data": [{"id": MODEL_NAME}]})
        else:
            self._send_json({"error": "not found"}, 404)

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path != "/v1/chat/completions":
            self._send_json({"error": "not found"}, 404)
            return
        prompt = body["messages"][-1]["content"]
        tokens = answer_tokens(prompt, body.get("max_tokens", 16))
        usage = {"prompt_tokens": len(prompt.split()), "completion_tokens": len(tokens)}
        with _slots:
            time.sleep(FIRST_TOKEN_SECONDS)
            if body.get("stream"):
                self._stream(tokens, usage)
                return
            time.sleep(TOKEN_SECONDS * len(tokens))
        message = {"role": "assistant", "content": "".join(tokens)}
        self._send_json(
            {"choices": [{"message": message, "finish_reason": "stop"}], "usage": usage}
        )

    def _stream(self, tokens: list[str], usage: dict) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        for token in tokens:
            self._event({"choices": [{"delta": {"content": token}}]})
            time.sleep(TOKEN_SECONDS)
        self._event({"choices": [], "usage": usage})
        self.wfile.write(b"data: [DONE]\n\n")

    def _event(self, chunk: dict) -> None:
        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        self.wfile.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9000)
    args = parser.parse_args()
    print(f"Demo engine on http://{args.host}:{args.port}/v1 (sample text, no real model)")
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
