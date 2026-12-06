"""Execution of binary-answer evaluation cases across model providers."""
import json
from urllib.request import urlopen
from urllib.error import HTTPError, URLError

from .providers import build_request, unpack


def evaluate_case(provider, model, credential, prompt, result):
    try:
        request = build_request(provider, model, credential, prompt)
        with urlopen(request, timeout=90) as response:
            version, answer, usage, complete = unpack(provider, json.load(response))
    except HTTPError as error:
        return {**result, "status": "http_error", "http_status": error.code}
    except (URLError, OSError):
        return {**result, "status": "connection_error"}

    answer = answer.strip().casefold().removesuffix(".")
    if not complete or answer not in {"yes", "no"}:
        return {**result, "status": "invalid_answer", "model": version, "usage": usage}
    return {**result, "status": "scored", "model": version, "usage": usage,
            "answer": answer, "correct": answer == result["gold"]}
