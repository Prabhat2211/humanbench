"""Execution of binary-answer evaluation cases across model providers."""
import json
from http.client import IncompleteRead
from urllib.request import urlopen
from urllib.error import HTTPError, URLError

from .providers import build_request, unpack


def evaluate_case(provider, model, credential, prompt, result):
    try:
        request = build_request(provider, model, credential, prompt)
        with urlopen(request, timeout=90) as response:
            version, answer, usage, complete, finish_reason = unpack(provider, json.load(response))
    except HTTPError as error:
        try:
            with error:
                details = json.load(error).get("error", {})
            codes = (details.get("code"), details.get("type"), details.get("status"))
            message = str(details.get("message", "")).lower()
            quota_exhausted = (
                "insufficient_quota" in codes
                or (error.code == 429 and ("limit: 0" in message or "perday" in message))
            )
        except (ValueError, AttributeError, OSError, IncompleteRead):
            quota_exhausted = False
        return {**result, "status": "http_error", "http_status": error.code,
                "quota_exhausted": quota_exhausted}
    except (URLError, OSError, IncompleteRead):
        return {**result, "status": "connection_error"}
    except (ValueError, KeyError, TypeError, AttributeError):
        return {**result, "status": "response_format_error"}

    answer = answer.strip().casefold().removesuffix(".")
    if not complete or answer not in {"yes", "no"}:
        return {**result, "status": "invalid_answer", "model": version, "usage": usage,
                "reason": "incomplete_response" if not complete else "unexpected_format",
                "finish_reason": finish_reason}
    return {**result, "status": "scored", "model": version, "usage": usage,
            "answer": answer, "correct": answer == result["gold"]}
