"""Send one original yes/no item to each HumanBench provider."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

PROMPT = (
    "Statement: Mira packed two pencils before leaving for the library.\n"
    "Does the statement imply that Mira packed pencils? Answer only yes or no."
)
OUTPUT_LIMIT = 256
MODELS = {
    "openai": ("OPENAI_API_KEY", "gpt-6.2-sol"),
    "anthropic": ("ANTHROPIC_API_KEY", "claude-fable-5-2"),
    "gemini": ("GEMINI_API_KEY", "gemini-4-carbon"),
}


def load_credentials(path):
    entries = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            name, separator, value = line.strip().removeprefix("export ").partition("=")
            if separator and name.strip() in {key for key, _ in MODELS.values()}:
                entries[name.strip()] = value.strip().strip("'\"")
    return entries


def build_request(provider, model, credential, prompt=PROMPT):
    headers = {"Content-Type": "application/json"}
    if provider == "openai":
        url = "https://api.openai.com/v1/responses"
        headers["Authorization"] = f"Bearer {credential}"
        payload = {
            "model": model, "input": prompt, "store": False,
            "reasoning": {"effort": "low"}, "max_output_tokens": OUTPUT_LIMIT,
        }
    elif provider == "anthropic":
        url = "https://api.anthropic.com/v1/messages"
        headers.update({"x-api-key": credential, "anthropic-version": "2023-06-01"})
        payload = {
            "model": model, "max_tokens": OUTPUT_LIMIT,
            "output_config": {"effort": "low"},
            "messages": [{"role": "user", "content": prompt}],
        }
    else:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        headers["x-goog-api-key"] = credential
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "maxOutputTokens": OUTPUT_LIMIT,
                "thinkingConfig": {"thinkingLevel": "LOW"},
            },
        }
    return Request(url, data=json.dumps(payload).encode(), headers=headers)


def unpack(provider, data):
    if provider == "openai":
        status = data["status"]
        if status not in ("completed", "incomplete"):
            raise ValueError("OpenAI returned a nonterminal or failed response")
        output = data.get("output", [] if status == "incomplete" else None)
        if not isinstance(output, list):
            raise ValueError("OpenAI response output must be an array")
        blocks = [part for item in output
                  if item["type"] == "message" for part in item["content"]]
        answer = "".join(part["text"] for part in blocks if part["type"] == "output_text")
        reason = (data.get("incomplete_details") or {}).get("reason") or status
        return data.get("model"), answer, data.get("usage"), status == "completed", reason
    if provider == "anthropic":
        reason = data["stop_reason"]
        if not isinstance(reason, str) or not reason:
            raise ValueError("Anthropic did not provide a stop reason")
        answer = "".join(part["text"] for part in data["content"] if part["type"] == "text")
        return data.get("model"), answer, data.get("usage"), reason == "end_turn", reason

    candidate = next(iter(data.get("candidates") or []), None)
    if candidate is None:
        reason = (data.get("promptFeedback") or {}).get("blockReason")
        parts = []
    else:
        reason = candidate.get("finishReason")
        parts = candidate.get("content", {}).get("parts", [])
    if not isinstance(reason, str) or not reason or reason.endswith("_UNSPECIFIED") or reason == "OTHER":
        raise ValueError("Gemini did not provide a recognized completion or block reason")
    answer = "".join(part.get("text", "") for part in parts if not part.get("thought"))
    return data.get("modelVersion"), answer, data.get("usageMetadata"), reason == "STOP", reason


def check(provider, entries):
    key, model = MODELS[provider]
    result = {"provider": provider, "requested_model": model}
    credential = entries.get(key) or os.environ.get(key)
    if not credential:
        return {**result, "status": "missing_key"}
    try:
        with urlopen(build_request(provider, model, credential), timeout=25) as response:
            data = json.load(response)
        version, answer, usage, complete, _ = unpack(provider, data)
    except HTTPError as error:
        result.update(status="http_error", http_status=error.code)
        try:
            details = json.load(error).get("error", {})
        except ValueError:
            return result
        codes = {details.get("code"), details.get("type"), details.get("status")}
        for code in ("insufficient_quota", "rate_limit_exceeded", "RESOURCE_EXHAUSTED"):
            if code in codes:
                result["provider_code"] = code
                break
        message = details.get("message", "").lower()
        if "free_tier" in message and "limit: 0" in message:
            result["quota_hint"] = "zero_free_tier_limit"
        return result
    except (URLError, OSError) as error:
        reason = getattr(error, "reason", error)
        return {**result, "status": "connection_error", "error_type": type(reason).__name__}
    except (KeyError, ValueError, TypeError, AttributeError):
        return {**result, "status": "response_format_error"}

    passed = complete and answer.strip().casefold().removesuffix(".") == "yes"
    return {**result, "status": "passed" if passed else "unexpected_answer",
            "returned_model": version, "usage": usage}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("providers", nargs="*", metavar="PROVIDER",
                        help="Providers to check (openai, anthropic, gemini). Defaults to all.")
    args = parser.parse_args()
    providers = list(dict.fromkeys(args.providers or MODELS))
    for provider in providers:
        if provider not in MODELS:
            parser.error(f"unknown provider: {provider}")
    entries = load_credentials(args.env_file)
    with ThreadPoolExecutor(max_workers=len(providers)) as executor:
        results = list(executor.map(lambda provider: check(provider, entries), providers))
    for result in results:
        print(json.dumps(result))
    return int(any(result["status"] != "passed" for result in results))


if __name__ == "__main__":
    raise SystemExit(main())
