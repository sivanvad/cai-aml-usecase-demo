"""Shared client for the LLM hosted on Cloudera AI Inference service.

Used by 1b_adverse_media_llm.py and 3_edd_enrichment.py. Calls the endpoint's
OpenAI-compatible chat completions API with `requests`, which the Cloudera AI
runtime already includes.

Configuration (environment variables):
  AML_CAII_BASE_URL    Model endpoint base URL, e.g.
                       https://<domain>/namespaces/serving-default/endpoints/<endpoint-name>/v1
  AML_CAII_MODEL       Model id served by the endpoint, e.g. meta/llama-3.1-8b-instruct
  AML_CAII_API_KEY     CDP token (optional). Falls back to CDP_TOKEN, then to the
                       session token in /tmp/jwt.
  AML_LLM_MAX_WORKERS  Parallel requests (default 4)
"""

import json
import os
import re
import time

import requests

BASE_URL = os.getenv("AML_CAII_BASE_URL", "")
MODEL = os.getenv("AML_CAII_MODEL", "")
REQUEST_TIMEOUT_SECONDS = 90
MAX_ATTEMPTS = 3


def max_workers():
    try:
        return max(1, int(os.getenv("AML_LLM_MAX_WORKERS", "4")))
    except ValueError:
        return 4


def require_config():
    if not BASE_URL or not MODEL:
        raise RuntimeError("Set AML_CAII_BASE_URL and AML_CAII_MODEL to your Cloudera AI Inference endpoint.")


def get_api_key():
    token = os.getenv("AML_CAII_API_KEY") or os.getenv("CDP_TOKEN")
    if token:
        return token
    try:
        with open("/tmp/jwt") as jwt_file:
            return json.load(jwt_file)["access_token"]
    except (OSError, ValueError, KeyError) as error:
        raise RuntimeError(
            "No CDP token found. Set AML_CAII_API_KEY (or CDP_TOKEN), or run inside a "
            "Cloudera AI session where /tmp/jwt is available."
        ) from error


def chat_completions_url():
    url = BASE_URL.rstrip("/")
    return url if url.endswith("/chat/completions") else f"{url}/chat/completions"


def chat(session, api_key, system_prompt, user_prompt, max_tokens=300):
    """Send one chat request and return the reply text. Retries rate limits, server errors and timeouts."""
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    last_error = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = session.post(
                chat_completions_url(), headers=headers, json=payload, timeout=REQUEST_TIMEOUT_SECONDS
            )
            if response.status_code == 429 or response.status_code >= 500:
                raise requests.HTTPError(f"HTTP {response.status_code}: {response.text[:200]}")
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]
        except (requests.RequestException, ValueError, KeyError, IndexError) as error:
            last_error = error
            if attempt < MAX_ATTEMPTS:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"LLM request failed after {MAX_ATTEMPTS} attempts: {last_error}")


def extract_json(content):
    """Return the JSON object in a model reply, tolerating code fences or text around it."""
    match = re.search(r"\{.*\}", content, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object in model reply: {content[:200]!r}")
    return json.loads(match.group(0))


def ask_json(session, api_key, system_prompt, user_prompt, parse, max_tokens=300):
    """Chat, then parse the reply with `parse(dict)`. A reply that fails to parse is retried once."""
    last_error = None
    for _ in range(2):
        content = chat(session, api_key, system_prompt, user_prompt, max_tokens)
        try:
            return parse(extract_json(content))
        except (ValueError, KeyError, TypeError) as error:
            last_error = error
    raise RuntimeError(f"Could not parse the LLM reply: {last_error}")
