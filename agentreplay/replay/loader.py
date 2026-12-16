"""Load a recorded trace for replay, from the API or a local JSON file."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Union

import httpx

from .exceptions import TraceFetchError

RUNS_PATH = "/v1/runs"
_REPLAYABLE_SPAN_TYPES = {"llm", "tool"}


def _build_client(timeout: float) -> httpx.Client:
    return httpx.Client(timeout=timeout)


def _validate_trace_data(data: Any, label: str) -> dict:
    """Validate trace structure before replay or fixture generation."""
    if not isinstance(data, dict) or "spans" not in data:
        raise TraceFetchError(
            label,
            f"'{label}' is missing the required 'spans' key "
            "(expected the same shape as GET /v1/runs/{run_id})",
        )

    spans = data["spans"]
    if not isinstance(spans, list):
        raise TraceFetchError(
            label,
            f"invalid trace: 'spans' must be a list, got {type(spans).__name__}",
        )

    for index, span in enumerate(spans):
        location = f"spans[{index}]"
        if not isinstance(span, dict):
            raise TraceFetchError(
                label,
                f"invalid trace at {location}: expected an object, "
                f"got {type(span).__name__}",
            )

        span_type = span.get("type")
        if span_type is None:
            continue
        if not isinstance(span_type, str):
            raise TraceFetchError(
                label,
                f"invalid trace at {location}.type: expected a string",
            )
        if span_type not in _REPLAYABLE_SPAN_TYPES:
            continue

        for field_name in ("id", "name", "fingerprint"):
            value = span.get(field_name)
            if not isinstance(value, str) or not value.strip():
                raise TraceFetchError(
                    label,
                    f"invalid replayable span at {location}: "
                    f"'{field_name}' must be a non-empty string",
                )

        input_value = span.get("input")
        if input_value is not None and not isinstance(input_value, dict):
            raise TraceFetchError(
                label,
                f"invalid replayable span at {location}.input: expected an object",
            )

        error_value = span.get("error")
        if error_value is not None and not isinstance(error_value, dict):
            raise TraceFetchError(
                label,
                f"invalid replayable span at {location}.error: expected an object or null",
            )

        started_at = span.get("started_at")
        if started_at is not None and not isinstance(started_at, str):
            raise TraceFetchError(
                label,
                f"invalid replayable span at {location}.started_at: "
                "expected a string or null",
            )

    return data


def fetch_run(run_id: str, *, endpoint: str, api_key: str, timeout: float = 30.0) -> dict:
    """Fetch a run and validate its trace structure."""
    url = f"{endpoint.rstrip('/')}{RUNS_PATH}/{run_id}"
    client = _build_client(timeout)
    try:
        response = client.get(url, headers={"Authorization": f"Bearer {api_key}"})
    except httpx.RequestError as exc:
        raise TraceFetchError(run_id, f"network error contacting {endpoint}: {exc}") from exc
    finally:
        client.close()

    if response.status_code == 401:
        raise TraceFetchError(run_id, "401 Unauthorized — check the API key")
    if response.status_code == 404:
        raise TraceFetchError(run_id, f"run not found at {endpoint}{RUNS_PATH}/{run_id}")
    if response.status_code >= 400:
        raise TraceFetchError(
            run_id, f"ingest API returned {response.status_code}: {response.text[:200]}"
        )

    try:
        data = response.json()
    except ValueError as exc:
        raise TraceFetchError(run_id, f"ingest API returned invalid JSON: {exc}") from exc

    return _validate_trace_data(data, run_id)


def load_run_from_file(path: Union[str, Path]) -> dict:
    """Load and validate a full run export or a minimal {"spans": [...]} file."""
    file_path = Path(path)
    label = str(file_path)

    try:
        text = file_path.read_text()
    except OSError as exc:
        raise TraceFetchError(label, f"could not read trace file '{file_path}': {exc}") from exc

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise TraceFetchError(label, f"'{file_path}' is not valid JSON: {exc}") from exc

    return _validate_trace_data(data, label)
