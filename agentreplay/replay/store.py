"""Recorded-call matching for replay (CLAUDE.md §3.4).

Keys recorded LLM-call spans by call site and matches live calls against
recorded calls: fingerprint match first, falling back to the next
not-yet-consumed call in original recorded order.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from ..fingerprint import compute_fingerprint

_REPLAYABLE_SPAN_TYPES = {"llm", "tool"}


@dataclass
class RecordedCall:
    """One recorded llm/tool span, as seen by the replay matcher."""

    span_id: str
    name: str
    sequence: int
    fingerprint: str
    input: dict
    output: Optional[Any]
    error: Optional[dict]
    consumed: bool = field(default=False)


class CallSiteQueue:
    """Recorded calls for one call site, in original recorded order."""

    def __init__(self, calls: List[RecordedCall]) -> None:
        self._calls = calls

    def resolve(self, request_fingerprint: str) -> Optional[RecordedCall]:
        # Prefer a fingerprint match, even if calls arrive out of order.
        for call in self._calls:
            if not call.consumed and call.fingerprint == request_fingerprint:
                call.consumed = True
                return call
        # Preserve the existing sequence fallback.
        for call in self._calls:
            if not call.consumed:
                call.consumed = True
                return call
        return None

    def __len__(self) -> int:
        return len(self._calls)

    def remaining(self) -> int:
        return sum(1 for call in self._calls if not call.consumed)

    def consumed_count(self) -> int:
        return sum(1 for call in self._calls if call.consumed)

    def any_consumed(self) -> bool:
        return any(call.consumed for call in self._calls)

    def last_request(self) -> Optional[dict]:
        """Return the most recently recorded request, regardless of consumed state."""
        return self._calls[-1].input if self._calls else None


def _coerce_span(raw: Any, index: int) -> dict:
    """Accept a Span, Span.to_dict(), or ingest-API span dictionary."""
    if isinstance(raw, dict):
        data = raw
    else:
        to_dict = getattr(raw, "to_dict", None)
        if not callable(to_dict):
            raise ValueError(
                f"invalid trace at spans[{index}]: expected a Span or span object, "
                f"got {type(raw).__name__}"
            )
        data = to_dict()

    if not isinstance(data, dict):
        raise ValueError(
            f"invalid trace at spans[{index}]: Span.to_dict() must return an object"
        )
    return data


def _validate_replayable_span(data: dict, index: int, span_type: str) -> None:
    """Validate fields accessed directly by the replay matcher."""
    actual_type = data.get("type")
    if actual_type is not None and not isinstance(actual_type, str):
        raise ValueError(
            f"invalid trace at spans[{index}].type: expected a string"
        )
    # Validate every replayable span in the trace, not only the span type
    # this RecordedRun instance indexes. A trace may be indexed more than once
    # (for example, once for LLM calls and once for policy metadata).
    if actual_type not in _REPLAYABLE_SPAN_TYPES:
        return

    location = f"spans[{index}]"
    for field_name in ("id", "name", "fingerprint"):
        value = data.get(field_name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"invalid replayable span at {location}: "
                f"'{field_name}' must be a non-empty string"
            )

    input_value = data.get("input")
    if input_value is not None and not isinstance(input_value, dict):
        raise ValueError(
            f"invalid replayable span at {location}.input: expected an object"
        )

    error_value = data.get("error")
    if error_value is not None and not isinstance(error_value, dict):
        raise ValueError(
            f"invalid replayable span at {location}.error: expected an object or null"
        )

    started_at = data.get("started_at")
    if started_at is not None and not isinstance(started_at, str):
        raise ValueError(
            f"invalid replayable span at {location}.started_at: "
            "expected a string or null"
        )


class RecordedRun:
    """A loaded trace (or subset of it), grouped into per-call-site queues.

    span_type selects which span kind this run indexes.
    """

    def __init__(self, spans: List[Any], span_type: str = "llm") -> None:
        if not isinstance(spans, list):
            raise ValueError(
                f"invalid trace: spans must be a list, got {type(spans).__name__}"
            )
        coerced = []
        for index, raw in enumerate(spans):
            data = _coerce_span(raw, index)
            _validate_replayable_span(data, index, span_type)
            coerced.append(data)

        matching_spans = [s for s in coerced if s.get("type") == span_type]
        # Span.to_dict() emits ISO-8601 strings, so lexical order is chronological.
        matching_spans.sort(key=lambda s: s.get("started_at") or "")

        per_site: Dict[str, List[RecordedCall]] = {}
        for data in matching_spans:
            name = data["name"]
            calls = per_site.setdefault(name, [])
            calls.append(
                RecordedCall(
                    span_id=data["id"],
                    name=name,
                    sequence=len(calls),
                    fingerprint=data["fingerprint"],
                    input=data.get("input") or {},
                    output=data.get("output"),
                    error=data.get("error"),
                )
            )

        self._queues: Dict[str, CallSiteQueue] = {
            name: CallSiteQueue(calls) for name, calls in per_site.items()
        }

    def resolve(self, call_site: str, request_payload: dict) -> Optional[RecordedCall]:
        queue = self._queues.get(call_site)
        if queue is None:
            return None
        fingerprint = compute_fingerprint(request_payload)
        return queue.resolve(fingerprint)

    def call_site_total(self, call_site: str) -> int:
        queue = self._queues.get(call_site)
        return len(queue) if queue is not None else 0

    def last_request(self, call_site: str) -> Optional[dict]:
        """Return the latest recorded request at a call site, or None."""
        queue = self._queues.get(call_site)
        return queue.last_request() if queue is not None else None

    def remaining_count(self) -> int:
        return sum(queue.remaining() for queue in self._queues.values())

    def consumed_count(self) -> int:
        return sum(queue.consumed_count() for queue in self._queues.values())

    def called_sites(self) -> Set[str]:
        return {name for name, queue in self._queues.items() if queue.any_consumed()}
