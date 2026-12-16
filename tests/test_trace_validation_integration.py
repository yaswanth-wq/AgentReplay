from __future__ import annotations

import json

import pytest

from agentreplay.replay.exceptions import TraceFetchError
from agentreplay.replay.runner import replay_run_from_file
from agentreplay.testgen.fixture import generate_fixture_from_file
from agentreplay.testgen.generate import generate_test_from_file


@pytest.mark.parametrize(
    "invalid_span",
    [
        {"type": "llm", "id": "span-1", "name": "chat"},
        {"type": "tool", "id": "tool-1", "fingerprint": "fp"},
    ],
)
def test_offline_replay_rejects_invalid_replayable_spans(tmp_path, invalid_span):
    trace_file = tmp_path / "trace.json"
    trace_file.write_text(json.dumps({"spans": [invalid_span]}))

    with pytest.raises(TraceFetchError, match=r"spans\[0\]"):
        replay_run_from_file(trace_file, "module:main")


def test_offline_fixture_generation_rejects_invalid_spans_before_writing(
    tmp_path, monkeypatch
):
    trace_file = tmp_path / "trace.json"
    trace_file.write_text(
        json.dumps({"spans": [{"type": "tool", "id": "tool-1", "name": "search"}]})
    )
    output_file = tmp_path / "fixture.py"

    with pytest.raises(TraceFetchError, match=r"spans\[0\]"):
        generate_fixture_from_file(trace_file, output_file)

    assert not output_file.exists()


def test_offline_test_generation_rejects_invalid_spans_before_writing(
    tmp_path, monkeypatch
):
    import agentreplay.testgen.generate as generate_module

    monkeypatch.setattr(generate_module, "resolve_entrypoint", lambda spec: lambda: None)
    trace_file = tmp_path / "trace.json"
    trace_file.write_text(
        json.dumps({"spans": [{"type": "llm", "id": "span-1", "name": "chat"}]})
    )
    output_dir = tmp_path / "generated"

    with pytest.raises(TraceFetchError, match=r"spans\[0\]"):
        generate_test_from_file(trace_file, "module:main", output_dir)

    assert not output_dir.exists()
