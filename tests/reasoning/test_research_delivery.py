import json
from pathlib import Path

import pytest

from ii_researcher import delivery


REPORT = "# Delivery fixture\n\nResearch artifact delivery verification.\n\n## Comparison\n\n| Plan | Count |\n| --- | --- |\n| A | 3 |\n| B | 5 |\n"
REPO = "selfactor/ii-researcher-rust"
URL = "https://artifact.example.test/a/bb41c33"


@pytest.fixture
def receiver(tmp_path, monkeypatch):
    monkeypatch.delenv("II_RESEARCH_LOCAL_ONLY", raising=False)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setattr(delivery, "_workspace", lambda cwd: (cwd, REPO))
    calls = []
    archived = {}
    record = {
        "hash": "bb41c33", "visibility": "private", "kind": "research",
        "repo_slug": REPO, "latest_version": None, "url": URL,
    }
    errors = {"brain": True}

    def run(arguments, cwd, input_text=None):
        action = tuple(arguments[1:3])
        calls.append(action)
        if action == ("artifact", "find"):
            return json.dumps([record] if record.get("surface") else [])
        if action == ("artifact", "create"):
            record["surface"] = arguments[arguments.index("--surface") + 1]
            return json.dumps(record)
        if action == ("artifact", "get"):
            return json.dumps(record)
        if action == ("artifact", "publish"):
            archived["markdown"] = Path(arguments[arguments.index("--markdown") + 1]).read_bytes()
            archived["findings"] = json.loads(Path(arguments[arguments.index("--data") + 1]).read_bytes())
            record["latest_version"] = "1.0"
            return json.dumps({"version": "1.0", "url": URL})
        if action == ("brain", "index") and arguments[3] == "publish":
            return '{"ok":true}'
        if action == ("brain", "index"):
            if errors["brain"]:
                raise delivery.DeliveryError("test failure staging Brain")
            archived["rows"] = [json.loads(line) for line in input_text.splitlines()]
            return json.dumps({"ok": True, "staged": len(archived["rows"]), "stage_id": "a" * 64})
        raise AssertionError(arguments)

    monkeypatch.setattr(delivery, "_command", run)
    return calls, archived, errors


def test_retry_reuses_hosted_version_and_preserves_report(receiver, tmp_path):
    calls, archived, errors = receiver
    assert delivery.deliver_report(REPORT, "fixture", tmp_path) is None
    assert archived["markdown"] == REPORT.encode()
    assert [point["value"] for point in archived["findings"]["charts"][0]["points"]] == [3, 5]
    errors["brain"] = False
    expected = f"{URL}/v/1.0"
    assert delivery.deliver_report(REPORT, "fixture", tmp_path) == expected
    assert delivery.deliver_report(REPORT, "fixture", tmp_path) == expected
    assert "".join(row["body"] for row in archived["rows"]) == REPORT
    assert archived["rows"][0]["use_case"].endswith(expected)
    assert calls.count(("artifact", "create")) == 1
    assert calls.count(("artifact", "publish")) == 1
    assert calls.count(("brain", "index")) == 3
    assert ("brain", "sync") not in calls


def test_empty_and_local_only_reports_leave_no_delivery(receiver, tmp_path, monkeypatch):
    calls, _, _ = receiver
    assert delivery.deliver_report("\n", "fixture", tmp_path) is None
    assert delivery.deliver_report("Error generating report: timeout", "fixture", tmp_path) is None
    monkeypatch.setenv("II_RESEARCH_LOCAL_ONLY", "1")
    assert delivery.deliver_report(REPORT, "fixture", tmp_path) is None
    assert not calls
    assert not (tmp_path / "ii-research").exists()


def test_brain_chunks_keep_unicode_and_bound_encoded_size():
    report = "# Test\n\n" + "é🚀⟶" * 10000 + "\n"
    chunks = list(delivery._chunks(report))
    assert "".join(chunks) == report
    assert max(len(chunk.encode()) for chunk in chunks) <= delivery.CHUNK_BYTES
