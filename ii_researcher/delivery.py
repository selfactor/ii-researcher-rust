"""Archive completed ii-research Markdown and publish searchable Brain chunks."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit


HEADING = re.compile(r"^ {0,3}#{1,6}[ \t]+(.+?)\s*#*\s*$", re.MULTILINE)
SOURCE = re.compile(r"\]\((https://[^\s)]+)\)")
NUMERIC_CELL = re.compile(r"-?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?")
REPORT_ID = re.compile(r"[a-f0-9]{64}")
ARTIFACT_HASH = re.compile(r"[a-f0-9]{7}")
VERSION = re.compile(r"[0-9]+\.[0-9]+")
GITHUB_REMOTE = re.compile(r"(?:https://github\.com/|git@github\.com:|ssh://git@github\.com/)([\w.-]+/[\w.-]+)")
CHUNK_BYTES = 6000  # Leave room for the pinned source link under Brain's 8 KiB dataset limit.


class DeliveryError(Exception):
    """A report could not be delivered and can be retried from its checkpoint."""


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _command(arguments, directory, input_text=None):
    try:
        result = subprocess.run(
            arguments, cwd=directory, input=input_text, text=True, encoding="utf-8",
            capture_output=True, check=False, timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise DeliveryError(f"{' '.join(arguments[:3])}: {error.__class__.__name__}") from error
    if result.returncode:
        raise DeliveryError(f"{' '.join(arguments[:3])} exited {result.returncode}")
    return result.stdout


def _self_json(directory, *arguments, input_text=None):
    try:
        return json.loads(_command(["self", *arguments, "--json"], directory, input_text))
    except (ValueError, UnicodeError) as error:
        raise DeliveryError(f"self {' '.join(arguments[:2])}: invalid response") from error


def _workspace(directory):
    for candidate in (directory, Path(__file__).resolve().parents[1]):
        try:
            url = _command(["git", "remote", "get-url", "origin"], candidate).strip()
        except DeliveryError:
            continue
        match = GITHUB_REMOTE.fullmatch(url.removesuffix(".git").rstrip("/"))
        if match:
            return candidate.resolve(), match.group(1).lower()
    raise DeliveryError("no GitHub repository for artifact and Brain delivery")


def _state_root():
    base = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local" / "state"))
    return base / "ii-research" / "delivery"


def _write(path, content):
    # The temporary file is private and the previous checkpoint survives partial writes.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        try:
            temporary.write(content)
            temporary.flush()
            os.fsync(temporary.fileno())
            os.replace(temporary.name, path)
        finally:
            Path(temporary.name).unlink(missing_ok=True)


def _save(directory, state):
    _write(directory / "state.json", json.dumps(state).encode("utf-8"))


@contextmanager
def _locked(directory):
    # ii-research runs in the checkout's macOS/Linux environment.
    import fcntl

    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (directory / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _plain(text):
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    return " ".join(text.replace("**", "").replace("`", "").split())


def _sections(report):
    # Keep delimiters and every source byte, including the report's preamble.
    boundaries = [0, *(heading.start() for heading in HEADING.finditer(report) if heading.start()), len(report)]
    return [report[start:end] for start, end in zip(boundaries, boundaries[1:]) if start < end]


def _table_cells(row):
    return [column.strip() for column in row.strip().strip("|").split("|")]


def _charts(report):
    for section in _sections(report):
        lines = section.splitlines()
        for index, line in enumerate(lines[:-2]):
            if not line.strip().startswith("|") or not lines[index + 1].strip().startswith("|"):
                continue
            columns = _table_cells(line)
            separator = _table_cells(lines[index + 1])
            if len(columns) != 2 or len(separator) != 2 or not all(re.fullmatch(r":?-{3,}:?", cell) for cell in separator):
                continue
            points = []
            for row in lines[index + 2:]:
                if not row.strip().startswith("|"):
                    break
                cells = _table_cells(row)
                if len(cells) != 2 or not NUMERIC_CELL.fullmatch(cells[1]):
                    points.clear()
                    break
                value = float(cells[1].replace(",", ""))
                label = _plain(cells[0])[:140]
                if not label or not math.isfinite(value) or abs(value) > 1e100:
                    points.clear()
                    break
                points.append({"label": label, "value": value})
            if 2 <= len(points) <= 30 and _plain(columns[1]):
                yield {"kind": "bar", "title": _plain(columns[1])[:140], "points": points}


def _presentation(report, question):
    heading = HEADING.search(report)
    title = (_plain(heading[1]) if heading else _plain(question))[:140] or "II-Researcher report"
    findings = []
    for section in _sections(report):
        heading = HEADING.match(section)
        name = _plain(heading[1]) if heading else "Overview"
        if name.casefold() in {"references", "sources", "bibliography"}:
            continue
        body = section[heading.end():] if heading else section
        paragraphs = [paragraph.strip() for paragraph in body.split("\n\n") if paragraph.strip()]
        paragraph = next((item for item in paragraphs if not item.startswith(("|", "```", "---"))), "")
        detail = _plain(paragraph)
        if not detail:
            continue
        if len(detail) > 400:
            detail = detail[:398].rsplit(" ", 1)[0] + "…"
        finding = {"title": name[:140] or "Overview", "detail": detail}
        source = SOURCE.search(body)
        if source and len(source[1]) <= 4096:
            try:
                parsed = urlsplit(source[1])
                if parsed.hostname and not parsed.username and not parsed.password:
                    finding["source"] = source[1]
            except ValueError:
                pass
        findings.append(finding)
        if len(findings) == 6:
            break
    data = {"title": title, "findings": findings or [{"title": title, "detail": _plain(report)[:400]}]}
    charts = []
    for chart in _charts(report):
        charts.append(chart)
        if len(charts) == 4:
            break
    if charts:
        data["charts"] = charts
    return data


def _chunks(report):
    pending = ""
    for section in _sections(report):
        pending += section
        while len(pending.encode("utf-8")) > CHUNK_BYTES:
            prefix = pending.encode("utf-8")[:CHUNK_BYTES].decode("utf-8", errors="ignore")
            newline = prefix.rfind("\n")
            length = newline + 1 if newline > len(prefix) // 2 else len(prefix)
            yield pending[:length]
            pending = pending[length:]
    if pending:
        yield pending


def _records(report, title, url):
    for number, body in enumerate(_chunks(report), 1):
        if not body.strip():
            continue
        record = {
            "id": f"section-{number}", "title": title, "body": body,
            "use_case": f"Read the original II-Researcher report at {url}",
            "triggers": [title], "source_fingerprint": _digest(body.encode("utf-8")),
        }
        record["shape_fingerprint"] = _digest(json.dumps(record, sort_keys=True).encode("utf-8"))
        yield json.dumps(record, ensure_ascii=False)


def _artifact(directory, state, presentation):
    cwd = Path(state["workspace"])
    surface = f"ii-research/{directory.name}"
    if not state.get("artifact"):
        candidates = _self_json(cwd, "artifact", "find", directory.name, "--kind", "research")
        matches = [item for item in candidates if item.get("surface") == surface and item.get("repo_slug") == state["repo"]]
        if len(matches) > 1:
            raise DeliveryError("multiple artifacts match the same report identity")
        artifact = matches[0] if matches else _self_json(
            cwd, "artifact", "create", "--kind", "research", "--title", presentation["title"],
            "--repo", state["repo"], "--surface", surface,
        )
        if artifact.get("visibility") != "private" or not ARTIFACT_HASH.fullmatch(str(artifact.get("hash"))):
            raise DeliveryError("Research artifact receipt did not confirm a private record")
        state["artifact"] = artifact["hash"]
        _save(directory, state)
    if not state.get("url"):
        artifact = _self_json(cwd, "artifact", "get", state["artifact"])
        if artifact.get("kind") != "research" or artifact.get("visibility") != "private" or artifact.get("repo_slug") != state["repo"]:
            raise DeliveryError("checkpoint does not refer to a private Research artifact in this repository")
        if not artifact.get("latest_version"):
            data = directory / "findings.json"
            _write(data, json.dumps(presentation, ensure_ascii=False).encode("utf-8"))
            published = _self_json(
                cwd, "artifact", "publish", state["artifact"], "--data", str(data),
                "--markdown", str(directory / "report.md"),
            )
            artifact.update(url=published.get("url"), latest_version=published.get("version"))
        url, version = artifact.get("url"), artifact.get("latest_version")
        if not isinstance(url, str) or urlsplit(url).scheme != "https" or not VERSION.fullmatch(str(version)):
            raise DeliveryError("missing artifact version or viewer URL")
        state["url"] = f"{url.rstrip('/')}/v/{version}"
        _save(directory, state)


def _index(directory, state, report, title):
    cwd = Path(state["workspace"])
    slug = f"ii-research-{directory.name}"
    if not state.get("indexed"):
        rows = list(_records(report, title, state["url"]))
        staged = _self_json(
            cwd, "brain", "index", slug, "--kind", "dataset", "--stage", "--from", "-",
            input_text="\n".join(rows) + "\n",
        )
        stage_id = staged.get("stage_id")
        if not staged.get("ok") or staged.get("staged") != len(rows) or not REPORT_ID.fullmatch(str(stage_id)):
            raise DeliveryError("Brain did not accept every report section")
        published = _self_json(cwd, "brain", "index", "publish", slug, "--stage-id", stage_id)
        if not published.get("ok"):
            raise DeliveryError("Brain did not publish the staged report")
        state["indexed"] = True
        _save(directory, state)
    # The Brain daemon syncs the published index on its normal cadence.
    # Running a machine-wide sync for every report delays CLI completion.


def _deliver(directory, state):
    report = (directory / "report.md").read_bytes().decode("utf-8")
    presentation = _presentation(report, state["question"])
    _artifact(directory, state, presentation)
    _index(directory, state, report, presentation["title"])
    return state["url"]


def deliver_report(report, question, workspace=None):
    """Deliver one completed report. Destination errors never discard the report."""
    if (
        not report or not report.strip()
        or report.lstrip().startswith("Error generating report:")
        or os.environ.get("II_RESEARCH_LOCAL_ONLY") == "1"
    ):
        return None
    directory = None
    try:
        cwd, repo = _workspace(Path(workspace) if workspace else Path.cwd())
        markdown = report.encode("utf-8")
        identifier = _digest(repo.encode("utf-8") + b"\0" + markdown)
        directory = _state_root() / identifier
        with _locked(directory):
            state_file = directory / "state.json"
            if state_file.exists():
                state = json.loads(state_file.read_text(encoding="utf-8"))
                # Use the calling checkout if the original worktree has been retired.
                state["workspace"] = str(cwd)
                _save(directory, state)
            else:
                state = {"repo": repo, "workspace": str(cwd), "question": question}
                _write(directory / "report.md", markdown)
                _save(directory, state)
            url = _deliver(directory, state)
    except (DeliveryError, OSError, ValueError) as error:
        print(f"ii-research: delivery incomplete: {error}", file=sys.stderr)
        if directory and (directory / "state.json").is_file():
            print(f"Retry in the II-Researcher checkout: python -m ii_researcher.delivery {directory.name}", file=sys.stderr)
        return None
    print(f"Research artifact: {url} (indexed in Brain, cloud sync queued)", file=sys.stderr)
    return url


def main():
    parser = argparse.ArgumentParser(
        description="Retry publication of a completed ii-research report",
        epilog="Set II_RESEARCH_LOCAL_ONLY=1 when running ii-research to keep a report local.",
    )
    parser.add_argument("report_id", help="Report identifier printed by ii-research after a delivery failure")
    args = parser.parse_args()
    if not REPORT_ID.fullmatch(args.report_id):
        parser.error("invalid report identifier")
    directory = _state_root() / args.report_id
    if not (directory / "state.json").is_file():
        parser.error("no saved delivery for this identifier")
    try:
        with _locked(directory):
            state = json.loads((directory / "state.json").read_text(encoding="utf-8"))
            if not Path(state["workspace"]).is_dir():
                cwd, repo = _workspace(Path.cwd())
                if repo != state["repo"]:
                    raise DeliveryError(f"retry from a checkout of {state['repo']}")
                state["workspace"] = str(cwd)
                _save(directory, state)
            print(_deliver(directory, state))
    except (DeliveryError, OSError, ValueError) as error:
        parser.exit(1, f"ii-research: delivery incomplete: {error}\n")


if __name__ == "__main__":
    main()
