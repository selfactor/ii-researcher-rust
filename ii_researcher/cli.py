import asyncio
import logging
import re
import sys
from argparse import ArgumentParser
from html import escape
from pathlib import Path
from tempfile import NamedTemporaryFile


async def _research(*, question, report_type, on_token, is_stream):
    from dotenv import load_dotenv

    load_dotenv()
    from ii_researcher.reasoning.agent import ReasoningAgent
    from ii_researcher.reasoning.builders.report import ReportType

    report_type = ReportType(report_type)
    logging.info(f"Running with report type: {report_type}")
    agent = ReasoningAgent(question=question, report_type=report_type)
    return await agent.run(on_token=on_token, is_stream=is_stream)


async def main(
    question: str,
    save_report: bool = False,
    is_stream: bool = False,
    report_type="basic",
    *,
    research=_research,
):
    """Run research and optionally save the original Markdown report."""

    def on_token(token: str):
        print(token, end="", flush=True)

    result = await research(
        question=question, report_type=report_type, on_token=on_token, is_stream=is_stream,
    )

    # Save the result if requested
    if save_report:
        result_file = re.sub(r"[^a-zA-Z0-9]", "_", question)[:100] + ".md"
        with open(result_file, "w") as f:
            f.write(result)
        logging.info(f"Saved result to {result_file}")

    return result


# AX-CLI-LOCAL-ARTIFACT-CONTENT: Only escaped completed report text and fixed
# markup may enter the HTML. Check: --self-test-artifact success.
def _render_artifact(report: str) -> str:
    return (
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
        '<title>II-Researcher report</title>\n'
        '<style>body{max-width:75ch;margin:2rem auto;padding:0 1rem;font:1rem/1.6 system-ui}'
        'pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit}</style></head>\n'
        f'<body><main><pre>{escape(report)}</pre></main></body></html>\n'
    )


def _write_artifact(report: str) -> Path:
    document = _render_artifact(report)
    path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=Path.cwd(),
            prefix="ii-research-report-", suffix=".html", delete=False,
        ) as file:
            path = Path(file.name)
            file.write(document)
    except (OSError, UnicodeError):
        if path is not None:
            try:
                path.unlink()
            except OSError:
                pass
        raise
    return path


def _run_cli(argv=None, *, research=_research, writer=_write_artifact, publisher=None):
    parser = ArgumentParser(description="AI Research Agent")
    parser.add_argument("--question", required=True, help="The question to research")
    parser.add_argument("--save-report", action="store_true", help="Save the Markdown report")
    parser.add_argument("--stream", action="store_true", help="Stream the result")
    parser.add_argument("--report-type", default="basic", help="Report type")
    parser.add_argument("--no-artifact", action="store_true", help="Skip the local HTML report")
    args = parser.parse_args(argv)
    report = asyncio.run(main(
        question=args.question, save_report=args.save_report, is_stream=args.stream,
        report_type=args.report_type, research=research,
    ))
    if not args.no_artifact:
        try:
            artifact = writer(report)
        except (OSError, UnicodeError):
            print("ii-research: warning: could not save report artifact", file=sys.stderr)
        else:
            print(f"Saved report artifact to {artifact}", file=sys.stderr)
            # AX-CLI-ARTIFACT-LOCAL-FIRST: no default transport; pass only the
            # completed HTML, and never make saved output depend on publishing.
            if publisher is not None:
                try:
                    publisher(Path(artifact).read_bytes())
                except (OSError, UnicodeError):
                    print("ii-research: warning: could not publish report artifact", file=sys.stderr)
    return 0


def make_private_report_publisher(request):
    """Build a publisher from an explicitly supplied requester; no default transport.

    The requester returns decoded objects and raises OSError on request failure.
    """
    base = "/api/artifacts"
    title = "II-Researcher report"
    repo = "selfactor/ii-researcher-rust"

    def matches(actual, expected):
        return isinstance(actual, dict) and all(
            key in actual and type(actual[key]) is type(value) and actual[key] == value
            for key, value in expected.items()
        )

    def publish(html: bytes):
        report_html = html.decode("utf-8")
        # AX-CLI-PRIVATE-REPORT-PROTOCOL: send only fixed metadata until
        # the same empty private record and the caller's grant are verified.
        created = request("POST", base, {"kind": "report", "title": title, "repo": repo})
        artifact_hash = created.get("hash") if isinstance(created, dict) else None
        if not isinstance(artifact_hash, str) or not re.fullmatch(r"[0-9a-f]{7}", artifact_hash):
            raise OSError("invalid artifact creation receipt")
        path = f"{base}/{artifact_hash}"
        identity = {"hash": artifact_hash, "kind": "report", "visibility": "private"}
        if not matches(request("GET", path), {**identity, "title": title, "repo_slug": repo, "latest_version": None}):
            raise OSError("private empty report not verified")
        if not matches(request("GET", path + "/report-publish-grant"), {**identity, "can_publish": True}):
            raise OSError("private report publish grant not verified")
        request("POST", path + "/versions", {"html": report_html, "report_only": True})

    return publish


def _artifact_self_test(case):
    import os
    import unittest
    from contextlib import redirect_stderr, redirect_stdout
    from io import StringIO
    from tempfile import TemporaryDirectory
    from unittest.mock import Mock, call

    report = "fixture <script>"
    expected_html = b'''<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>II-Researcher report</title>
<style>body{max-width:75ch;margin:2rem auto;padding:0 1rem;font:1rem/1.6 system-ui}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit}</style></head>
<body><main><pre>fixture &lt;script&gt;</pre></main></body></html>
'''
    question = "PRIVATE_FIXTURE_QUESTION"
    readback = {"hash": "abc1234", "kind": "report", "title": "II-Researcher report",
                "repo_slug": "selfactor/ii-researcher-rust", "visibility": "private", "latest_version": None}
    grant = {"hash": "abc1234", "kind": "report", "visibility": "private", "can_publish": True}
    protocol_calls = [
        call("POST", "/api/artifacts", {"kind": "report", "title": "II-Researcher report",
                                       "repo": "selfactor/ii-researcher-rust"}),
        call("GET", "/api/artifacts/abc1234"),
        call("GET", "/api/artifacts/abc1234/report-publish-grant"),
        call("POST", "/api/artifacts/abc1234/versions", {"report_only": True, "html": expected_html.decode()}),
    ]
    research_modules = {
        "dotenv", "ii_researcher.reasoning.agent", "ii_researcher.reasoning.builders.report",
    }

    async def fake_research(*, question, report_type, on_token, is_stream):
        if is_stream:
            on_token(report)
        return report

    async def failed_research(**kwargs):
        raise RuntimeError("fixture failure")

    class ArtifactFixtures(unittest.TestCase):
        def setUp(self):
            self.assertTrue(research_modules.isdisjoint(sys.modules))
            directory = TemporaryDirectory()
            self.addCleanup(directory.cleanup)
            self.addCleanup(os.chdir, os.getcwd())
            os.chdir(directory.name)
            self.addCleanup(lambda: self.assertTrue(research_modules.isdisjoint(sys.modules)))
            self.args = ["--question", question, "--stream", "--save-report"]
            self.stdout, self.stderr = StringIO(), StringIO()

        def invoke(self, *flags, **kwargs):
            with redirect_stdout(self.stdout), redirect_stderr(self.stderr):
                return _run_cli([*self.args, *flags], **kwargs)

        def check_local_output(self):
            self.assertEqual(self.stdout.getvalue(), report)
            self.assertEqual(Path(question + ".md").read_bytes(), report.encode("utf-8"))

        def check_html(self):
            (artifact,) = Path(".").glob("*.html")
            self.assertEqual(artifact.read_bytes(), expected_html)
            self.assertNotIn(question, artifact.name)
            return artifact

        def test_success(self):
            self.assertEqual(self.invoke(research=fake_research), 0)
            self.check_local_output()
            self.check_html()

        def test_publisher_success(self):
            def receive(html):
                self.check_local_output()
                self.assertEqual(html, self.check_html().read_bytes())

            publisher = Mock(side_effect=receive)
            self.assertEqual(self.invoke(research=fake_research, publisher=publisher), 0)
            publisher.assert_called_once_with(expected_html)

        def check_protocol(self, responses, count, denied=False):
            requester = Mock(side_effect=responses)
            with TemporaryDirectory() as directory:
                cwd, self.stdout, self.stderr = Path.cwd(), StringIO(), StringIO()
                try:
                    os.chdir(directory)
                    publisher = make_private_report_publisher(requester)
                    self.assertEqual(self.invoke(research=fake_research, publisher=publisher), 0)
                    self.check_local_output()
                    artifact = self.check_html()
                    warning = "ii-research: warning: could not publish report artifact\n" if denied else ""
                    self.assertEqual(self.stderr.getvalue(), f"Saved report artifact to {artifact.resolve()}\n" + warning)
                    self.assertEqual(requester.call_args_list, protocol_calls[:count])
                finally:
                    os.chdir(cwd)

        def test_private_report_sequence(self):
            self.check_protocol([{"hash": "abc1234"}, readback, grant, {}], 4)

        def test_invalid_create_receipt(self):
            for receipt in ({}, {"hash": "../abc1234"}, {"hash": " abc1234"}, {"hash": 1234567}):
                with self.subTest(receipt=receipt):
                    self.check_protocol([receipt], 1, denied=True)

        def test_invalid_readback(self):
            wrong = dict(hash="def5678", kind="mockup", title="Alternate", repo_slug="other/repo",
                         visibility="org", latest_version="1.0")
            for key, value in wrong.items():
                with self.subTest(key=key, case="missing"):
                    self.check_protocol([{"hash": "abc1234"}, {k: v for k, v in readback.items() if k != key}], 2, denied=True)
                with self.subTest(key=key, case="wrong"):
                    self.check_protocol([{"hash": "abc1234"}, {**readback, key: value}], 2, denied=True)

        def test_invalid_grant(self):
            wrong = dict(hash="def5678", kind="mockup", visibility="org", can_publish=1)
            for key, value in wrong.items():
                with self.subTest(key=key, case="missing"):
                    self.check_protocol([{"hash": "abc1234"}, readback, {k: v for k, v in grant.items() if k != key}], 3, denied=True)
                with self.subTest(key=key, case="wrong"):
                    self.check_protocol([{"hash": "abc1234"}, readback, {**grant, key: value}], 3, denied=True)

        def test_publisher_failed(self):
            publisher = Mock(side_effect=OSError("private fixture diagnostic"))
            self.assertEqual(self.invoke(research=fake_research, publisher=publisher), 0)
            publisher.assert_called_once_with(expected_html)
            self.check_local_output()
            self.check_html()
            self.assertEqual(self.stderr.getvalue().splitlines()[1:], [
                "ii-research: warning: could not publish report artifact",
            ])

        def test_publisher_default(self):
            self.assertEqual(self.invoke(research=fake_research), 0)
            self.check_local_output()
            artifact = self.check_html()
            self.assertEqual(self.stderr.getvalue(), f"Saved report artifact to {artifact.resolve()}\n")

        def test_completed_report_only(self):
            def receive(value):
                self.assertEqual(value, report)
                self.check_local_output()  # The sink runs after stdout and Markdown output.
                return "fixture-receipt"

            writer = Mock(side_effect=receive)
            self.assertEqual(self.invoke(research=fake_research, writer=writer), 0)
            writer.assert_called_once_with(report)
            self.assertEqual(self.stderr.getvalue(), "Saved report artifact to fixture-receipt\n")

        def test_disabled(self):
            writer = Mock()
            publisher = Mock()
            self.assertEqual(self.invoke("--no-artifact", research=fake_research, writer=writer, publisher=publisher), 0)
            self.check_local_output()
            writer.assert_not_called()
            publisher.assert_not_called()
            self.assertEqual(self.stderr.getvalue(), "")
            self.assertEqual(list(Path(".").glob("*.html")), [])

        def test_failed_research(self):
            writer = Mock()
            publisher = Mock()
            with self.assertRaisesRegex(RuntimeError, "fixture failure"):
                self.invoke(research=failed_research, writer=writer, publisher=publisher)
            writer.assert_not_called()
            publisher.assert_not_called()
            self.assertEqual(self.stdout.getvalue(), "")
            self.assertEqual(list(Path(".").iterdir()), [])

        def test_failed_writer(self):
            writer = Mock(side_effect=OSError("fixture writer failure"))
            publisher = Mock()
            self.assertEqual(self.invoke(research=fake_research, writer=writer, publisher=publisher), 0)
            self.check_local_output()
            writer.assert_called_once_with(report)
            publisher.assert_not_called()
            self.assertEqual(self.stderr.getvalue(), "ii-research: warning: could not save report artifact\n")
            self.assertEqual(list(Path(".").glob("*.html")), [])

    tests = {
        "success": ["test_success", "test_completed_report_only", "test_publisher_success", "test_private_report_sequence"],
        "other": ["test_disabled", "test_failed_research", "test_failed_writer", "test_publisher_failed",
                  "test_publisher_default", "test_invalid_create_receipt", "test_invalid_readback", "test_invalid_grant"],
    }
    suite = unittest.TestSuite(ArtifactFixtures(name) for name in tests[case])
    return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1


def _launcher_review_self_test():
    """Print the tested launcher proposal; this mode never installs it.

    Activation requires a released report-only API, an authenticated requester
    for the actual iTerm caller, exact private readback and producer grant, and
    separately authorized launcher installation. The legacy publisher is not
    a fallback: it can send provenance and a thumbnail.
    """
    import os
    from contextlib import redirect_stderr, redirect_stdout
    from difflib import unified_diff
    from hashlib import sha256
    from io import StringIO
    from tempfile import TemporaryDirectory
    from types import ModuleType
    from unittest.mock import Mock, call, patch

    if not __debug__:
        raise RuntimeError("launcher review requires assertions")
    installed = Path("/Users/stoked/.local/bin/ii-research")
    baseline = installed.read_bytes()
    assert sha256(baseline).hexdigest() == "a5d64eaec68dffe6c862dfaf18e4c33902f0d155d1610e3808e73d3bb6d67968"
    original = baseline.decode("utf-8")
    source = original
    changes = (
        ('    output = parser.add_mutually_exclusive_group()',
         '    parser.add_argument("--no-artifact", action="store_true", help="Skip local HTML and publication")\n'
         '    output = parser.add_mutually_exclusive_group()'),
        ('def main():', 'def main(*, publisher=None):'),
        ('    from ii_researcher.cli import main as research',
         '    from ii_researcher.cli import main as research, _write_artifact'),
        ('        print(f"Saved report to {output.resolve()}", file=sys.stderr)\n',
         '''        print(f"Saved report to {output.resolve()}", file=sys.stderr)
    if not args.no_artifact:
        try:
            artifact = _write_artifact(report)
        except (OSError, UnicodeError):
            print("ii-research: warning: could not save report artifact", file=sys.stderr)
        else:
            print(f"Saved report artifact to {artifact}", file=sys.stderr)
            if publisher is not None:
                try:
                    publisher(artifact.read_bytes())
                except (OSError, UnicodeError):
                    print("ii-research: warning: could not publish report artifact", file=sys.stderr)
'''),
    )
    for old, new in changes:
        assert source.count(old) == 1
        source = source.replace(old, new, 1)

    def offline(event, _args):
        if event in {"socket.connect", "socket.getaddrinfo", "os.exec", "os.system", "os.posix_spawn", "subprocess.Popen"}:
            raise AssertionError(f"offline fixture blocked {event}")

    sys.addaudithook(offline)
    for event in ("socket.connect", "subprocess.Popen"):
        try:
            sys.audit(event)
        except AssertionError:
            pass
        else:
            raise AssertionError(f"audit fence missing: {event}")

    report = "Résumé <script> & notes\n"
    question = "FIXTURE_PRIVATE_QUERY"
    streamed = "synthetic streamed fragment"
    warning = "ii-research: warning: could not publish report artifact"
    path = "/api/artifacts/abc1234"
    identity = {"hash": "abc1234", "kind": "report", "visibility": "private"}
    meta = {"kind": "report", "title": "II-Researcher report", "repo": "selfactor/ii-researcher-rust"}
    readback = {**identity, "title": meta["title"], "repo_slug": meta["repo"], "latest_version": None}
    preflight = [call("POST", "/api/artifacts", meta), call("GET", path), call("GET", path + "/report-publish-grant")]

    def module(name, **bindings):
        result = ModuleType(name)
        result.__dict__.update(bindings)
        return result

    # AX-CLI-OFFLINE-LAUNCHER-REVIEW: only this fixture executes the proposal;
    # normal execution and the installed launcher remain untouched.
    def check(name, argv, *, publish=None, output=None, existing=False, race=False, rc=0, opt_out=False):
        with TemporaryDirectory(prefix="ii-launcher-review-") as tmp:
            root = Path(tmp).resolve()
            repo, work = root / "checkout", root / "run"
            venv = repo / ".venv"
            (venv / "bin").mkdir(parents=True)
            (venv / "bin" / "python").touch()
            (repo / "ii_researcher").mkdir()
            (repo / "ii_researcher" / "cli.py").touch()
            work.mkdir()
            dest = work / output if output else None
            if existing:
                assert dest is not None
                dest.write_bytes(b"original")
            seen = []
            dotenv = Mock()
            writer = Mock(wraps=_write_artifact)

            async def research(prompt, **options):
                seen.append(prompt)
                if options["is_stream"]:
                    print(streamed, end="")
                if race:
                    assert dest is not None
                    dest.write_bytes(b"late writer")
                return report

            def response(method, url, *payload):
                if url == path + "/versions":
                    [saved] = work.glob("ii-research-report-*.html")
                    assert payload[0]["html"].encode("utf-8") == saved.read_bytes()
                return {("POST", "/api/artifacts"): {"hash": "abc1234"}, ("GET", path): readback,
                        ("GET", path + "/report-publish-grant"): {**identity, "can_publish": publish != "refusal"},
                        ("POST", path + "/versions"): {}}[(method, url)]

            requester = Mock(side_effect=response)
            publisher = make_private_report_publisher(requester)
            modules = {
                "dotenv": module("dotenv", load_dotenv=dotenv),
                "ii_researcher.cli": module("ii_researcher.cli", main=research, _write_artifact=writer),
                "ii_researcher.reasoning.builders.report": module("ii_researcher.reasoning.builders.report", ReportType=str),
            }
            stdout, stderr = StringIO(), StringIO()
            entry = str(root / "ii-research-candidate")
            args = [entry, "--repo", str(repo), *argv] + (["--output", str(dest)] if dest else [])
            namespace = {"__name__": "__main__" if publish is None else "review_candidate", "__file__": entry}
            cwd, status = Path.cwd(), 0
            try:
                os.chdir(work)
                with patch.dict(sys.modules, modules), patch.object(sys, "prefix", str(venv)), \
                        patch.object(sys, "path", sys.path[:]), patch.object(sys, "argv", args), \
                        patch.object(sys, "stdin", StringIO(question)), redirect_stdout(stdout), redirect_stderr(stderr):
                    try:
                        exec(compile(source, entry, "exec"), namespace)
                        if publish is not None:
                            launch = namespace["main"]
                            assert callable(launch)
                            launch(publisher=publisher)
                    except SystemExit as error:
                        status = error.code
            finally:
                os.chdir(cwd)
            assert status == rc, (name, status)
            expected_stdout = "" if existing else (report if "--no-stream" in argv else streamed) + "\n"
            assert stdout.getvalue() == expected_stdout, name
            assert seen == ([] if existing else [question]), name
            assert dotenv.call_args_list == ([] if existing else [call(repo / ".env")]), name
            if dest:
                assert dest.read_bytes() == (b"original" if existing else b"late writer" if race else report.encode("utf-8"))
            else:
                assert not list(work.rglob("*.md"))
            artifacts = list(work.glob("*.html"))
            if opt_out or rc:
                assert not artifacts
                writer.assert_not_called()
                requester.assert_not_called()
            else:
                [html] = artifacts
                raw = html.read_bytes()
                assert "<pre>Résumé &lt;script&gt; &amp; notes\n</pre>".encode("utf-8") in raw
                assert question.encode() not in raw and streamed.encode() not in raw
                assert html.stat().st_mode & 0o777 == 0o600
                writer.assert_called_once_with(report)
                if publish == "success":
                    assert requester.call_args_list == preflight + [
                        call("POST", path + "/versions", {"html": raw.decode("utf-8"), "report_only": True}),
                    ]
                elif publish == "refusal":
                    assert requester.call_args_list == preflight
                else:
                    requester.assert_not_called()
            assert stderr.getvalue().splitlines().count(warning) == int(publish == "refusal")
            return f"PASS {name} exit={status} html={len(artifacts)} stub_requests={requester.call_count}"

    results = [
        check("default", [question]),
        check("stub_publish_success", [question], publish="success"),
        check("opt_out", [question, "--no-artifact"], publish="success", opt_out=True),
        check("nested_output", ["-f", "-", "--no-stream"], output="nested/path/report.md"),
        check("existing_file", [question], output="existing.md", existing=True, rc=2),
        check("late_output_race", [question], output="late.md", race=True, rc=1),
        check("publisher_refusal", [question, "--no-stream"], publish="refusal", output="nested/report.md"),
    ]
    assert installed.read_bytes() == baseline
    proposal = "".join(unified_diff(original.splitlines(keepends=True), source.splitlines(keepends=True),
                                    fromfile="ii-research.installed", tofile="ii-research.review"))
    assert proposal.startswith("--- ii-research.installed\n") and "--no-artifact" in proposal
    print(f"baseline_sha256={sha256(baseline).hexdigest()}\ncandidate_sha256={sha256(source.encode()).hexdigest()}")
    print("\n".join(results + ["PASS installed launcher byte-identical; audit fence active", proposal]), end="")
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test-artifact", "launcher-review"]:
        raise SystemExit(_launcher_review_self_test())
    if len(sys.argv) == 3 and sys.argv[1] == "--self-test-artifact" and sys.argv[2] in {"success", "other"}:
        raise SystemExit(_artifact_self_test(sys.argv[2]))
    raise SystemExit(_run_cli())
