"""M2.5 Step 2: one self-contained HTML report per suite run.

WHAT'S IN IT
    header       suite, start/end time, the exit code and what it means
    summary      one row per case: id, pass^k, pass rate, status counts, number of signals
    per case     its signals (and "path comparison unavailable" when path_comparable is False
                 and the case has >= 2 passed repeats); unsteady_path explains its strict
                 ordered tool-name/argument-hash comparison, then one block per repeat:
                   status, run id, wall time vs model time (sum of its calls' total_ms),
                     model calls (with injected faults noted), tool calls (name, status, result
                     bytes), checks (pass/fail + detail), and for harness_error / crashed / timeout:
                     error and stderr tail in <pre>
    setup        status, duration, run id, model call count, and failure details when present
    judge        M3.3, only when the suite has a judge: a "Judge (shadow)" column in the summary,
                 and per repeat the verdict, its reason, one label per fact, the judge's model
                 and rubric, and a note when the judge and the checks disagree. NOT the quotes
                 or the judge's note: both are text from (or about) the answer, see below.
    NOT in it    the agent's answer. RepeatResult retains stdout only when an agent crashes
                 before making a model call, to expose startup/authentication errors.

SECURITY: THE REPORT SHOWS TEXT THE AGENT CONTROLS (each rule has a test)
    stderr tails, check details (which quote tool names and limits), tool names (from model
    output), error messages. Any of them could contain HTML. The rules:
    1. ESCAPE EVERY DYNAMIC VALUE with html.escape(str(value), quote=True), including numbers
       and ids you "know" are safe: one rule, no exceptions, nothing to remember.
       Build the page from your own fixed markup + escaped values only.
    2. Never put dynamic values inside <script>, <style>, an event attribute (on...), or a
       URL attribute (href/src). This page has no scripts and no links at all.
    3. CSP as a second layer, the first element in <head>:
           <meta http-equiv="Content-Security-Policy"
                 content="default-src 'none'; style-src 'unsafe-inline'">
       No scripts, no images, no fonts, no network requests: even a missed escape can't run
       code or send anything anywhere. The page needs nothing external, so it costs nothing.
    The tests parse your HTML and check that it only contains tags from ALLOWED_TAGS and no
    on* attributes, whatever the agent printed.

WRITING THE FILE
    write_report writes to a temporary file in the same folder, then os.replace()s it onto the
    target: a reader (or a CI artifact upload) never sees a half-written report, and a crash
    leaves the previous report intact. Same idea as atomic migrations, for files.

REPORT FUNCTIONS
`render_report` builds the escaped standalone HTML report, and `write_report` saves it atomically.
"""

from __future__ import annotations

import html
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from arl.harness import CaseScore, RepeatResult, SetupResult
from arl.proxy.record import CallRecord
from arl.signals import CaseSignals, RepeatEvidence, injected_calls
from arl.store import StoredJudgment

ALLOWED_TAGS = frozenset({
    "html", "head", "meta", "title", "style", "body", "header", "main", "section", "h1", "h2",
    "h3", "p", "table", "thead", "tbody", "tr", "th", "td", "ul", "li", "pre", "code", "span",
    "strong", "small", "div", "details", "summary",
})
CSP = "default-src 'none'; style-src 'unsafe-inline'"
EXIT_MEANING = {
    0: "every case passed every valid repeat",
    1: "at least one case failed",
    3: "nothing failed, but some case could not be measured",
    4: "usage error",
}


@dataclass(frozen=True)
class SetupEvidence:
    result: SetupResult
    calls: list[CallRecord]


@dataclass(frozen=True)
class ReportData:
    suite: str  # path or name of the suite file
    started_at: str
    finished_at: str
    exit_code: int
    scores: list[CaseScore]  # in suite order
    evidence: list[RepeatEvidence]  # every repeat of every case
    signals: dict[str, CaseSignals]  # case_id -> its signals
    setup: SetupEvidence | None = None
    judgments: dict[str, StoredJudgment] | None = None  # run_id -> this suite judge's verdict


def judge_counts(judgments: list[StoredJudgment]) -> str:
    verdicts = [j.verdict for j in judgments]
    return ", ".join(f"{v} {verdicts.count(v)}" for v in sorted(set(verdicts))) or "-"


def disagreement(status: str, verdict: str) -> str | None:
    if status == "passed" and verdict == "fail":
        return "The checks passed, but the judge says fail: read this answer."
    if status == "failed" and verdict == "pass":
        return "The checks failed, but the judge says pass: read this answer."
    return None


def injected_note(calls: list[CallRecord]) -> str:
    injections = injected_calls(calls)
    if not injections:
        return ""
    details = ", ".join(
        f"call {number} {description}" for number, description in injections
    )
    return f" ({len(injections)} injected: {details})"


def render_report(data: ReportData) -> str:
    page = [
        "<!DOCTYPE html>",
        "<html><head>",
        f'<meta http-equiv="Content-Security-Policy" content="{esc(CSP)}">',
        '<meta charset="utf-8">',
        f"<title>{esc(data.suite)} - ARL report</title>",
        """
<style>
body { font: 16px system-ui, sans-serif; margin: 2rem auto; max-width: 1000px; padding: 0 1rem; }
table { border-collapse: collapse; width: 100%; }
th, td { border: 1px solid #ccc; padding: .5rem; text-align: left; }
pre { white-space: pre-wrap; overflow-wrap: anywhere; }
section { border-top: 1px solid #aaa; margin-top: 2rem; padding-top: 1rem; }
</style>
""",
        "</head><body><header>",
        f"<h1>ARL report: {esc(data.suite)}</h1>",
        f"<p>Started: {esc(data.started_at)}; finished: {esc(data.finished_at)}</p>",
        (f"<p>Exit code: {esc(data.exit_code)} — "
        f"{esc(EXIT_MEANING.get(data.exit_code, 'unknown'))}</p>"),
        "</header><main>",
    ]

    if data.setup is not None:
        setup = data.setup.result
        setup_status = "ok" if setup.ok else "failed"
        setup_duration = (
            "n/a" if setup.wall_ms is None else f"{setup.wall_ms / 1000:.1f} s"
        )
        page.extend(
            [
                "<section><h2>Setup</h2>",
                (f"<p>Status: {esc(setup_status)}; duration: {esc(setup_duration)}; "
                 f"run ID: {esc(setup.run_id)}; model calls: {esc(len(data.setup.calls))}</p>"),
            ]
        )
        if not setup.ok:
            if setup.error:
                page.append(f"<p>Error: {esc(setup.error)}</p>")
            if setup.stderr_tail:
                page.append(f"<pre>{esc(setup.stderr_tail)}</pre>")
        page.append("</section>")

    judgments = data.judgments or {}
    judged_runs = {
        item.result.run_id: item.result.case_id
        for item in data.evidence
        if item.result.run_id in judgments
    }
    judge_column = "<th>Judge (shadow)</th>" if judged_runs else ""
    page.extend(
        [
            "<section><h2>Summary</h2>",
            ("<table><thead><tr><th>Case</th><th>Pass^k</th><th>Pass rate</th>"
            f"<th>Statuses</th><th>Signals</th>{judge_column}</tr></thead><tbody>"),
        ]
    )

    for score in data.scores:
        case_signals = data.signals.get(score.case_id)
        pass_all = "n/a" if score.pass_all is None else ("yes" if score.pass_all else "no")
        pass_rate = "n/a" if score.pass_rate is None else f"{score.pass_rate:.0%}"
        statuses = ", ".join(
            f"{name} {count}" for name, count in sorted(score.counts.items())
        ) or "none"
        signal_count = len(case_signals.signals) if case_signals else 0
        judge_cell = ""
        if judged_runs:
            case_judgments = [
                judgments[run_id]
                for run_id, case_id in judged_runs.items()
                if case_id == score.case_id
            ]
            judge_cell = f"<td>{esc(judge_counts(case_judgments))}</td>"
        page.append(
            f"<tr><td>{esc(score.case_id)}</td><td>{esc(pass_all)}</td>"
            f"<td>{esc(pass_rate)}</td><td>{esc(statuses)}</td>"
            f"<td>{esc(signal_count)}</td>{judge_cell}</tr>"
        )

    page.append("</tbody></table>")
    if judged_runs:
        page.append(
            "<p>Judge (shadow): an LLM's opinion on each answer, checked by code. It never "
            "changes a status or the exit code, and it can be wrong. Abstain means the judge "
            "gave no usable verdict; skipped means there was nothing to judge.</p>"
        )
    page.append("</section>")

    for score in data.scores:
        case_id = score.case_id
        case_signal_data = data.signals.get(case_id)
        case_evidence = sorted(
            (item for item in data.evidence if item.result.case_id == case_id),
            key=lambda item: item.result.repeat,
        )
        passed_count = sum(item.result.status == "passed" for item in case_evidence)

        page.extend(["<section>", f"<h2>Case: {esc(case_id)}</h2>"])
        if case_signal_data:
            if not case_signal_data.path_comparable and passed_count >= 2:
                page.append("<p>Path comparison unavailable.</p>")
            if case_signal_data.signals:
                if any(signal.kind == "unsteady_path" for signal in case_signal_data.signals):
                    page.append(
                        "<p>Tool-path comparison is strict: tool names, argument hashes, "
                        "and order must all match. Different searches count as different "
                        "paths even if they reach the same file.</p>"
                    )
                page.append("<ul>")
                for signal in case_signal_data.signals:
                    repeat_label = (
                        "" if signal.repeat is None
                        else f" (repeat {signal.repeat})"
                    )
                    page.append(
                        f"<li><strong>{esc(signal.kind)}</strong>"
                        f"{esc(repeat_label)}: {esc(signal.message)}</li>"
                    )
                page.append("</ul>")
            else:
                page.append("<p>No signals.</p>")
        else:
            page.append("<p>No signals.</p>")

        for item in case_evidence:
            result = item.result
            wall = "n/a" if result.wall_ms is None else f"{result.wall_ms / 1000:.1f} s"
            model_ms = sum(call.total_ms for call in item.calls)
            page.extend([
                "<details>",
                f"<summary>Repeat {esc(result.repeat)}: {esc(result.status)}</summary>",
                (f"<p>Run: {esc(result.run_id)}; wall time: {esc(wall)}; "
                f"model time: {esc(f'{model_ms / 1000:.1f} s')}</p>"),
                (f"<p>Model calls: {esc(len(item.calls))}"
                f"{esc(injected_note(item.calls))}; "
                f"tool calls: {esc(len(item.tool_calls))}</p>"),
            ])

            if item.tool_calls:
                page.append("<h3>Tool calls</h3><ul>")
                for tool in item.tool_calls:
                    name = tool.name if tool.name is not None else "unknown"
                    result_bytes = (
                        tool.result_bytes if tool.result_bytes is not None else "unknown"
                    )
                    page.append(
                        f"<li>{esc(name)} — {esc(tool.status)}; "
                        f"{esc(result_bytes)} result bytes</li>"
                    )
                page.append("</ul>")

            judgment = judgments.get(result.run_id)
            if judgment is not None:
                reason = f" — {judgment.reason}" if judgment.reason else ""
                page.append(
                    f"<h3>Judge (shadow)</h3><p><strong>{esc(judgment.verdict)}</strong>"
                    f"{esc(reason)} (model {esc(judgment.judge_model)}, "
                    f"rubric {esc(judgment.rubric_version)})</p>"
                )
                if judgment.labels:
                    page.append("<ul>")
                    for label in judgment.labels:
                        page.append(f"<li>{esc(label.id)}: {esc(label.label)}</li>")
                    page.append("</ul>")
                note = disagreement(result.status, judgment.verdict)
                if note:
                    page.append(f"<p><strong>{esc(note)}</strong></p>")

            if result.checks:
                page.append("<h3>Checks</h3><ul>")
                for check in result.checks:
                    outcome = "passed" if check.passed else "failed"
                    page.append(
                        f"<li><strong>{esc(check.name)}: {esc(outcome)}</strong> — "
                        f"{esc(check.detail)}</li>"
                    )
                page.append("</ul>")

            if result.status in ("harness_error", "crashed", "timeout"):
                if result.error:
                    page.append(f"<p>Error: {esc(result.error)}</p>")
                if result.stderr_tail:
                    page.append(f"<pre>{esc(result.stderr_tail)}</pre>")
            if result.stdout is not None and not item.calls:
                page.append("<h3>Agent stdout before any model call</h3>")
                page.append(f"<pre>{esc(result.stdout)}</pre>")
                if result.stdout_truncated:
                    page.append("<p>stdout was truncated by ARL.</p>")

            page.append("</details>")

        page.append("</section>")

    page.append("</main></body></html>")
    return "".join(page)


def write_report(path: Path, page: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(page)

        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def esc(value: object) -> str:
    """Given: the one escaping function to use for every dynamic value."""
    return html.escape(str(value), quote=True)


_ = (RepeatResult,)
