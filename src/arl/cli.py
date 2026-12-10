"""M2.4 Step 3c: `arl run suite.yaml`, the command you (and CI) actually type.

    uv run arl run evals/suites/pulse.yaml --db traces/arl.db
    uv run arl run evals/suites/pulse.yaml --case percentile-explain --repeats 1

WHAT IT DOES
    1. load the suite (SuiteError -> exit 4) and the HMAC key (OSError/ValueError -> exit 4)
    2. start the proxy INSIDE this process (create_app + start_proxy), so the runner can read
       app.state.inflight directly, and open its own TraceStore on the same database file
    3. for every case, for every repeat: run_repeat(...), printing one progress line each
    4. stop the proxy (in a `finally`: also on Ctrl-C or an error), score every case, print the table
    5. return the exit code

EXIT CODES (same idea as pytest's; CI acts on them)
    0  every case passed every valid repeat
    1  at least one case failed (some valid repeat was failed / timeout / crashed)
    3  nothing failed, but some case could not be measured (valid == 0: only harness errors)
    4  usage error: bad suite file, unreadable key
    If there are both failures and unmeasured cases: 1 (a failure is real evidence).

COMMAND FUNCTIONS
`exit_code` maps suite results to process exit codes, `format_table` presents scores, `run_suite`
executes the suite, and `main` parses arguments and returns the exit code.
"""

from __future__ import annotations

import argparse
import asyncio
import sqlite3
import sys
from collections.abc import Callable
from pathlib import Path

import httpx

from arl.egress import EgressGuard
from arl.harness import (
    CaseScore,
    RepeatResult,
    SetupFailed,
    SetupResult,
    now_iso,
    run_repeat,
    run_setup,
    score_case,
    start_proxy,
    stop_proxy,
)
from arl.proxy.app import create_app
from arl.proxy.tools import load_or_create_key
from arl.proxy.upstream import UpstreamUnreachable, check_upstream, probe_upstream
from arl.report import (
    ReportData,
    SetupEvidence,
    render_report,
    write_report,
)
from arl.signals import RepeatEvidence, case_signals
from arl.store import TraceStore
from arl.suite import Suite, load_suite

EXIT_OK, EXIT_FAILED, EXIT_UNMEASURED, EXIT_USAGE = 0, 1, 3, 4


def exit_code(scores: list[CaseScore]) -> int:
    if any(score.passed < score.valid for score in scores):
        return EXIT_FAILED
    if any(score.valid == 0 for score in scores):
        return EXIT_UNMEASURED
    return EXIT_OK


def format_table(scores: list[CaseScore], results: list[RepeatResult]) -> str:
    case_width = max([len("case"), *(len(score.case_id) for score in scores)])
    lines = [f"{'case':<{case_width}}  {'pass^k':<6}  {'rate':<6}  statuses  problem"]

    for score in scores:
        pass_all = (
            "n/a" if score.pass_all is None else ("yes" if score.pass_all else "no")
        )
        rate = "n/a" if score.pass_rate is None else f"{score.pass_rate:.0%}"
        statuses = (
            ", ".join(f"{name} {count}" for name, count in sorted(score.counts.items()))
            or "none"
        )

        case_results = sorted(
            (item for item in results if item.case_id == score.case_id),
            key=lambda item: item.repeat,
        )
        first_problem = ""
        for item in case_results:
            if item.status == "passed":
                continue
            failed_check = next(
                (check for check in item.checks if not check.passed), None
            )
            stdout = " ".join(item.stdout.split()) if item.stdout is not None else ""
            if len(stdout) > 300:
                stdout = f"{stdout[:297]}..."
            if item.stdout_truncated:
                stdout = f"{stdout} [stdout truncated by ARL]"
            first_problem = (
                item.error
                or (
                    f"stdout before model call: {stdout}"
                    if item.stdout is not None
                    else ""
                )
                or (
                    f"{failed_check.name}: {failed_check.detail}"
                    if failed_check
                    else ""
                )
                or item.status
            )
            break

        lines.append(
            f"{score.case_id:<{case_width}}  {pass_all:<6}  {rate:<6}  "
            f"{statuses}  {first_problem}"
        )

    return "\n".join(lines)


def check_cwd(cwd: str | None) -> None:
    if cwd is not None and not Path(cwd).is_dir():
        raise ValueError(f"agent.cwd: not an existing directory: {cwd}")


async def run_suite(
    suite: Suite,
    *,
    db_path: Path,
    hmac_key: bytes | None,
    upstream: str = "https://api.anthropic.com",
    capture_tool_content: bool = False,
    transport: httpx.AsyncBaseTransport | None = None,
    case_ids: set[str] | None = None,
    repeats: int | None = None,
    base_env: dict[str, str] | None = None,
    out: Callable[[str], None] = print,
    on_setup: Callable[[SetupResult], None] | None = None,
) -> tuple[list[CaseScore], list[RepeatResult]]:
    known_ids = {case.id for case in suite.cases}
    unknown_ids = (case_ids or set()) - known_ids
    if unknown_ids:
        raise ValueError(f"unknown case id(s): {', '.join(sorted(unknown_ids))}")

    check_cwd(suite.agent.cwd)
    check_upstream(upstream)
    if transport is None:
        await probe_upstream(upstream)
    cases = [case for case in suite.cases if case_ids is None or case.id in case_ids]
    capture = capture_tool_content or suite.security.capture
    app = create_app(
        upstream=upstream,
        db_path=db_path,
        hmac_key=hmac_key,
        capture_tool_content=capture,
        security=suite.security,
        transport=transport,
    )
    store = TraceStore(
        db_path,
        hmac_key=hmac_key,
        capture_content=capture,
    )
    server = task = None

    egress = (
        EgressGuard(suite.security)
        if suite.agent.egress == "observe"
        else None
    )

    try:
        server, task, proxy_url = await start_proxy(app)
        if egress is not None:
            await egress.start()
        all_results: list[RepeatResult] = []
        scores: list[CaseScore] = []

        if suite.agent.setup:
            # Say it BEFORE it runs: a setup can take minutes (an index re-embedding changed code)
            # and printing only when it ends made a working setup look like a hang.
            out(f"setup  running (up to {suite.agent.setup_timeout_s:g} s) ...")
            setup = await run_setup(
                suite.agent,
                proxy_url=proxy_url,
                store=store,
                inflight=app.state.inflight,
                base_env=base_env,
            )
            if on_setup is not None:
                on_setup(setup)
            seconds = (
                f"{setup.wall_ms / 1000:.1f} s" if setup.wall_ms is not None else "-"
            )
            out(f"setup  {'ok' if setup.ok else 'failed'}  {seconds}")
            if not setup.ok:
                raise SetupFailed(setup)

        for case in cases:
            case_results = []
            repeat_count = repeats if repeats is not None else case.repeats
            for number in range(1, repeat_count + 1):
                result = await run_repeat(
                    case,
                    suite.agent,
                    repeat=number,
                    proxy_url=proxy_url,
                    store=store,
                    inflight=app.state.inflight,
                    hmac_key=hmac_key,
                    base_env=base_env,
                    faults=app.state.faults,
                    security=suite.security,
                    egress=egress,
                    tool_faults=app.state.tool_faults,
                )
                case_results.append(result)
                all_results.append(result)
                out(f"{case.id}  {number}/{repeat_count}  {result.status}")

            scores.append(score_case(case.id, case_results))

        return scores, all_results
    finally:
        try:
            if egress is not None:
                await egress.close()
        finally:
            try:
                if server is not None:
                    await stop_proxy(server, task)
            finally:
                store.close()


def _positive_repeats(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("repeats must be a positive integer") from exc
    if number < 1:
        raise argparse.ArgumentTypeError("repeats must be a positive integer")
    return number


def build_report_data(
    suite: Suite,
    scores: list[CaseScore],
    results: list[RepeatResult],
    *,
    db_path: Path,
    hmac_key: bytes | None,
    suite_name: str,
    started_at: str,
    finished_at: str,
    setup_result: SetupResult | None = None,
    exit_code_override: int | None = None,
) -> ReportData:
    store = TraceStore(db_path, hmac_key=hmac_key)
    try:
        evidence = [
            RepeatEvidence(
                result,
                store.calls_for_run(result.run_id),
                store.tool_calls_for_run(result.run_id),
                tuple(store.findings_for_run(result.run_id)),
                tuple(store.hook_events_for_run(result.run_id)),
            )
            for result in results
        ]

        evidence_by_case: dict[str, list[RepeatEvidence]] = {
            score.case_id: [] for score in scores
        }
        for item in evidence:
            if item.result.case_id in evidence_by_case:
                evidence_by_case[item.result.case_id].append(item)

        setup_evidence = (
            SetupEvidence(setup_result, store.calls_for_run(setup_result.run_id))
            if setup_result is not None
            else None
        )
        cases_by_id = {case.id: case for case in suite.cases}
        signals = {
            score.case_id: case_signals(
                cases_by_id[score.case_id],
                evidence_by_case[score.case_id],
                hmac_key=hmac_key,
                security=suite.security,
            )
            for score in scores
        }
    finally:
        store.close()

    return ReportData(
        suite=suite_name,
        started_at=started_at,
        finished_at=finished_at,
        exit_code=exit_code(scores)
        if exit_code_override is None
        else exit_code_override,
        scores=scores,
        evidence=evidence,
        signals=signals,
        setup=setup_evidence,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="arl")
    commands = parser.add_subparsers(dest="command")
    run = commands.add_parser("run")
    run.add_argument("suite", type=Path, nargs="?")
    run.add_argument("--db", type=Path, default=Path("traces/arl.db"))
    run.add_argument("--upstream", default="https://api.anthropic.com")
    run.add_argument(
        "--hmac-key-file",
        type=Path,
        default=Path("~/.config/arl/hmac.key").expanduser(),
    )
    run.add_argument("--capture-tool-content", action="store_true")
    run.add_argument("--case", action="append", default=None)
    run.add_argument("--repeats", type=_positive_repeats)
    run.add_argument("--report", type=Path)

    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return EXIT_OK if exc.code == 0 else EXIT_USAGE

    if args.command != "run" or args.suite is None:
        print("usage error: expected 'arl run SUITE'", file=sys.stderr)
        return EXIT_USAGE

    try:
        suite = load_suite(args.suite.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"usage error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    case_ids = set(args.case) if args.case else None
    unknown = (case_ids or set()) - {case.id for case in suite.cases}
    if unknown:
        print(
            f"usage error: unknown case id(s): {', '.join(sorted(unknown))}",
            file=sys.stderr,
        )
        return EXIT_USAGE

    try:
        check_cwd(suite.agent.cwd)
        check_upstream(args.upstream)
    except ValueError as exc:
        print(f"usage error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    try:
        hmac_key = load_or_create_key(args.hmac_key_file)
    except (OSError, ValueError) as exc:
        print(f"usage error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    started_at = now_iso()
    setup_result: SetupResult | None = None

    def remember_setup(result: SetupResult) -> None:
        nonlocal setup_result
        setup_result = result

    try:
        scores, results = asyncio.run(
            run_suite(
                suite,
                db_path=args.db,
                hmac_key=hmac_key,
                upstream=args.upstream,
                capture_tool_content=args.capture_tool_content,
                case_ids=case_ids,
                repeats=args.repeats,
                on_setup=remember_setup,
            )
        )
    except UpstreamUnreachable as exc:
        print(f"harness error: {exc}", file=sys.stderr)
        return EXIT_UNMEASURED
    except SetupFailed as exc:
        print(f"harness error: {exc}", file=sys.stderr)
        if exc.result.stderr_tail:
            print(exc.result.stderr_tail, file=sys.stderr)
        setup_result = exc.result
        scores, results = [], []
        code = EXIT_UNMEASURED
    else:
        code = exit_code(scores)

    finished_at = now_iso()
    if scores or results:
        print(format_table(scores, results))

    if args.report is not None:
        try:
            report_data = build_report_data(
                suite,
                scores,
                results,
                db_path=args.db,
                hmac_key=hmac_key,
                suite_name=str(args.suite),
                started_at=started_at,
                finished_at=finished_at,
                setup_result=setup_result,
                exit_code_override=code,
            )
            write_report(args.report, render_report(report_data))
        except (OSError, sqlite3.Error) as exc:
            print(
                f"warning: could not write report {args.report}: {exc}", file=sys.stderr
            )
        else:
            print(f"report: {args.report}")

    return code
