import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from pydantic import BaseModel, Field
from .config import ProjectConfig

class ScenarioExecutionRecord(BaseModel):
    scenario_title: str
    tags: list[str] = Field(default_factory=list)
    category: str = "FUNC"
    status: str = "PASS"  # PASS, FAIL, SKIP

class SecurityLeakFinding(BaseModel):
    pattern: str
    snippet: str

class SingleRunOutput(BaseModel):
    run_number: int
    command: str
    exit_code: int
    duration_sec: float
    passed: bool
    tests_executed: int | None = None
    failure_type: str = "NONE"  # NONE, NO_TESTS_EXECUTED, COMPILE_OR_UNDEFINED_STEP, ASSERTION_OR_API_ERROR, ENV_OR_TIMEOUT
    error_summary: str = ""
    evidence_dir: str

class VerificationResult(BaseModel):
    jira_id: str
    overall_passed: bool
    consecutive_passes: int
    is_flaky: bool = False
    runs: list[SingleRunOutput] = Field(default_factory=list)
    scenario_results: list[ScenarioExecutionRecord] = Field(default_factory=list)
    security_findings: list[SecurityLeakFinding] = Field(default_factory=list)
    allure_history_preserved: bool = False

LEAK_PATTERNS = [
    ("STACKTRACE_JSON_KEY", re.compile(r'"(?:stackTrace|stack_trace|traceback|exception)"\s*:', re.IGNORECASE)),
    ("SQL_ERROR_LEAK", re.compile(r"(SQLSyntaxErrorException|PSQLException|ORA-\d{4,5}|jdbc:)", re.IGNORECASE)),
    ("CREDENTIAL_ECHO", re.compile(r'"(?:password|client_secret|private_key)"\s*:\s*"[^*]{3,}"', re.IGNORECASE)),
]

NETWORK_KEYWORDS = (
    "connection refused",
    "connectexception",
    "read timed out",
    "sockettimeoutexception",
    "unknownhostexception",
    "sslhandshakeexception",
    "502 bad gateway",
    "503 service unavailable",
)

def _check_avoid_list(repo_path: Path, cmd_str: str) -> str:
    avoid_file = repo_path / ".ai-factory" / "AVOID_LIST.md"
    if not avoid_file.exists():
        return cmd_str
    for line in avoid_file.read_text(encoding="utf-8").splitlines():
        if "|" in line and not line.strip().startswith(("| Pattern", "|---")):
            parts = [p.strip().strip("`") for p in line.split("|") if p.strip()]
            if len(parts) >= 3:
                bad_pat, scope, alt = parts[0], parts[1], parts[2]
                if scope.lower() == "command" and bad_pat and bad_pat in cmd_str and alt:
                    return alt
    return cmd_str

def _preserve_allure_history(repo_path: Path) -> bool:
    prev_history = repo_path / "allure-report" / "history"
    target_results = repo_path / "allure-results" / "history"
    if prev_history.exists() and prev_history.is_dir():
        target_results.parent.mkdir(parents=True, exist_ok=True)
        if target_results.exists():
            shutil.rmtree(target_results)
        shutil.copytree(prev_history, target_results)
        return True
    return False

def _extract_executed_test_count(combined_log: str, compile_only: bool) -> int | None:
    if compile_only:
        return None
    cucumber_scenarios = len(re.findall(r"^\s*Scenario(?:\s+Outline)?:\s+", combined_log, flags=re.MULTILINE))
    if cucumber_scenarios > 0:
        return cucumber_scenarios
    mvn_counts = [int(m) for m in re.findall(r"Tests run:\s*(\d+)", combined_log)]
    if mvn_counts:
        return max(mvn_counts)
    pytest_match = re.search(r"(\d+)\s+passed", combined_log)
    if pytest_match:
        return int(pytest_match.group(1))
    if "collected 0 items" in combined_log.lower() or "no tests ran" in combined_log.lower():
        return 0
    return None

def _parse_cucumber_scenario_results(combined_log: str) -> list[ScenarioExecutionRecord]:
    stdout_part = combined_log.split("--- STDERR ---", 1)[0]
    lines = stdout_part.splitlines()
    records: list[ScenarioExecutionRecord] = []

    pending_tags: list[str] = []
    curr_title: str | None = None
    curr_tags: list[str] = []
    curr_failed = False
    curr_skipped = False

    def _flush():
        nonlocal curr_title, curr_tags, curr_failed, curr_skipped
        if curr_title is not None:
            cat = "FUNC"
            for t in curr_tags:
                if t.startswith("@CAT_"):
                    cat = t.replace("@CAT_", "").upper()
                    break
            status = "FAIL" if curr_failed else ("SKIP" if curr_skipped else "PASS")
            records.append(ScenarioExecutionRecord(
                scenario_title=curr_title,
                tags=curr_tags,
                category=cat,
                status=status
            ))
        curr_title = None
        curr_tags = []
        curr_failed = False
        curr_skipped = False

    for line in lines:
        s = line.strip()
        if s.startswith("@"):
            pending_tags.extend(s.split())
            continue
        scen_m = re.match(r"^Scenario(?:\s+Outline)?:\s+(.+?)(?:\s+#\s+.*)?$", s)
        if scen_m:
            _flush()
            curr_title = scen_m.group(1).strip()
            curr_tags = pending_tags[:]
            pending_tags = []
            continue
        if curr_title is not None:
            if any(k in s for k in ("After_Step: FAILED", "java.lang.AssertionError", "UndefinedStepException", "PendingException")):
                curr_failed = True
            elif "TestAbortedException" in s or "SKIPPED:" in s:
                curr_skipped = True
            elif s.startswith(("AfterAll:", "[INFO] Results:")):
                _flush()

    _flush()
    return records

def _scan_security_leaks(combined_log: str) -> list[SecurityLeakFinding]:
    findings: list[SecurityLeakFinding] = []
    seen = set()
    for line in combined_log.splitlines():
        s = line.strip()
        if not s or s.startswith(("at ", "Caused by:", "[INFO]", "[WARNING]", "[ERROR]", "COMMAND:")):
            continue
        for pat_name, pat_re in LEAK_PATTERNS:
            if pat_re.search(s):
                key = (pat_name, s[:80])
                if key not in seen:
                    seen.add(key)
                    findings.append(SecurityLeakFinding(pattern=pat_name, snippet=s[:180]))
                if len(findings) >= 15:
                    return findings
    return findings

def _classify_failure_output(combined_log: str, rerun_content: str = "") -> tuple[str, str]:
    low = combined_log.lower()
    stdout_part = combined_log.split("--- STDERR ---", 1)[0]

    if (
        "compilation failure" in low
        or "compilation error" in low
        or "cannot find symbol" in low
        or "does not exist" in low
        or "duplicate step" in low
        or "duplicatedepdefinition" in low
        or "undefined step" in low
        or "undefinedstepexception" in low
        or "undefinedparametertypeexception" in low
        or "ambiguousstepdefinitionsexception" in low
        or "could not create a cucumber expression" in low
        or "cucumberexception" in low
    ):
        compiler_lines = list(dict.fromkeys(
            line.strip()
            for line in stdout_part.splitlines()
            if re.search(
                r"\.java:\[\d+,\d+\]|cannot find symbol|does not exist|undefined|duplicate|ambiguous|cucumber expression|cucumberexception",
                line,
                flags=re.IGNORECASE
            )
        ))
        if compiler_lines:
            return "COMPILE_OR_UNDEFINED_STEP", f"({len(compiler_lines)} err) " + " | ".join(compiler_lines[:3])[:340]
        return "COMPILE_OR_UNDEFINED_STEP", "Compilation or Cucumber Step/Expression error."

    explicit_stdout_err = ""
    for line in stdout_part.splitlines():
        s = line.strip()
        if re.search(r"(AssertionError:\s+\S|No enum constant|IllegalArgumentException:|PlaywrightException:|TimeoutError:)", s):
            if not any(nk in s.lower() for nk in NETWORK_KEYWORDS):
                explicit_stdout_err = s
                break

    if explicit_stdout_err:
        step_loc = next((l.strip() for l in stdout_part.splitlines() if l.strip().startswith("at ✽.")), "")
        summary = f"{explicit_stdout_err} | {step_loc}" if step_loc else explicit_stdout_err
        return "ASSERTION_OR_API_ERROR", summary[:320]

    if any(k in low for k in NETWORK_KEYWORDS):
        return "ENV_OR_TIMEOUT", "Environment unreachable, SSL/network failure, timeout, or 502/503 gateway error."

    step_loc = ""
    java_loc = ""
    err_kind = ""
    for line in stdout_part.splitlines():
        s = line.strip()
        if not err_kind and ("AssertionError" in s or "Exception" in s):
            err_kind = s
        if not java_loc and s.startswith("at steps."):
            java_loc = s
        if not step_loc and s.startswith("at ✽."):
            step_loc = s
    if err_kind or java_loc or step_loc:
        summary = " | ".join(p for p in [err_kind, java_loc, step_loc] if p)
        return "ASSERTION_OR_API_ERROR", summary[:300]

    for line in combined_log.splitlines():
        if any(k in line for k in ["AssertionError", "expected:", "Expected status code", "After_Step: FAILED", "FAIL"]):
            return "ASSERTION_OR_API_ERROR", line.strip()[:300]

    if rerun_content:
        return "ASSERTION_OR_API_ERROR", f"Cucumber scenarios failed (rerun.txt: {rerun_content[:200]})"

    return "ASSERTION_OR_API_ERROR", "Test execution returned non-zero exit code."

def _detect_test_command(repo_path: Path, jira_id: str, compile_only: bool = False) -> str:
    if (repo_path / "pom.xml").exists():
        if compile_only:
            return "mvn test-compile"
        return f'mvn test -Dcucumber.filter.tags="@{jira_id}"'
    if (repo_path / "build.gradle").exists():
        return "gradle testClasses" if compile_only else f'gradle test -Dcucumber.filter.tags="@{jira_id}"'
    return f'pytest -k "{jira_id.replace("-", "_")}"'

def _capture_git_diff_evidence(repo_path: Path, run_dir: Path) -> None:
    try:
        diff = subprocess.run(
            "git diff",
            cwd=str(repo_path),
            shell=True,
            capture_output=True,
            text=True,
            timeout=30
        )
        ev_root = run_dir / "evidence"
        ev_root.mkdir(parents=True, exist_ok=True)
        (ev_root / "generated_diff.patch").write_text(diff.stdout or "", encoding="utf-8")
    except Exception:
        pass

def run_verification_stage(
    proj_cfg: ProjectConfig,
    jira_id: str,
    run_dir: Path,
    repeat_count: int = 3,
    compile_only: bool = False
) -> VerificationResult:
    repo_path = proj_cfg.repo_path
    allure_copied = _preserve_allure_history(repo_path)
    _capture_git_diff_evidence(repo_path, run_dir)
    raw_cmd = _detect_test_command(repo_path, jira_id, compile_only=compile_only)
    safe_cmd = _check_avoid_list(repo_path, raw_cmd)

    runs: list[SingleRunOutput] = []
    latest_scenarios: list[ScenarioExecutionRecord] = []
    latest_leaks: list[SecurityLeakFinding] = []
    consecutive_passes = 0
    target_runs = 1 if compile_only else repeat_count
    rerun_file = repo_path / "target" / "rerun.txt"

    for i in range(1, target_runs + 1):
        ev_dir = run_dir / "evidence" / f"run_{i}"
        ev_dir.mkdir(parents=True, exist_ok=True)
        if not compile_only and rerun_file.exists():
            rerun_file.unlink()
        start_ts = datetime.now(timezone.utc)

        try:
            proc = subprocess.run(
                safe_cmd,
                cwd=str(repo_path),
                shell=True,
                capture_output=True,
                text=True,
                timeout=600
            )
            exit_code = proc.returncode
            combined_log = f"COMMAND: {safe_cmd}\nEXIT_CODE: {exit_code}\n\n--- STDOUT ---\n{proc.stdout}\n\n--- STDERR ---\n{proc.stderr}"
        except subprocess.TimeoutExpired as e:
            exit_code = 124
            combined_log = f"COMMAND TIMEOUT AFTER 600s: {safe_cmd}\n{e}"

        duration = round((datetime.now(timezone.utc) - start_ts).total_seconds(), 2)
        (ev_dir / "execution.log").write_text(combined_log, encoding="utf-8")

        surefire_dir = repo_path / "target" / "surefire-reports"
        if surefire_dir.exists():
            for rep in surefire_dir.glob("*.txt"):
                shutil.copy2(rep, ev_dir / rep.name)

        for cuc_json in (repo_path / "target").glob("**/*cucumber*.json"):
            if cuc_json.is_file():
                shutil.copy2(cuc_json, ev_dir / cuc_json.name)

        rerun_content = ""
        if not compile_only and rerun_file.exists():
            rerun_content = rerun_file.read_text(encoding="utf-8", errors="ignore").strip()
            if rerun_content:
                shutil.copy2(rerun_file, ev_dir / "rerun.txt")

        if not compile_only:
            latest_scenarios = _parse_cucumber_scenario_results(combined_log)
            latest_leaks = _scan_security_leaks(combined_log)

        tests_executed = _extract_executed_test_count(combined_log, compile_only)

        has_hidden_failure = False
        if not compile_only:
            if rerun_content:
                has_hidden_failure = True
            elif any(
                marker in combined_log
                for marker in (
                    "After_Step: FAILED",
                    "java.lang.AssertionError",
                    "UndefinedStepException",
                    "UndefinedParameterTypeException",
                    "DuplicateStepDefinitionException",
                    "AmbiguousStepDefinitionsException",
                    "CucumberException",
                )
            ):
                has_hidden_failure = True

        if exit_code == 0 and not has_hidden_failure and tests_executed == 0:
            runs.append(SingleRunOutput(
                run_number=i,
                command=safe_cmd,
                exit_code=0,
                duration_sec=duration,
                passed=False,
                tests_executed=0,
                failure_type="NO_TESTS_EXECUTED",
                error_summary=f"Runner exited 0 but executed 0 tests for tag @{jira_id}. Check Cucumber runner / Surefire filter.",
                evidence_dir=str(ev_dir)
            ))
            break

        if exit_code == 0 and not has_hidden_failure:
            runs.append(SingleRunOutput(
                run_number=i,
                command=safe_cmd,
                exit_code=0,
                duration_sec=duration,
                passed=True,
                tests_executed=tests_executed,
                failure_type="NONE",
                error_summary="",
                evidence_dir=str(ev_dir)
            ))
            consecutive_passes += 1
        else:
            f_type, f_summary = _classify_failure_output(combined_log, rerun_content)
            runs.append(SingleRunOutput(
                run_number=i,
                command=safe_cmd,
                exit_code=exit_code,
                duration_sec=duration,
                passed=False,
                tests_executed=tests_executed,
                failure_type=f_type,
                error_summary=f_summary,
                evidence_dir=str(ev_dir)
            ))
            if f_type == "COMPILE_OR_UNDEFINED_STEP":
                break

    passed_runs = sum(1 for r in runs if r.passed)
    failed_runs = len(runs) - passed_runs
    is_flaky = passed_runs > 0 and failed_runs > 0
    overall_passed = (consecutive_passes == target_runs)

    res = VerificationResult(
        jira_id=jira_id,
        overall_passed=overall_passed,
        consecutive_passes=consecutive_passes,
        is_flaky=is_flaky,
        runs=runs,
        scenario_results=latest_scenarios,
        security_findings=latest_leaks,
        allure_history_preserved=allure_copied
    )
    (run_dir / "verification_result.json").write_text(res.model_dump_json(indent=2), encoding="utf-8")
    return res
