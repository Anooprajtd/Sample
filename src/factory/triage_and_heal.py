import json
import re
from datetime import datetime, timezone
from pathlib import Path
from pydantic import BaseModel, Field
from .config import Settings, ProjectConfig
from .context_builder import load_project_profile
from .design_and_critic import TestDesignPlan
from .gate_analyst import GateDecision
from .learning_memory import (
    get_known_defect_or_env_hint,
    load_learned_guardrails_context,
    record_learning_event,
)
from .llm_client import call_llm_json
from .openhands_builder import apply_line1_attribution_headers, _insert_java_imports
from .verifier import VerificationResult, run_verification_stage

class TriageClassification(BaseModel):
    category: str = Field(description="TEST_BUG, APP_DEFECT, ENV_FLAKY, or UNKNOWN")
    tier: str = Field(description="T0, T1, T2, or T4")
    confidence: str = Field(description="HIGH or LOW")
    failure_signature: str
    root_cause_summary: str
    recommended_action: str

class FilePatchHunk(BaseModel):
    file_path: str = Field(description="Relative repo path of file to patch")
    search_block: str = Field(default="", description="Exact verbatim substring currently in the file (empty if only adding required_imports)")
    replace_block: str = Field(default="", description="Replacement substring; MUST NOT weaken or remove assertions")
    required_imports: list[str] = Field(default_factory=list, description="Optional full Java import statements to insert at top of file")
    rationale: str

class HealPatchPayload(BaseModel):
    hunks: list[FilePatchHunk] = Field(default_factory=list)

class HealAttemptLog(BaseModel):
    attempt: int
    tier: str
    failure_signature: str
    category: str
    patched_files: list[str] = Field(default_factory=list)
    assertion_guard_blocked: bool = False
    outcome: str
    notes: str = ""

class TriageAndHealResult(BaseModel):
    jira_id: str
    final_status: str  # VERIFIED_PASSED, APP_DEFECT_REPORTED, ENV_FLAKY_RETRY, ESCALATED_NEEDS_HUMAN
    triage: TriageClassification
    attempts: list[HealAttemptLog] = Field(default_factory=list)
    learned_rules_recorded: list[str] = Field(default_factory=list)
    final_verification: VerificationResult | None = None

JAVA_ASSERTION_LINE_RE = re.compile(
    r"(Assert\.|assert[A-Z]\w*\(|assertThat\(|\.statusCode\(|\.assertThat\(|MatcherAssert\.)"
)

def _normalize_ws(text: str) -> str:
    return " ".join(text.split())

def _extract_stdout_failure_excerpt(log_text: str, max_chars: int = 9000) -> str:
    stdout_part = log_text.split("--- STDERR ---", 1)[0]
    lines = stdout_part.splitlines()
    error_blocks = []
    seen = set()
    for idx, line in enumerate(lines):
        if any(tok in line for tok in [
            "[ERROR]", "CucumberException", "UndefinedParameterTypeException",
            "cannot find symbol", "does not exist", "incompatible types"
        ]):
            block = "\n".join(lines[idx:idx + 5])
            if block not in seen:
                seen.add(block)
                error_blocks.append(block)
    if error_blocks:
        return "\n".join(error_blocks)[:max_chars]
    if len(stdout_part) <= max_chars:
        return stdout_part
    return stdout_part[-max_chars:]

def _extract_error_line_numbers(log_text: str, filename: str) -> list[int]:
    matches = re.findall(rf"{re.escape(filename)}:\[(\d+),\d+\]", log_text)
    return sorted({int(m) for m in matches})

def _build_file_context_slices(rel: str, content: str, log_text: str) -> str:
    lines = content.splitlines()
    head_block = "\n".join(f"{i+1}: {l}" for i, l in enumerate(lines[:55]))
    sections = [f"=== PATCHABLE FILE: {rel} ===", f"--- HEAD (lines 1-{min(55, len(lines))}) ---\n{head_block}"]

    err_lines = _extract_error_line_numbers(log_text, Path(rel).name)
    if err_lines:
        windows: list[tuple[int, int]] = []
        for ln in err_lines:
            start = max(55, ln - 20)
            end = min(len(lines), ln + 20)
            if windows and start <= windows[-1][1]:
                windows[-1] = (windows[-1][0], max(windows[-1][1], end))
            else:
                windows.append((start, end))
        for start, end in windows:
            snippet = "\n".join(f"{i+1}: {lines[i]}" for i in range(start, end))
            sections.append(f"--- ERROR WINDOW (lines {start+1}-{end}) ---\n{snippet}")

    tail_start = max(55, len(lines) - 180)
    tail_block = "\n".join(f"{i+1}: {l}" for i, l in enumerate(lines[tail_start:], start=tail_start))
    sections.append(f"--- TAIL (lines {tail_start+1}-{len(lines)}) ---\n{tail_block}")
    return "\n".join(sections)

def _gather_stacktrace_java_context(repo_path: Path, log_text: str, allowed_files: list[str]) -> str:
    profile = load_project_profile(repo_path)
    cited_classes = set(re.findall(r"at (?:[a-zA-Z0-9_.]+\.)?([A-Za-z0-9_]+)\.[A-Za-z0-9_]+\([A-Za-z0-9_]+\.java:\d+\)", log_text))
    blobs = []
    for cls in sorted(cited_classes):
        for root in profile.step_def_roots:
            rel = f"{root}/{cls}.java"
            if rel in allowed_files:
                continue
            fp = repo_path / rel
            if fp.exists():
                lines = fp.read_text(encoding="utf-8", errors="ignore").splitlines()
                blobs.append(f"=== READ-ONLY STACK-TRACE CLASS: {rel} (lines 1-140) ===\n" + "\n".join(lines[:140]))
    return "\n\n".join(blobs)

def _gather_existing_feature_examples(repo_path: Path, plan: TestDesignPlan) -> str:
    blobs = []
    seen = set()
    for sc in plan.scenarios:
        rel = sc.target_feature_file
        if rel in seen:
            continue
        seen.add(rel)
        fp = repo_path / rel
        if fp.exists():
            lines = fp.read_text(encoding="utf-8", errors="ignore").splitlines()
            blobs.append(f"=== EXISTING WORKING SCENARIOS SAMPLE: {rel} (lines 1-100) ===\n" + "\n".join(lines[:100]))
    return "\n\n".join(blobs)

def _extract_protected_feature_then_lines(content: str, jira_id: str) -> list[str]:
    lines = content.splitlines()
    protected: list[str] = []
    in_target_scenario = False
    in_then_block = False
    pending_tags = ""

    for line in lines:
        s = line.strip()
        if s.startswith("@"):
            pending_tags += " " + s
            continue
        if s.lower().startswith(("scenario:", "scenario outline:")):
            in_target_scenario = f"@{jira_id}" in pending_tags
            in_then_block = False
            pending_tags = ""
            continue
        if in_target_scenario:
            if s.lower().startswith("then "):
                in_then_block = True
                protected.append(_normalize_ws(s))
            elif in_then_block and s.lower().startswith(("and ", "but ")):
                protected.append(_normalize_ws(s))
            elif s.lower().startswith(("given ", "when ")):
                in_then_block = False
    return protected

def _extract_protected_java_assertions(content: str) -> list[str]:
    return [
        _normalize_ws(line)
        for line in content.splitlines()
        if JAVA_ASSERTION_LINE_RE.search(line) and not line.strip().startswith(("//", "*"))
    ]

def _check_assertion_weakening(
    rel_path: str,
    original_text: str,
    candidate_text: str,
    jira_id: str
) -> tuple[bool, str]:
    suffix = Path(rel_path).suffix.lower()
    if suffix == ".feature":
        orig_thens = _extract_protected_feature_then_lines(original_text, jira_id)
        cand_norm_lines = {_normalize_ws(l) for l in candidate_text.splitlines()}
        for req in orig_thens:
            if req not in cand_norm_lines:
                return False, f"Blocked assertion weakening in `{rel_path}`: removed/modified `{req}`"
        return True, "OK"

    if suffix == ".java":
        orig_asserts = _extract_protected_java_assertions(original_text)
        cand_asserts = {_normalize_ws(l) for l in candidate_text.splitlines()}
        for req in orig_asserts:
            if req not in cand_asserts:
                return False, f"Blocked assertion weakening in `{rel_path}`: removed/modified Java assertion `{req}`"
        return True, "OK"

    return True, "OK"

def _build_failure_signature(ver_res: VerificationResult) -> str:
    if not ver_res.runs:
        return "NO_RUNS"
    last = ver_res.runs[-1]
    norm_err = re.sub(r"\[\d+,\d+\]", "[<N>,<N>]", last.error_summary).strip()
    return f"{last.failure_type}::{norm_err[:150]}"

def triage_failure(
    settings: Settings,
    repo_path: Path,
    decision: GateDecision,
    plan: TestDesignPlan,
    ver_res: VerificationResult,
    allowed_files: list[str],
    run_dir: Path | None = None
) -> TriageClassification:
    last = ver_res.runs[-1]
    sig = _build_failure_signature(ver_res)
    ev_log = Path(last.evidence_dir, "execution.log")
    log_text = ev_log.read_text(encoding="utf-8", errors="ignore") if ev_log.exists() else ""
    historical_hint = get_known_defect_or_env_hint(repo_path, sig)

    if last.failure_type == "NO_TESTS_EXECUTED":
        return TriageClassification(
            category="TEST_BUG",
            tier="T0",
            confidence="HIGH",
            failure_signature=sig,
            root_cause_summary=last.error_summary,
            recommended_action="Verify Cucumber runner tag filter and feature tags match run ID."
        )

    if last.failure_type == "COMPILE_OR_UNDEFINED_STEP":
        return TriageClassification(
            category="TEST_BUG",
            tier="T0",
            confidence="HIGH",
            failure_signature=sig,
            root_cause_summary=last.error_summary,
            recommended_action="Fix Java imports, replace invalid custom Cucumber expression types (like {url}/{username}) with {string}, or fix method signatures."
        )

    if last.failure_type == "ENV_OR_TIMEOUT":
        return TriageClassification(
            category="ENV_FLAKY",
            tier="T4",
            confidence="HIGH",
            failure_signature=sig,
            root_cause_summary=last.error_summary + (f" ({historical_hint})" if historical_hint else ""),
            recommended_action="Environment unreachable, VPN/network timeout, or 502/503 gateway error; do NOT modify test code."
        )

    stdout_excerpt = _extract_stdout_failure_excerpt(log_text)
    stack_java_ctx = _gather_stacktrace_java_context(repo_path, log_text, allowed_files)
    feature_examples = _gather_existing_feature_examples(repo_path, plan)
    learned_guardrails = load_learned_guardrails_context(repo_path)

    ac_text = json.dumps([ac.model_dump() for ac in decision.acceptance_criteria], indent=2)
    sys_prompt = """You are Stage 8 Triage (`gemma4-31b-it`).
Accurately separate ACTUAL APPLICATION DEFECTS from ENVIRONMENT/NETWORK FAILURES and TEST CODE BUGS:
- TEST_BUG: Cucumber expression error (e.g. UndefinedParameterTypeException: using {url} or {username} instead of {string}), missing Given/setup step, wrong step wording, bad locator, or compile error (healable at T0-T2).
- APP_DEFECT: Test sent a valid request matching existing working flows, and the SUT returned a status/value contradicting the verified Acceptance Criteria (NEVER heal; mark as actual failure/defect).
- ENV_FLAKY: External service/environment unreachable, VPN/DNS/SSL outage, 502/503 gateway error (NEVER edit test code).
- UNKNOWN: Insufficient evidence to decide confidently.

Respond ONLY with valid JSON:
{
  "category": "TEST_BUG | APP_DEFECT | ENV_FLAKY | UNKNOWN",
  "tier": "T0 | T1 | T2 | T4",
  "confidence": "HIGH | LOW",
  "failure_signature": "short normalized signature",
  "root_cause_summary": "string",
  "recommended_action": "string"
}"""

    user_prompt = f"""### HISTORICAL FAILURE MEMORY MATCH
{historical_hint or "None"}

### LEARNED REPO GUARDRAILS
{learned_guardrails}

### VERIFIED ACCEPTANCE CRITERIA
{ac_text}

### DESIGN PLAN SUMMARY
{plan.design_summary}

### FAILURE SUMMARY
Type: {last.failure_type} | Summary: {last.error_summary}

### FAILURE EXCERPT
{stdout_excerpt}

### STACK-TRACE JAVA STEP-DEF CONTEXT
{stack_java_ctx[:6000]}

### EXISTING WORKING FEATURE SCENARIOS (COMPARE SETUP/GIVEN STEPS)
{feature_examples[:4000]}
"""
    parsed = call_llm_json(
        settings,
        settings.model_analyst,
        sys_prompt,
        user_prompt,
        run_dir=run_dir
    )
    tri = TriageClassification(**parsed)
    tri.failure_signature = sig
    return tri

def _propose_heal_hunks(
    settings: Settings,
    repo_path: Path,
    triage: TriageClassification,
    plan: TestDesignPlan,
    ver_res: VerificationResult,
    allowed_files: list[str],
    run_dir: Path | None = None
) -> HealPatchPayload:
    last = ver_res.runs[-1]
    ev_log = Path(last.evidence_dir, "execution.log")
    log_text = ev_log.read_text(encoding="utf-8", errors="ignore") if ev_log.exists() else ""
    stdout_excerpt = _extract_stdout_failure_excerpt(log_text)
    stack_java_ctx = _gather_stacktrace_java_context(repo_path, log_text, allowed_files)
    feature_examples = _gather_existing_feature_examples(repo_path, plan)
    learned_guardrails = load_learned_guardrails_context(repo_path)

    file_blobs = []
    for rel in allowed_files:
        fp = repo_path / rel
        if fp.exists():
            content = fp.read_text(encoding="utf-8", errors="ignore")
            file_blobs.append(_build_file_context_slices(rel, content, log_text))

    sys_prompt = """You are Stage 9 Self-Healer (`qwen3.8-27b`) executing bounded T0-T2 healing.
STRICT RULES:
1. You may ONLY patch files listed in `ALLOWED FILES`.
2. CUCUMBER EXPRESSIONS RULE:
   - If UndefinedParameterTypeException occurs (e.g. for {url} or {username}), replace the invalid custom placeholder in the @Given/@When/@Then annotation with `{string}` (e.g. `I login to Symphony Portal {string} with username {string}`). NEVER invent custom parameter types!
3. For missing Java imports, list them in `required_imports`.
4. Note in Playwright Java: `WaitForOptions` belongs to `Locator.WaitForOptions` (NOT `Page.WaitForOptions`).
5. NEVER remove, loosen, or alter any Gherkin `Then` assertion or Java `Assert.*` / `.statusCode(...)` assertion.
6. Provide exact verbatim `search_block` strings from `PATCHABLE FILE`.

Respond ONLY with valid JSON:
{
  "hunks": [
    {
      "file_path": "relative/path",
      "search_block": "exact existing text (or empty string if only adding required_imports)",
      "replace_block": "new text (or empty string if only adding required_imports)",
      "required_imports": [],
      "rationale": "why this fixes the failure without weakening assertions"
    }
  ]
}"""

    user_prompt = f"""### LEARNED REPO GUARDRAILS (STRICTLY AVOID THESE MISTAKES)
{learned_guardrails}

### TRIAGE DIAGNOSIS
Category: {triage.category} | Tier: {triage.tier}
Root Cause: {triage.root_cause_summary}
Recommended Action: {triage.recommended_action}

### ALLOWED FILES
{json.dumps(allowed_files, indent=2)}

### COMPILER / CUCUMBER FAILURE EXCERPT
{stdout_excerpt}

### STACK-TRACE JAVA STEP-DEF CONTEXT (READ-ONLY)
{stack_java_ctx[:5000]}

### EXISTING WORKING FEATURE SCENARIOS (REFERENCE FOR GIVEN/AUTH STEPS)
{feature_examples[:3000]}

### CURRENT PATCHABLE FILE CONTENTS (LINE NUMBERS ARE FOR REFERENCE ONLY — DO NOT INCLUDE LINE NUMBERS IN search_block)
{chr(10).join(file_blobs)}
"""
    parsed = call_llm_json(
        settings,
        settings.model_coder,
        sys_prompt,
        user_prompt,
        run_dir=run_dir
    )
    return HealPatchPayload(**parsed)

def run_triage_and_heal(
    settings: Settings,
    proj_cfg: ProjectConfig,
    jira_id: str,
    decision: GateDecision,
    plan: TestDesignPlan,
    initial_verification: VerificationResult,
    run_dir: Path,
    max_attempts: int = 3,
    repeat_count: int = 3
) -> TriageAndHealResult:
    repo_path = proj_cfg.repo_path

    patchable_features = {sc.target_feature_file for sc in plan.scenarios}
    patchable_java = {
        sc.target_step_def_file
        for sc in plan.scenarios
        if any("NEW" in st.status.upper() for st in sc.steps)
    }
    allowed_files = sorted(patchable_features | patchable_java)

    originals: dict[str, str] = {}
    for rel in allowed_files:
        fp = repo_path / rel
        if fp.exists():
            originals[rel] = fp.read_text(encoding="utf-8", errors="ignore")

    current_ver = initial_verification
    attempts: list[HealAttemptLog] = []
    learned_notes: list[str] = []
    seen_signatures: list[str] = []
    final_status = "ESCALATED_NEEDS_HUMAN"
    latest_triage = triage_failure(settings, repo_path, decision, plan, current_ver, allowed_files, run_dir=run_dir)

    for attempt_idx in range(1, max_attempts + 1):
        latest_triage = triage_failure(settings, repo_path, decision, plan, current_ver, allowed_files, run_dir=run_dir)
        sig = latest_triage.failure_signature
        was_already_compile_err = bool(
            current_ver.runs and current_ver.runs[-1].failure_type == "COMPILE_OR_UNDEFINED_STEP"
        )

        if latest_triage.category == "APP_DEFECT":
            final_status = "APP_DEFECT_REPORTED"
            les = record_learning_event(
                repo_path=repo_path,
                category="APP_DEFECT",
                signature=sig,
                bad_pattern=f"APP_DEFECT: {latest_triage.root_cause_summary[:90]}",
                root_cause=latest_triage.root_cause_summary,
                working_alternative="Actual SUT defect contradicting verified AC — stop healing and file bug evidence.",
                jira_id=jira_id,
                scope="App/Defect",
                auto_promote_threshold=999
            )
            learned_notes.append(f"Recorded APP_DEFECT in FAILURE_LEDGER.md (seen {les.frequency}x).")
            attempts.append(HealAttemptLog(
                attempt=attempt_idx,
                tier=latest_triage.tier,
                failure_signature=sig,
                category=latest_triage.category,
                outcome="STOPPED_APP_DEFECT",
                notes=latest_triage.root_cause_summary
            ))
            break

        if latest_triage.category == "ENV_FLAKY":
            final_status = "ENV_FLAKY_RETRY"
            les = record_learning_event(
                repo_path=repo_path,
                category="ENV_FLAKY",
                signature=sig,
                bad_pattern=f"ENV_FLAKY: {sig[:90]}",
                root_cause=latest_triage.root_cause_summary,
                working_alternative="Environment/network/VPN outage — verify connectivity/certs before re-running; never patch test code.",
                jira_id=jira_id,
                scope="Env/Network",
                auto_promote_threshold=999
            )
            learned_notes.append(f"Recorded ENV_FLAKY in FAILURE_LEDGER.md (seen {les.frequency}x).")
            attempts.append(HealAttemptLog(
                attempt=attempt_idx,
                tier="T4",
                failure_signature=sig,
                category=latest_triage.category,
                outcome="STOPPED_ENV_FLAKY",
                notes=latest_triage.root_cause_summary
            ))
            break

        if latest_triage.category == "UNKNOWN" or latest_triage.confidence.upper() == "LOW":
            final_status = "ESCALATED_NEEDS_HUMAN"
            attempts.append(HealAttemptLog(
                attempt=attempt_idx,
                tier="T4",
                failure_signature=sig,
                category=latest_triage.category,
                outcome="ESCALATED_LOW_CONFIDENCE",
                notes=latest_triage.root_cause_summary
            ))
            break

        if sig in seen_signatures:
            final_status = "ESCALATED_NEEDS_HUMAN"
            attempts.append(HealAttemptLog(
                attempt=attempt_idx,
                tier=latest_triage.tier,
                failure_signature=sig,
                category=latest_triage.category,
                outcome="STOPPED_REPEATED_SIGNATURE",
                notes="Same failure signature repeated; halting bounded heal loop."
            ))
            break
        seen_signatures.append(sig)

        payload = _propose_heal_hunks(settings, repo_path, latest_triage, plan, current_ver, allowed_files, run_dir=run_dir)
        if not payload.hunks:
            attempts.append(HealAttemptLog(
                attempt=attempt_idx,
                tier=latest_triage.tier,
                failure_signature=sig,
                category=latest_triage.category,
                outcome="NO_PATCH_GENERATED",
                notes="Healer returned 0 patch hunks."
            ))
            break

        patched_files: list[str] = []
        pre_attempt_backups: dict[str, str] = {}
        applied_rationales: list[str] = []
        guard_blocked = False
        guard_reason = ""

        for hunk in payload.hunks:
            if hunk.file_path not in allowed_files:
                continue
            fp = repo_path / hunk.file_path
            if not fp.exists():
                continue
            current_text = fp.read_text(encoding="utf-8", errors="ignore")
            candidate_text = current_text
            changed = False

            if hunk.required_imports and fp.suffix.lower() == ".java":
                with_imports = _insert_java_imports(candidate_text, hunk.required_imports)
                if with_imports != candidate_text:
                    candidate_text = with_imports
                    changed = True

            if hunk.search_block and hunk.search_block in candidate_text:
                replaced = candidate_text.replace(hunk.search_block, hunk.replace_block, 1)
                if replaced != candidate_text:
                    candidate_text = replaced
                    changed = True

            if not changed:
                continue

            base_ref_text = originals.get(hunk.file_path, current_text)
            is_safe, reason = _check_assertion_weakening(hunk.file_path, base_ref_text, candidate_text, jira_id)
            if not is_safe:
                guard_blocked = True
                guard_reason = reason
                break

            pre_attempt_backups.setdefault(hunk.file_path, current_text)
            fp.write_text(candidate_text, encoding="utf-8")
            patched_files.append(hunk.file_path)
            applied_rationales.append(hunk.rationale)

        if guard_blocked:
            for rel, old_text in pre_attempt_backups.items():
                (repo_path / rel).write_text(old_text, encoding="utf-8")
            record_learning_event(
                repo_path=repo_path,
                category="ASSERTION_GUARD_BLOCK",
                signature=f"ASSERT_BLOCK::{guard_reason[:120]}",
                bad_pattern=f"ASSERTION_WEAKENING: {guard_reason[:90]}",
                root_cause=guard_reason,
                working_alternative="Never modify or remove existing Then/Assert statements during healing; fix setup/flow/locators only.",
                jira_id=jira_id,
                scope="Heal/Assertion",
                auto_promote_threshold=1
            )
            learned_notes.append(f"Promoted assertion-guard violation to AVOID_LIST.md: {guard_reason}")
            attempts.append(HealAttemptLog(
                attempt=attempt_idx,
                tier=latest_triage.tier,
                failure_signature=sig,
                category=latest_triage.category,
                patched_files=[],
                assertion_guard_blocked=True,
                outcome="BLOCKED_ASSERTION_WEAKENING",
                notes=guard_reason
            ))
            final_status = "ESCALATED_NEEDS_HUMAN"
            break

        if not patched_files:
            attempts.append(HealAttemptLog(
                attempt=attempt_idx,
                tier=latest_triage.tier,
                failure_signature=sig,
                category=latest_triage.category,
                outcome="NO_APPLICABLE_HUNKS",
                notes="Search blocks / imports did not change target files."
            ))
            break

        apply_line1_attribution_headers(repo_path, settings.active_model_profile, jira_id, patched_files)

        compile_check = run_verification_stage(proj_cfg, jira_id, run_dir, repeat_count=1, compile_only=True)
        if not compile_check.overall_passed:
            err_msg = compile_check.runs[-1].error_summary if compile_check.runs else "Compilation error"
            if not was_already_compile_err:
                for rel, old_text in pre_attempt_backups.items():
                    (repo_path / rel).write_text(old_text, encoding="utf-8")
                record_learning_event(
                    repo_path=repo_path,
                    category="COMPILE_ROLLBACK",
                    signature=f"COMPILE_ROLLBACK::{re.sub(r'\\d+', '<N>', err_msg)[:120]}",
                    bad_pattern=f"COMPILE_MISTAKE: {err_msg[:95]}",
                    root_cause=err_msg,
                    working_alternative="Verify exact method signatures, return types, and imports in the target Java class before patching.",
                    jira_id=jira_id,
                    scope="Compile/Java",
                    auto_promote_threshold=1
                )
                learned_notes.append(f"Rolled back compile mistake & promoted rule to AVOID_LIST.md: {err_msg[:120]}")
                attempts.append(HealAttemptLog(
                    attempt=attempt_idx,
                    tier=latest_triage.tier,
                    failure_signature=sig,
                    category=latest_triage.category,
                    patched_files=sorted(set(patched_files)),
                    outcome="ROLLED_BACK_COMPILE_ERROR",
                    notes=f"Heal patch broke compilation and was rolled back: {err_msg}"
                ))
            else:
                current_ver = compile_check
                attempts.append(HealAttemptLog(
                    attempt=attempt_idx,
                    tier=latest_triage.tier,
                    failure_signature=sig,
                    category=latest_triage.category,
                    patched_files=sorted(set(patched_files)),
                    outcome="COMPILE_STILL_FAILING",
                    notes=f"Remaining compile errors after patch: {err_msg}"
                ))
            continue

        current_ver = run_verification_stage(proj_cfg, jira_id, run_dir, repeat_count=repeat_count, compile_only=False)

        if current_ver.overall_passed:
            final_status = "VERIFIED_PASSED"
            fix_summary = "; ".join(applied_rationales[:2]) or f"Healed at {latest_triage.tier} in attempt {attempt_idx}"
            record_learning_event(
                repo_path=repo_path,
                category="HEALED_TEST_BUG",
                signature=sig,
                bad_pattern=f"TEST_BUG: {latest_triage.root_cause_summary[:95]}",
                root_cause=latest_triage.root_cause_summary,
                working_alternative=fix_summary,
                jira_id=jira_id,
                scope="Test/Design",
                auto_promote_threshold=1
            )
            learned_notes.append(f"Promoted working fix to FAILURE_LEDGER.md & AVOID_LIST.md: {fix_summary}")
            attempts.append(HealAttemptLog(
                attempt=attempt_idx,
                tier=latest_triage.tier,
                failure_signature=sig,
                category=latest_triage.category,
                patched_files=sorted(set(patched_files)),
                outcome="HEALED_AND_PASSED",
                notes="Verification passed after patch."
            ))
            break

        attempts.append(HealAttemptLog(
            attempt=attempt_idx,
            tier=latest_triage.tier,
            failure_signature=sig,
            category=latest_triage.category,
            patched_files=sorted(set(patched_files)),
            outcome="STILL_FAILING",
            notes=current_ver.runs[-1].error_summary if current_ver.runs else ""
        ))

    result = TriageAndHealResult(
        jira_id=jira_id,
        final_status=final_status,
        triage=latest_triage,
        attempts=attempts,
        learned_rules_recorded=learned_notes,
        final_verification=current_ver
    )
    (run_dir / "triage_and_heal.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")

    md_lines = [
        f"# TRIAGE & SELF-HEAL REPORT — `{jira_id}`",
        f"- **Final Status:** `{final_status}`",
        f"- **Last Triage Category:** `{latest_triage.category}` (Tier: `{latest_triage.tier}` | Confidence: `{latest_triage.confidence}`)",
        f"- **Root Cause:** {latest_triage.root_cause_summary}",
        f"- **Recommended Action:** {latest_triage.recommended_action}",
        f"- **Generated:** `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}`",
        "",
        "## Heal Attempts",
    ]
    for att in attempts:
        md_lines.append(
            f"- **Attempt {att.attempt}** (`{att.tier}` / `{att.category}`): `{att.outcome}` — "
            f"Files: `{', '.join(att.patched_files) or 'None'}` | {att.notes}"
        )
    if learned_notes:
        md_lines.append("\n## Self-Learning Memory Updates")
        for ln in learned_notes:
            md_lines.append(f"- {ln}")

    (run_dir / "TRIAGE_REPORT.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return result
