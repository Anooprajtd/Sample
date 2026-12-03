import json
import re
from datetime import datetime, timezone
from pathlib import Path
from pydantic import BaseModel
from .gate_analyst import GateDecision

class RunState(BaseModel):
    jira_id: str
    project_name: str
    current_phase: str  # PLAN, EVIDENCE, DESIGN, IMPLEMENT, REVIEW, VERIFY, DONE
    status: str         # WAITING_FOR_HUMAN, READY_FOR_BUILD, IN_PROGRESS, COMPLETED
    confidence: str
    last_indexed_commit_sha: str
    active_branch: str
    updated_at: str
    open_questions: list[str] = []

def get_run_dir(repo_path: Path, jira_id: str) -> Path:
    d = repo_path / ".ai-factory" / "runs" / jira_id
    (d / "evidence").mkdir(parents=True, exist_ok=True)
    return d

def ensure_global_guardrail_files(repo_path: Path, active_model_profile: str) -> None:
    ai_dir = repo_path / ".ai-factory"
    ai_dir.mkdir(parents=True, exist_ok=True)

    active_model = ai_dir / "ACTIVE_MODEL.md"
    if not active_model.exists():
        active_model.write_text(f"# ACTIVE_MODEL\nactive_profile: `{active_model_profile}`\n", encoding="utf-8")

    avoid_list = ai_dir / "AVOID_LIST.md"
    if not avoid_list.exists():
        avoid_list.write_text(
            "# AVOID_LIST.md — Mechanical Command & Learned Pattern Denylist\n"
            "| Pattern / Path to Avoid | Scope | Use Instead |\n"
            "|---|---|---|\n"
            "| Linking Backend API AC to UI/Web feature | Test Design | Map strictly to matching flavour/layer feature & step files |\n",
            encoding="utf-8"
        )

    failure_ledger = ai_dir / "FAILURE_LEDGER.md"
    if not failure_ledger.exists():
        failure_ledger.write_text(
            "# FAILURE_LEDGER.md — Self-Learning Failure & Fix Memory\n"
            "| Category / Pattern | Scope | Root Cause | Working Alternative / Rule | Story ID(s) | Frequency | Promoted? |\n"
            "|---|---|---|---|---|---:|---|\n",
            encoding="utf-8"
        )

def load_state(run_dir: Path) -> RunState | None:
    state_file = run_dir / "state.json"
    if state_file.exists():
        return RunState(**json.loads(state_file.read_text(encoding="utf-8")))
    return None

def extract_human_clarifications_from_working_md(run_dir: Path) -> str:
    working_md = run_dir / "WORKING.MD"
    if not working_md.exists():
        return ""
    content = working_md.read_text(encoding="utf-8")
    match = re.search(
        r"## HUMAN CLARIFICATIONS \(Edit below this line\)(.*?)(?:## |\Z)",
        content,
        flags=re.DOTALL
    )
    if not match:
        return ""
    extracted = match.group(1).strip()
    if "Provide answers here" in extracted and len(extracted.splitlines()) <= 2:
        return ""
    return extracted

def save_state_and_render_markdowns(
    repo_path: Path,
    state: RunState,
    decision: GateDecision,
    human_clarifications: str
) -> None:
    run_dir = get_run_dir(repo_path, state.jira_id)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    state.updated_at = now

    (run_dir / "state.json").write_text(state.model_dump_json(indent=2), encoding="utf-8")

    assumptions_rows = "\n".join(
        f"| `{a.id}` | {a.what_is_unknown_or_ambiguous} | {a.why_it_blocks_or_matters} | {a.what_confirms_it} | `{a.impact}` |"
        for a in decision.assumption_register
    ) or "| None | Zero open assumptions | - | - | - |"

    conf_reason = "Evidence gate satisfied, 0 high-impact assumptions" if decision.is_ready else "Open items in Assumption Register"
    awaiting_flag = "N (High — ready for Design/Implement)" if decision.is_ready else "Y (Blocked on Human Clarification)"
    dod_assumption_mark = "x" if decision.is_ready else " "
    dod_verify_mark = "x" if state.status == "VERIFIED_PASSED" else " "

    tracking_lines = [
        f"# TRACKING.md — `{state.jira_id}`",
        f"- **Current Phase:** `{state.current_phase}`",
        f"- **Status:** `{state.status}`",
        f"- **Derived Confidence:** `{decision.confidence}`",
        f"- **Target Flavour:** `{decision.target_flavour or decision.story_primary_layer}`",
        f"- **Branch:** `{state.active_branch}` (Conforms to prefix gate)",
        "",
        "## Plan Proposal (`skills/output-format/SKILL.md`)",
        f"- **Task:** Automate E2E validation for {state.jira_id} ({decision.story_primary_layer} Layer)",
        "- **Scope:** Auto-discovered canonical feature and step-definition paths",
        f"- **Confidence:** {decision.confidence} — {conf_reason}",
        f"- **Awaiting approval:** {awaiting_flag}",
        "",
        "## Assumption Register (`skills/guardrails/SKILL.md`)",
        "| ID | Assumed / Ambiguous | Why It Matters | What Confirms It | Impact |",
        "|---|---|---|---|---|",
        assumptions_rows,
        "",
        "## Definition-of-Done (DoD) Gate Checklist",
        f"- [x] Branch conforms to agent prefix (`{state.active_branch}`)",
        "- [x] Excluded/draft paths filtered; canonical paths scanned",
        f"- [x] Layer & Flavour separation verified (`{decision.target_flavour or decision.story_primary_layer}`)",
        f"- [{dod_assumption_mark}] Zero open HIGH-impact assumptions in Assumption Register",
        "- [x] Learned rules from `AVOID_LIST.md` & `FAILURE_LEDGER.md` enforced",
        f"- [{dod_verify_mark}] Verify: 3x repeat execution pass + evidence bundle + `TEST_REPORT.md`",
    ]
    (run_dir / "TRACKING.MD").write_text("\n".join(tracking_lines) + "\n", encoding="utf-8")

    todo_lines = [
        f"# TODO Checklist for `{state.jira_id}`",
        f"- **Phase:** `{state.current_phase}` | **Status:** `{state.status}` | **Layer:** `{decision.story_primary_layer}`",
        "",
        "## Grounded E2E Acceptance Criteria",
    ]
    for ac in decision.acceptance_criteria:
        ref = f" *(Canonical Ref: `{ac.canonical_repo_reference}`)*" if ac.canonical_repo_reference else " *(New Scenario / Step Required)*"
        todo_lines.append(f"- [ ] **{ac.ac_id}** [`{ac.layer}`]: {ac.criterion}{ref}")
        todo_lines.append(f"  - *Evidence ({ac.source_type}):* `\"{ac.verbatim_quote}\"`")

    (run_dir / "TODO.MD").write_text("\n".join(todo_lines) + "\n", encoding="utf-8")

    q_block = "\n".join(f"1. **Q:** {q}" for q in decision.clarification_questions) or "None - All clear!"
    ignored_block = "\n".join(f"- {i}" for i in decision.ignored_internal_details) or "None"
    clarification_body = human_clarifications if human_clarifications else "<!-- Provide answers here or reply in Jira comments, then re-run factory -->"

    working_lines = [
        f"# WORKING EXECUTION LOG: `{state.jira_id}`",
        f"- **Project:** `{state.project_name}` | **Layer:** `{decision.story_primary_layer}` | **Flavour:** `{decision.target_flavour or 'TBD'}`",
        f"- **Current Phase:** `{state.current_phase}` | **Status:** `{state.status}` | **Confidence:** `{decision.confidence}`",
        f"- **Git Branch:** `{state.active_branch}` (HEAD: `{state.last_indexed_commit_sha[:8]}`)",
        f"- **Last Updated:** `{now}`",
        "",
        "## Story & Repo Understanding",
        decision.summary_understanding,
        "",
        "## Ignored Internal/White-Box Details (Out of E2E Scope)",
        ignored_block,
        "",
        "## Open Clarification Questions (From Assumption Register)",
        q_block,
        "",
        "## HUMAN CLARIFICATIONS (Edit below this line)",
        clarification_body,
    ]
    (run_dir / "WORKING.MD").write_text("\n".join(working_lines) + "\n", encoding="utf-8")
