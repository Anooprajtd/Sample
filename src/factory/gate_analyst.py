import json
from pathlib import Path
from pydantic import BaseModel, Field
from .config import Settings, ProjectConfig
from .context_builder import load_project_profile
from .jira_client import JiraStoryBundle
from .llm_client import call_llm_json

class AssumptionItem(BaseModel):
    id: str = Field(description="A-1, A-2")
    what_is_unknown_or_ambiguous: str
    why_it_blocks_or_matters: str
    what_confirms_it: str
    impact: str = Field(default="HIGH", description="HIGH or LOW")

class AcceptanceCriterion(BaseModel):
    ac_id: str = Field(description="AC-1, AC-2")
    layer: str = Field(description="Strictly 'API' or 'UI'")
    criterion: str
    source_type: str = Field(default="JIRA", description="JIRA, OKF, FILE_SPEC, FILE_TC_LIST, HUMAN_CLARIFICATION, or REPO_FILE")
    verbatim_quote: str
    canonical_repo_reference: str = Field(default="", description="Must be a valid canonical path in the repo or empty")

class GateDecision(BaseModel):
    story_primary_layer: str = Field(description="API, UI, or MIXED")
    target_flavour: str = Field(default="", description="Discovered project flavour e.g. SMPP, SMPP_SMSC, API, WEB, or BOTH")
    narrative_classification: str = Field(
        default="EXPLICIT_AC",
        description="EXPLICIT_AC, BUG_WITH_EXPECTED_RESULT, or REPRO_STEPS_ONLY"
    )
    confidence: str = Field(description="High, Med, or Low (derived from evidence)")
    is_ready: bool
    summary_understanding: str
    ignored_internal_details: list[str] = Field(default_factory=list)
    acceptance_criteria: list[AcceptanceCriterion] = Field(default_factory=list)
    assumption_register: list[AssumptionItem] = Field(default_factory=list)
    clarification_questions: list[str] = Field(default_factory=list)

def detect_story_layer(story: JiraStoryBundle, human_clarifications: str) -> str:
    combined = f"{story.summary}\n{story.description}\n{human_clarifications}".lower()
    api_hits = sum(1 for k in ["api", "endpoint", "smpp", "bind", "webhook", "payload", "http", "4xx", "5xx", "handoff", "rest"] if k in combined)
    ui_hits = sum(1 for k in ["browser", "screen", "button", "login page", "ui", "selenium", "playwright", "click", "modal"] if k in combined)
    if api_hits > 0 and ui_hits == 0:
        return "API"
    if ui_hits > 0 and api_hits == 0:
        return "UI"
    return "API" if api_hits >= ui_hits else "MIXED"

def evaluate_story_readiness(
    settings: Settings,
    proj_cfg: ProjectConfig,
    story: JiraStoryBundle,
    project_base_md: str,
    relevant_repo_snippets: str,
    human_clarifications: str,
    detected_layer: str,
    run_dir: Path | None = None
) -> GateDecision:
    profile = load_project_profile(proj_cfg.repo_path)
    comments_text = "\n".join(f"[{c.author}]: {c.body}" for c in story.comments)
    src_type = getattr(story, "source_type", "JIRA")
    issue_type = getattr(story, "issue_type", "Story")
    has_explicit_tcs = getattr(story, "has_explicit_test_cases", False)
    flavour_map_json = json.dumps(profile.flavour_to_features, indent=2)

    tc_mode_instruction = ""
    if has_explicit_tcs and src_type == "FILE_TC_LIST":
        tc_mode_instruction = """
7. PRE-WRITTEN TEST CASE LIST DETECTED (`FILE_TC_LIST`):
   The local input file already contains explicit test cases or scenarios. Extract EVERY listed test case 1:1 as a distinct AcceptanceCriterion (`AC-1`, `AC-2`, ...) so none are dropped."""

    system_prompt = f"""You are a Zero-Assumption E2E Test Architect following the Cline Guardrail Framework.

NON-NEGOTIABLE GUARDRAILS:
1. READ `HUMAN CLARIFICATIONS` FIRST:
   Statements in `HUMAN CLARIFICATIONS` are final law and override Jira descriptions/comments. Never re-ask a question already answered there.
2. NEVER CONFUSE "STEPS TO REPRODUCE" WITH ACCEPTANCE CRITERIA:
   - Inspect whether the ticket (Issue Type: `{issue_type}`) contains explicit **Acceptance Criteria / Expected Behavior** vs. **Steps to Reproduce / Actual (Buggy) Behavior**.
   - **Steps to Reproduce** (e.g. "Step 1: Send MO with test_type=Agent; Step 2: Send second MO without test_type") are a SINGLE multi-step test trigger sequence (`Given`/`When`)—NEVER split Step 1 and Step 2 of a reproduction flow into separate `AC-1` and `AC-2` items!
   - **Actual / Observed Result** describes the bug—NEVER turn buggy actual behavior into an Acceptance Criterion.
   - If the ticket only gives **Steps to Reproduce** (or a summary title like "MO with different test_type should be rejected") WITHOUT explicit **Acceptance Criteria / Expected Verification Contract** (e.g., exact expected HTTP rejection status code like 400 vs 422, expected error response message/code, or whether same `test_type` must still succeed), and `HUMAN CLARIFICATIONS` has not answered it:
     * Set `"narrative_classification": "REPRO_STEPS_ONLY"`.
     * Log a `HIGH` impact item in `assumption_register` asking the human to confirm the Expected Acceptance Criteria (exact rejection HTTP status code, expected error payload/message, and positive/negative cases).
3. STRICT CANONICAL PATHS ONLY:
   You may ONLY cite repository files that appear in `CANONICAL REPOSITORY FILES` (under `{', '.join(profile.feature_roots + profile.step_def_roots)}`).
   NEVER cite files from excluded/draft folders (`{', '.join(proj_cfg.exclude_paths)}`).
4. DYNAMIC FLAVOUR & TARGET FEATURE-FILE DISAMBIGUATION:
   This repository has the following discovered test flavours and `.feature` files:
   {flavour_map_json}
   - If the requirement could apply to more than one flavour OR it is ambiguous which `.feature` file should receive the new scenarios, and `HUMAN CLARIFICATIONS` has not specified it, log a `HIGH` impact item in `assumption_register` and ask the human which flavour and `.feature` file to target.
5. BLACK-BOX E2E ONLY:
   Exclude internal database tables and internal memory counters into `ignored_internal_details`.
6. ZERO-ASSUMPTION GATE:
   If ANY `HIGH` impact item exists in `assumption_register` or `clarification_questions` is non-empty, you MUST set `is_ready: false` and `confidence: "Low"`.{tc_mode_instruction}

Respond ONLY with valid JSON matching this schema:
{{
  "story_primary_layer": "API | UI | MIXED",
  "target_flavour": "string (e.g. API, SMPP, SMPP_SMSC, WEB, BOTH, or UNKNOWN)",
  "narrative_classification": "EXPLICIT_AC | BUG_WITH_EXPECTED_RESULT | REPRO_STEPS_ONLY",
  "confidence": "High | Med | Low",
  "is_ready": boolean,
  "summary_understanding": "string",
  "ignored_internal_details": ["string"],
  "acceptance_criteria": [
    {{
      "ac_id": "AC-1",
      "layer": "API | UI",
      "criterion": "Complete end-to-end expected behavior (including multi-step trigger + expected outcome)",
      "source_type": "{src_type} | HUMAN_CLARIFICATION | REPO_FILE",
      "verbatim_quote": "string",
      "canonical_repo_reference": "valid canonical path or empty string"
    }}
  ],
  "assumption_register": [
    {{
      "id": "A-1",
      "what_is_unknown_or_ambiguous": "string",
      "why_it_blocks_or_matters": "string",
      "what_confirms_it": "string",
      "impact": "HIGH | LOW"
    }}
  ],
  "clarification_questions": ["string"]
}}"""

    user_prompt = f"""### 1. HUMAN CLARIFICATIONS (HIGHEST PRIORITY - CHECK FIRST)
{human_clarifications or "None provided yet."}

### 2. PROJECT_PROFILE & PROJECT_BASE.md (DISCOVERED FLAVOURS: {', '.join(profile.discovered_flavours)})
{project_base_md}

### 3. CANONICAL REPOSITORY FILES (LAYER-FILTERED FOR `{detected_layer}`)
{relevant_repo_snippets}

### 4. REQUIREMENT INPUT ({src_type} | Issue Type: {issue_type}): {story.jira_id}
Summary: {story.summary}
Description:
{story.description}

### 5. COMMENTS / NOTES
{comments_text or "None"}
"""

    parsed = call_llm_json(
        settings,
        settings.model_analyst,
        system_prompt,
        user_prompt,
        run_dir=run_dir
    )
    decision = GateDecision(**parsed)

    # Deterministic guardrail: if ticket only had repro steps and no human clarification was provided yet, force HIGH assumption
    if decision.narrative_classification.upper() == "REPRO_STEPS_ONLY" and not human_clarifications.strip():
        has_repro_high = any(a.impact.upper() == "HIGH" for a in decision.assumption_register)
        if not has_repro_high:
            decision.assumption_register.append(AssumptionItem(
                id="A-REPRO-1",
                what_is_unknown_or_ambiguous="Ticket provides Steps to Reproduce rather than explicit Acceptance Criteria / Expected HTTP contract.",
                why_it_blocks_or_matters="Repro steps describe how to trigger the issue, not the complete expected HTTP status code, error payload, or positive regression rules.",
                what_confirms_it="Confirm the expected Acceptance Criteria (exact HTTP status codes, error response body, and positive/negative cases) in WORKING.MD.",
                impact="HIGH"
            ))

    exclude_low = [x.lower() for x in proj_cfg.exclude_paths]
    for ac in decision.acceptance_criteria:
        ref_low = ac.canonical_repo_reference.lower()
        if any(ex in ref_low for ex in exclude_low):
            ac.canonical_repo_reference = ""
        if ac.layer.upper() == "API" and ("_ui" in ref_low or "ui(" in ref_low):
            decision.assumption_register.append(AssumptionItem(
                id=f"A-LAYER-{ac.ac_id}",
                what_is_unknown_or_ambiguous=f"{ac.ac_id} is an API requirement but attempted to reference UI file '{ac.canonical_repo_reference}'.",
                why_it_blocks_or_matters="Backend API validation must not be coupled to UI test flows.",
                what_confirms_it=f"Specify the canonical API feature file or confirm {ac.ac_id} is API-only.",
                impact="HIGH"
            ))
            ac.canonical_repo_reference = ""

    high_assumptions = [a for a in decision.assumption_register if a.impact.upper() == "HIGH"]
    if high_assumptions or decision.clarification_questions:
        decision.is_ready = False
        decision.confidence = "Low"
        for a in high_assumptions:
            q_text = f"[{a.id}] {a.what_is_unknown_or_ambiguous} -> {a.what_confirms_it}"
            if q_text not in decision.clarification_questions:
                decision.clarification_questions.append(q_text)
    elif decision.acceptance_criteria:
        decision.is_ready = True
        decision.confidence = "High"

    return decision
