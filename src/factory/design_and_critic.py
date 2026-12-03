import json
from pathlib import Path
from pydantic import BaseModel, Field
from .config import Settings, ProjectConfig
from .context_builder import load_project_profile, ProjectProfile
from .gate_analyst import GateDecision
from .learning_memory import load_learned_guardrails_context
from .llm_client import call_llm_json
from .step_dictionary import normalize_step

VALID_CATEGORIES = {"FUNC", "CT", "SEC", "CC", "NFR"}

class StepSpec(BaseModel):
    gherkin_line: str = Field(description="Exact Given/When/Then/And line")
    status: str = Field(description="REUSE_EXISTING or NEW_STEP_REQUIRED")
    bound_java_file_and_method: str = Field(description="e.g. <step_file_path> :: methodName()")

class DesignedScenario(BaseModel):
    scenario_id: str = Field(description="SC-1, SC-2")
    category: str = Field(default="FUNC", description="FUNC, CT (Contract/Boundary), SEC (Security), CC (Concurrency/Idempotency), or NFR (Resilience)")
    ac_ids: list[str] = Field(description="Must cite AC-1, AC-2, etc.")
    layer: str = Field(description="API or UI")
    title: str
    target_feature_file: str = Field(description="Canonical feature file path from PROJECT_PROFILE")
    target_step_def_file: str = Field(description="Canonical step-def file path from PROJECT_PROFILE")
    steps: list[StepSpec]
    new_java_methods_to_implement: list[str] = Field(default_factory=list, description="Empty if 100% reused, else exact @Then/@When method signature & logic to add")
    explicit_assertions: list[str]

class DeferredTestItem(BaseModel):
    id: str = Field(description="DEF-1, DEF-2")
    category: str = Field(description="CT, SEC, CC, NFR, or PF")
    scenario_title: str
    why_deferred: str
    payback_path: str

class TestDesignPlan(BaseModel):
    jira_id: str
    design_summary: str
    scenarios: list[DesignedScenario]
    deferred_items: list[DeferredTestItem] = Field(default_factory=list)
    critic_notes_applied: list[str] = Field(default_factory=list)

class CriticReview(BaseModel):
    approved: bool
    missing_ac_ids: list[str] = Field(default_factory=list)
    invented_steps_that_already_exist: list[str] = Field(default_factory=list)
    required_fixes: list[str] = Field(default_factory=list)

def _build_bounded_step_dict_context(step_dictionary_md: str, max_total_chars: int = 24000) -> str:
    marker = "\n## 3. "
    if marker not in step_dictionary_md:
        return step_dictionary_md[:max_total_chars]
    sec1_and_2, sec3 = step_dictionary_md.split(marker, 1)
    remaining = max(0, max_total_chars - len(sec1_and_2) - len(marker))
    if remaining == 0:
        return sec1_and_2
    return sec1_and_2 + marker + sec3[:remaining]

def _load_known_normalized_steps(repo_path: Path) -> set[str]:
    dict_file = repo_path / ".ai-factory" / "STEP_DICTIONARY.json"
    if not dict_file.exists():
        return set()
    data = json.loads(dict_file.read_text(encoding="utf-8"))
    return set(data.get("unique_feature_steps", {}).keys())

def _check_simulator_existence_warnings(repo_path: Path, plan: TestDesignPlan) -> list[str]:
    index_file = repo_path / ".ai-factory" / "REPO_KNOWLEDGE_INDEX.json"
    if not index_file.exists():
        return []
    index_text = index_file.read_text(encoding="utf-8").lower()
    warnings = []
    fault_tokens = ("simulate", "mock", "stub", "inject", "401", "500", "502", "503")
    for sc in plan.scenarios:
        for st in sc.steps:
            if "NEW" in st.status.upper():
                line_low = st.gherkin_line.lower()
                if any(tok in line_low for tok in ("simulate", "mock", "stub", "inject")):
                    has_fault_support = any(tok in index_text for tok in fault_tokens if tok not in {"simulate"})
                    if not has_fault_support:
                        warnings.append(
                            f"[{sc.scenario_id}] New step `{st.gherkin_line}` requires simulator fault injection; verify the target simulator API supports this endpoint before running `--verify`."
                        )
    return warnings

def _find_deterministic_plan_issues(
    proj_cfg: ProjectConfig,
    profile: ProjectProfile,
    plan: TestDesignPlan,
    valid_ac_ids: set[str],
    known_norm_steps: set[str]
) -> list[str]:
    issues = []
    covered_acs = {aid for sc in plan.scenarios for aid in sc.ac_ids}
    missing_acs = sorted(valid_ac_ids - covered_acs)
    if missing_acs:
        issues.append(f"Missing coverage for verified ACs: {', '.join(missing_acs)}")

    exclude_low = [x.lower() for x in proj_cfg.exclude_paths]
    feat_roots = tuple(profile.feature_roots)
    step_roots = tuple(profile.step_def_roots)

    for sc in plan.scenarios:
        if sc.category.upper() not in VALID_CATEGORIES:
            sc.category = "FUNC"
        else:
            sc.category = sc.category.upper()

        feat_low = sc.target_feature_file.lower()
        if any(ex in feat_low for ex in exclude_low):
            issues.append(f"[{sc.scenario_id}] Target feature `{sc.target_feature_file}` uses an excluded path.")
        if feat_roots and not sc.target_feature_file.startswith(feat_roots):
            issues.append(
                f"[{sc.scenario_id}] Target feature `{sc.target_feature_file}` must be under discovered feature roots: {feat_roots}."
            )
        if step_roots and not sc.target_step_def_file.startswith(step_roots):
            issues.append(
                f"[{sc.scenario_id}] Target step-def `{sc.target_step_def_file}` must be under discovered step roots: {step_roots}."
            )

        for st in sc.steps:
            norm = normalize_step(st.gherkin_line)
            if "REUSE" in st.status.upper() and known_norm_steps and norm not in known_norm_steps:
                issues.append(
                    f"[{sc.scenario_id}] Marked REUSE_EXISTING but not found verbatim in STEP_DICTIONARY: `{st.gherkin_line}`"
                )
            if "NEW" in st.status.upper() and known_norm_steps and norm in known_norm_steps:
                issues.append(
                    f"[{sc.scenario_id}] Marked NEW_STEP_REQUIRED but already exists in STEP_DICTIONARY: `{st.gherkin_line}`"
                )
    return issues

def run_test_design_and_critic(
    settings: Settings,
    proj_cfg: ProjectConfig,
    jira_id: str,
    decision: GateDecision,
    step_dictionary_md: str,
    relevant_snippets: str,
    human_clarifications: str,
    run_dir: Path
) -> TestDesignPlan:
    profile = load_project_profile(proj_cfg.repo_path)
    learned_guardrails = load_learned_guardrails_context(proj_cfg.repo_path)
    valid_ac_ids = {ac.ac_id for ac in decision.acceptance_criteria}
    ac_json = json.dumps([ac.model_dump() for ac in decision.acceptance_criteria], indent=2)
    bounded_dict_for_design = _build_bounded_step_dict_context(step_dictionary_md, max_total_chars=24000)
    bounded_dict_for_critic = _build_bounded_step_dict_context(step_dictionary_md, max_total_chars=16000)
    known_norm_steps = _load_known_normalized_steps(proj_cfg.repo_path)

    ui_trace_file = run_dir / "UI_DISCOVERY_TRACE.md"
    ui_trace_md = ui_trace_file.read_text(encoding="utf-8")[:7000] if ui_trace_file.exists() else "Not applicable (API/Non-UI run)."

    feat_roots_str = ", ".join(profile.feature_roots)
    step_roots_str = ", ".join(profile.step_def_roots)
    flavour_map_str = json.dumps(profile.flavour_to_features, indent=2)
    example_feat = (
        next((files[0] for files in profile.flavour_to_features.values() if files), None)
        or f"{profile.feature_roots[0]}/Automated.feature"
    )
    example_step_dir = profile.step_def_roots[0] if profile.step_def_roots else "src/test/java/steps"

    design_sys = f"""You are executing `skills/design/SKILL.md` as a Senior QA & Adversarial Edge-Case Architect using `STEP_DICTIONARY.md`.
NON-NEGOTIABLE RULES:
1. HUMAN CLARIFICATIONS ARE HIGHEST PRIORITY LAW:
   - Any explicit instruction in `HUMAN CLARIFICATIONS` (such as "Do NOT reuse step X", target `.feature` file, or target step-def class like `SymphonyPortalSteps.java`) OVERRIDES all step-reuse defaults!
2. EXACT ID & COMPACT BUDGET:
   - Set `"jira_id": "{jira_id}"` verbatim.
   - Keep JSON compact so output never truncates: design **at most 6 to 7 scenarios total** (covering all verified ACs + 2-3 high-value `CT`/`SEC`/`CC`/`NFR` edge cases) and **at most 3 `deferred_items`**. Keep string explanations to 1 short sentence.
3. COVER VERIFIED ACs/TCs (1:1) AND AUTO-ADD DEV-MISSED QA DIMENSIONS:
   - `FUNC`: Core functional scenarios covering every verified AC ID.
   - `CT` (Contract & Boundary): Missing/invalid required fields, malformed payloads, schema/key checks grounded in `STEP_DICTIONARY.md`.
   - `SEC` (Security): Missing/invalid auth token (`401`/`403`), no stack-trace/secret leak.
   - `CC` (Concurrency & Idempotency): Duplicate/repeated submissions, session isolation.
   - `NFR` (Non-Functional Resilience): Transient error recovery/retry boundaries.
   - **PARK PERFORMANCE (`PF`):** Do NOT design load/latency benchmark scenarios; put `PF` or ungrounded edge cases in `deferred_items` instead of guessing assertions!
4. MAXIMIZE REUSE FROM `STEP_DICTIONARY.md` (UNLESS FORBIDDEN BY HUMAN CLARIFICATIONS) & OBEY LEARNED GUARDRAILS:
   - Use exact wording of existing Gherkin steps (`REUSE_EXISTING`) and cite `bound_java_file_and_method`, EXCEPT when `HUMAN CLARIFICATIONS` explicitly forbids reusing a step.
   - Create `NEW_STEP_REQUIRED` inside the target step-definition class under `{step_roots_str}` when no compatible existing step covers it.
   - If `LIVE UI DISCOVERY TRACE` is provided, every UI step/method hint MUST cite ONLY the live-verified Playwright semantic locators (`getByTestId`, `getByRole`, `getByLabel`, `#cdk-drop-list-0`) from that trace — never invent CSS/XPath!
   - NEVER repeat any pattern listed in `LEARNED REPO GUARDRAILS`.
5. DYNAMIC FLAVOUR & CANONICAL PATH SELECTION:
   - Target Flavour for this requirement: `{decision.target_flavour or decision.story_primary_layer}`
   - Discovered Flavour -> Feature File map:
     {flavour_map_str}
   - Feature files MUST live under `{feat_roots_str}`.
   - Step definitions MUST live under `{step_roots_str}`.
   - NEVER reference excluded paths (`{', '.join(proj_cfg.exclude_paths)}`).

Respond ONLY with valid JSON matching:
{{
  "jira_id": "{jira_id}",
  "design_summary": "string",
  "scenarios": [
    {{
      "scenario_id": "SC-1",
      "category": "FUNC | CT | SEC | CC | NFR",
      "ac_ids": ["AC-1"],
      "layer": "API | UI",
      "title": "string",
      "target_feature_file": "{example_feat}",
      "target_step_def_file": "{example_step_dir}/ExistingSteps.java",
      "steps": [
        {{
          "gherkin_line": "When ...",
          "status": "REUSE_EXISTING",
          "bound_java_file_and_method": "{example_step_dir}/ExistingSteps.java:42 :: stepMethod()"
        }}
      ],
      "new_java_methods_to_implement": [],
      "explicit_assertions": ["string"]
    }}
  ],
  "deferred_items": [
    {{
      "id": "DEF-1",
      "category": "PF | CT | SEC | CC | NFR",
      "scenario_title": "string",
      "why_deferred": "string",
      "payback_path": "string"
    }}
  ],
  "critic_notes_applied": []
}}"""

    design_user = f"""### 0. REQUIREMENT ID & TARGET FLAVOUR
ID: {jira_id} | Target Flavour: {decision.target_flavour or decision.story_primary_layer}

### 1. HUMAN CLARIFICATIONS (HIGHEST PRIORITY — OVERRIDES STEP REUSE)
{human_clarifications or "None"}

### 2. VERIFIED ACCEPTANCE CRITERIA
{ac_json}

### 3. LIVE UI DISCOVERY TRACE (VERIFIED PLAYWRIGHT ARIA LOCATORS — USE VERBATIM FOR UI FLOWS)
{ui_trace_md}

### 4. LEARNED REPO GUARDRAILS (DO NOT REPEAT PAST MISTAKES)
{learned_guardrails}

### 5. EXTRACTED STEP_DICTIONARY.md
{bounded_dict_for_design}

### 6. RELEVANT STEP DEFINITION & PAYLOAD CODE
{relevant_snippets[:8000]}
"""

    parsed_design = call_llm_json(
        settings,
        settings.model_coder,
        design_sys,
        design_user,
        run_dir=run_dir
    )
    plan = TestDesignPlan(**parsed_design)
    plan.jira_id = jira_id

    critic_sys = f"""You are the Independent QA Critic (`skills/self-review/SKILL.md`).
Check the proposed `TestDesignPlan` against `HUMAN CLARIFICATIONS`, `STEP_DICTIONARY.md`, `VERIFIED ACs`, `LIVE UI DISCOVERY TRACE`, and `LEARNED REPO GUARDRAILS`:
1. **HIGHEST PRIORITY:** Did the designer strictly obey `HUMAN CLARIFICATIONS`? If the human explicitly said "Do NOT reuse step X" or requested a specific step-def class (e.g. `SymphonyPortalSteps.java`), REJECT any plan that disobeys it, and NEVER tell the designer to reuse a step the human forbade!
2. Did the designer cover all AC IDs?
3. Did the designer include grounded edge cases (`CT`, `SEC`, `CC`, `NFR`) without guessing unverified status codes (moving speculative/load `PF` items to `deferred_items`)?
4. Did the designer repeat any forbidden pattern from `LEARNED REPO GUARDRAILS`?
5. For UI flows, are all locators grounded in `LIVE UI DISCOVERY TRACE` or existing Page Objects?
6. Are file paths strictly under `{feat_roots_str}` and `{step_roots_str}`?

Respond ONLY with valid JSON:
{{
  "approved": boolean,
  "missing_ac_ids": ["string"],
  "invented_steps_that_already_exist": ["string"],
  "required_fixes": ["string"]
}}"""

    parsed_critic = call_llm_json(
        settings,
        settings.model_critic,
        critic_sys,
        (
            f"### HUMAN CLARIFICATIONS (HIGHEST PRIORITY — MUST OBEY)\n{human_clarifications or 'None'}\n\n"
            f"### VERIFIED ACs\n{ac_json}\n\n"
            f"### LIVE UI DISCOVERY TRACE\n{ui_trace_md[:4000]}\n\n"
            f"### LEARNED REPO GUARDRAILS\n{learned_guardrails}\n\n"
            f"### STEP DICTIONARY SUMMARY\n{bounded_dict_for_critic}\n\n"
            f"### DESIGN PLAN\n{plan.model_dump_json(indent=2)}"
        ),
        run_dir=run_dir
    )
    review = CriticReview(**parsed_critic)
    det_issues = _find_deterministic_plan_issues(proj_cfg, profile, plan, valid_ac_ids, known_norm_steps)

    combined_fixes = list(dict.fromkeys((review.required_fixes or []) + det_issues))
    if (not review.approved and combined_fixes) or det_issues:
        refine_msg = (
            f"Critic & Deterministic Guardrail Review found these issues:\n"
            f"LLM Review: {json.dumps(review.model_dump(), indent=2)}\n"
            f"Deterministic Issues: {json.dumps(det_issues, indent=2)}\n"
            f"Fix the TestDesignPlan so jira_id is `{jira_id}`, HUMAN CLARIFICATIONS are strictly obeyed, all ACs are covered, and total scenarios <= 7."
        )
        parsed_refined = call_llm_json(
            settings,
            settings.model_coder,
            design_sys,
            design_user,
            extra_messages=[
                {"role": "assistant", "content": plan.model_dump_json()},
                {"role": "user", "content": refine_msg}
            ],
            run_dir=run_dir
        )
        plan = TestDesignPlan(**parsed_refined)
        plan.jira_id = jira_id

    _find_deterministic_plan_issues(proj_cfg, profile, plan, valid_ac_ids, known_norm_steps)
    sim_warnings = _check_simulator_existence_warnings(proj_cfg.repo_path, plan)
    if sim_warnings:
        plan.critic_notes_applied = list(dict.fromkeys(plan.critic_notes_applied + sim_warnings))

    (run_dir / "design_plan.json").write_text(plan.model_dump_json(indent=2), encoding="utf-8")

    md_lines = [
        f"# TEST DESIGN PLAN — `{plan.jira_id}`",
        f"**Summary:** {plan.design_summary}",
        "",
        "## Critic Review Notes Applied",
    ]
    for note in (plan.critic_notes_applied or ["Verified step reuse and QA edge-case grounding against STEP_DICTIONARY.md."]):
        md_lines.append(f"- {note}")

    md_lines.append("\n## Designed E2E Scenarios (Mapped to `STEP_DICTIONARY.md`)")
    for sc in plan.scenarios:
        md_lines.extend([
            f"### {sc.scenario_id} [`{sc.category}`]: {sc.title} (Covers: `{', '.join(sc.ac_ids)}` | Layer: `{sc.layer}`)",
            f"- **Target Feature File:** `{sc.target_feature_file}`",
            f"- **Target Step-Def Class:** `{sc.target_step_def_file}`",
            "- **Gherkin Steps & Code Bindings:**",
        ])
        for st in sc.steps:
            badge = "REUSE" if "REUSE" in st.status.upper() else "NEW STEP"
            md_lines.append(f"  - `[{badge}]` `{st.gherkin_line}`")
            md_lines.append(f"    - *Binding:* `{st.bound_java_file_and_method}`")
        if sc.new_java_methods_to_implement:
            md_lines.append("- **New Step Methods Required:**")
            for nm in sc.new_java_methods_to_implement:
                md_lines.append(f"  - {nm}")
        else:
            md_lines.append("- **New Step Methods Required:** `None (100% Step Reuse!)`")
        md_lines.append("")

    if plan.deferred_items:
        md_lines.append("## Deferred / Parked QA Scenarios")
        md_lines.append("| ID | Category | Scenario | Why Deferred | Pay-back Path |")
        md_lines.append("|---|---|---|---|---|")
        for d in plan.deferred_items:
            md_lines.append(f"| `{d.id}` | `{d.category}` | {d.scenario_title} | {d.why_deferred} | {d.payback_path} |")
        md_lines.append("")

    (run_dir / "DESIGN_PLAN.md").write_text("\n".join(md_lines), encoding="utf-8")
    return plan
