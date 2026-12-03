from datetime import datetime, timezone
from pathlib import Path
from .config import Settings, ProjectConfig
from .context_builder import StackEvidence
from .gate_analyst import GateDecision
from .llm_client import call_llm_chat

def _gather_canonical_samples(repo_path: Path, content_index: dict[str, dict]) -> str:
    """Collects canonical features, properties, and step-def/API code for deep business synthesis."""
    chunks = []
    for path, meta in content_index.items():
        if meta.get("type") == "FEATURE":
            chunks.append(
                f"=== FEATURE FILE: {path} [LAYER: {meta.get('layer')} | FLAVOUR: {meta.get('flavour', 'API')}] ===\n"
                f"{meta.get('content', '')[:4000]}"
            )
    for path, meta in content_index.items():
        if meta.get("type") == "CONFIG":
            chunks.append(f"=== CONFIG/PROPERTIES: {path} ===\n{meta.get('content', '')[:2500]}")
    code_count = 0
    for path, meta in content_index.items():
        if meta.get("type") == "CODE_OR_PAYLOAD" and meta.get("canonical"):
            chunks.append(
                f"=== CODE/STEP-DEF/PAYLOAD: {path} [LAYER: {meta.get('layer')} | FLAVOUR: {meta.get('flavour', 'API')}] ===\n"
                f"{meta.get('content', '')[:3000]}"
            )
            code_count += 1
            if code_count >= 12:
                break
    return "\n\n".join(chunks)

def ensure_or_update_project_knowledge(
    settings: Settings,
    proj_cfg: ProjectConfig,
    evidence: StackEvidence,
    content_index: dict[str, dict],
    head_sha: str,
    changed_files: list[str],
    force_rebuild: bool = False,
    run_dir: Path | None = None
) -> None:
    repo_path = proj_cfg.repo_path
    ai_dir = repo_path / ".ai-factory"
    ai_dir.mkdir(parents=True, exist_ok=True)

    project_base_file = ai_dir / "PROJECT_BASE.md"
    business_kb_file = ai_dir / "BUSINESS_KNOWLEDGE.md"
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    if not project_base_file.exists() or not business_kb_file.exists() or force_rebuild:
        samples = _gather_canonical_samples(repo_path, content_index)
        flavours_str = ", ".join(evidence.discovered_flavours) or evidence.test_layers

        base_prompt = f"""You are executing `skills/analyze/SKILL.md` and `skills/project-docs-schema/SKILL.md`.
Analyze the actual repository files below for project `{repo_path.name}` and generate a comprehensive, evidence-backed `PROJECT_BASE.md` using the 13-section schema.
Every claim MUST cite actual file paths from the input. Never invent endpoints or classes.

Required 13 Sections:
# PROJECT_BASE.md — `{repo_path.name}`
- **current_phase:** `EVIDENCE`
- **classification:** `{evidence.classification}`
- **test_layers:** `{evidence.test_layers}`
- **discovered_flavours:** `{flavours_str}`
- **last_verified_state:** `{head_sha}` (`{now}`)

## 1. Project Overview & Domain Purpose (Systems under test and distinct test flavours/channels discovered)
## 2. Tech Stack & Frameworks
## 3. Folder Structure & Canonical Package Layout
## 4. Environments & Configuration Properties (Cite actual .properties/config keys and base URLs)
## 5. API Endpoint, Protocol & Channel Inventory (Method/Protocol, Path/Bind/Endpoint, Service, Auth, Covered-by file)
## 6. Reusable Components, Step Definitions & Helpers Catalog (Cite actual classes & methods)
## 7. Reconstructed End-to-End Business Flows (Explain each business workflow and how flavours differ)
## 8. Test Case <-> Business Scenario Mapping (Markdown Table: Scenario Name | Feature File | Flavour/Layer | Business Flow)
## 9. Test Data & Payload Strategy
## 10. Execution & Reporting Setup (Runners, tags, reporting)
## 11. Known Gaps & Excluded Legacy/Draft Paths (`{', '.join(proj_cfg.exclude_paths)}`)
## 12. Coding & BDD Conventions
## 13. Architecture Notes (Max 6 evidence-backed bullets)
"""
        base_md_text = call_llm_chat(
            settings,
            settings.model_analyst,
            "You are a Principal Systems & QA Architect documenting an existing codebase with 100% file-cited accuracy.",
            f"{base_prompt}\n\n### REPOSITORY SOURCE SAMPLES\n{samples}",
            run_dir=run_dir
        )
        project_base_file.write_text(base_md_text.strip() + "\n", encoding="utf-8")

        biz_prompt = f"""Generate `BUSINESS_KNOWLEDGE.md` for `{repo_path.name}` so Engineers, Product Owners, Support Teams, and AI Agents can understand the functional domain, test flavours (`{flavours_str}`), and business use cases without reading code.
Cite the exact `.feature` or test files for every flow.

Include:
# BUSINESS_KNOWLEDGE.md — Functional & Support Guide (`{repo_path.name}`)
## 1. Executive Summary: What `{repo_path.name}` Does
## 2. Core Domain Terminology, Actors & Channels (`{flavours_str}`)
## 3. Detailed End-to-End Business Use Cases & Functional Flows (Plain-English step-by-step flows, expected status codes, error handling, and differences between flavours/channels)
## 4. Scenario Reference Catalog for Support & QA (Table mapping business use cases to `.feature` scenarios and flavours)
## 5. Verified Requirement Rules & Human Clarifications Ledger
<!-- New verified requirements and human clarifications are appended below automatically -->
"""
        biz_md_text = call_llm_chat(
            settings,
            settings.model_analyst,
            "You are a Principal Domain Architect writing a crystal-clear Business & Support Knowledge Guide from repo evidence.",
            f"{biz_prompt}\n\n### REPOSITORY SOURCE SAMPLES\n{samples}",
            run_dir=run_dir
        )
        business_kb_file.write_text(biz_md_text.strip() + "\n", encoding="utf-8")
        return

    existing_base = project_base_file.read_text(encoding="utf-8")
    if head_sha not in existing_base and changed_files and changed_files != ["INITIAL_OR_UPDATED"]:
        delta_samples = "\n".join(
            f"Changed File: {f}\n{content_index[f]['content'][:2000]}"
            for f in changed_files if f in content_index
        )
        if delta_samples:
            delta_summary = call_llm_chat(
                settings,
                settings.model_analyst,
                "Summarize the new endpoints, scenarios, or reusable steps added in these changed files in 3-5 concise bullets citing file paths.",
                delta_samples,
                run_dir=run_dir
            )
            update_block = f"\n\n### Incremental Repo Sync (`{head_sha[:8]}` on `{now}`)\n{delta_summary.strip()}\n"
            project_base_file.write_text(existing_base + update_block, encoding="utf-8")

def append_verified_story_to_knowledge_base(
    repo_path: Path,
    jira_id: str,
    story_summary: str,
    decision: GateDecision,
    human_clarifications: str
) -> None:
    """Appends verified business rules & clarifications into BUSINESS_KNOWLEDGE.md and PROJECT_BASE.md without overwriting."""
    if not decision.is_ready:
        return

    ai_dir = repo_path / ".ai-factory"
    biz_file = ai_dir / "BUSINESS_KNOWLEDGE.md"
    base_file = ai_dir / "PROJECT_BASE.md"
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    if biz_file.exists():
        biz_text = biz_file.read_text(encoding="utf-8")
        marker = f"### [{jira_id}]"
        if marker not in biz_text:
            ac_lines = "\n".join(
                f"- **{ac.ac_id}** [`{ac.layer}`]: {ac.criterion}" +
                (f" *(Ref: `{ac.canonical_repo_reference}`)*" if ac.canonical_repo_reference else "")
                for ac in decision.acceptance_criteria
            )
            clar_block = f"\n**Verified Human Clarifications:**\n{human_clarifications}\n" if human_clarifications else ""
            entry = (
                f"\n{marker} {story_summary} (Verified: {now})\n"
                f"**Business Flow Summary:** {decision.summary_understanding}\n"
                f"**Grounded E2E Rules:**\n{ac_lines}\n"
                f"{clar_block}"
            )
            biz_file.write_text(biz_text.rstrip() + "\n" + entry, encoding="utf-8")

    if base_file.exists():
        base_text = base_file.read_text(encoding="utf-8")
        if f"| `{jira_id}: " not in base_text:
            new_rows = "\n".join(
                f"| `{jira_id}: {ac.ac_id}` | `{ac.canonical_repo_reference or 'Pending New Scenario'}` | `{ac.layer}` | {ac.criterion} |"
                for ac in decision.acceptance_criteria
            )
            base_file.write_text(
                base_text.rstrip() + f"\n\n### Story Mapping Addition (`{jira_id}` - `{now}`)\n"
                "| Story / AC | Canonical Feature Ref | Layer | Verified Business Rule |\n|---|---|---|---|\n" + new_rows + "\n",
                encoding="utf-8"
            )
