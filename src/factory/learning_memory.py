import json
import re
from datetime import datetime, timezone
from pathlib import Path
from pydantic import BaseModel, Field

class LearnedLesson(BaseModel):
    signature: str
    category: str  # COMPILE_ROLLBACK, ASSERTION_GUARD_BLOCK, HEALED_TEST_BUG, APP_DEFECT, ENV_FLAKY
    scope: str     # Compile/Java, Heal/Assertion, Test/Design, App/Defect, Env/Network
    bad_pattern: str
    root_cause: str
    working_alternative: str
    jira_ids: list[str] = Field(default_factory=list)
    frequency: int = 1
    promoted: bool = False
    last_seen: str = ""

class LearningMemoryStore(BaseModel):
    lessons: list[LearnedLesson] = Field(default_factory=list)

def _memory_file(repo_path: Path) -> Path:
    ai_dir = repo_path / ".ai-factory"
    ai_dir.mkdir(parents=True, exist_ok=True)
    return ai_dir / "LEARNING_MEMORY.json"

def load_learning_memory(repo_path: Path) -> LearningMemoryStore:
    mf = _memory_file(repo_path)
    if mf.exists():
        try:
            return LearningMemoryStore(**json.loads(mf.read_text(encoding="utf-8")))
        except Exception:
            pass
    return LearningMemoryStore()

def _clean_cell(text: str, max_len: int = 180) -> str:
    return " ".join(text.replace("|", "/").splitlines()).strip()[:max_len]

def _sync_markdown_ledgers(repo_path: Path, store: LearningMemoryStore) -> None:
    ai_dir = repo_path / ".ai-factory"
    ai_dir.mkdir(parents=True, exist_ok=True)

    # 1. Render FAILURE_LEDGER.md
    ledger_lines = [
        "# FAILURE_LEDGER.md — Self-Learning Failure & Fix Memory",
        "| Category / Pattern | Scope | Root Cause | Working Alternative / Rule | Story ID(s) | Frequency | Promoted? |",
        "|---|---|---|---|---|---:|---|",
    ]
    for les in store.lessons:
        ids = ", ".join(les.jira_ids[-5:])
        prom = "Yes" if les.promoted else "No"
        ledger_lines.append(
            f"| `{_clean_cell(les.bad_pattern, 90)}` | `{les.scope}` | "
            f"{_clean_cell(les.root_cause, 140)} | {_clean_cell(les.working_alternative, 160)} | "
            f"`{ids}` | {les.frequency} | **{prom}** |"
        )
    (ai_dir / "FAILURE_LEDGER.md").write_text("\n".join(ledger_lines) + "\n", encoding="utf-8")

    # 2. Append newly promoted lessons into AVOID_LIST.md (preserving existing manual rows)
    avoid_file = ai_dir / "AVOID_LIST.md"
    if not avoid_file.exists():
        avoid_file.write_text(
            "# AVOID_LIST.md — Mechanical Command & Learned Pattern Denylist\n"
            "| Pattern / Path to Avoid | Scope | Use Instead |\n"
            "|---|---|---|\n",
            encoding="utf-8"
        )

    existing_avoid = avoid_file.read_text(encoding="utf-8")
    new_rows = []
    for les in store.lessons:
        if not les.promoted:
            continue
        pat_clean = _clean_cell(les.bad_pattern, 110)
        if pat_clean in existing_avoid:
            continue
        alt_clean = _clean_cell(les.working_alternative, 180)
        new_rows.append(f"| `{pat_clean}` | `{les.scope}` | {alt_clean} |")

    if new_rows:
        avoid_file.write_text(existing_avoid.rstrip() + "\n" + "\n".join(new_rows) + "\n", encoding="utf-8")

def record_learning_event(
    repo_path: Path,
    category: str,
    signature: str,
    bad_pattern: str,
    root_cause: str,
    working_alternative: str,
    jira_id: str,
    scope: str = "Test/Code",
    auto_promote_threshold: int = 1
) -> LearnedLesson:
    """
    Records failures, compile rollbacks, assertion blocks, app defects, env outages,
    and successful heals so future runs learn and never repeat the same mistake.
    """
    store = load_learning_memory(repo_path)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    norm_sig = re.sub(r"\s+", " ", signature).strip()[:160]

    existing = next((l for l in store.lessons if l.signature == norm_sig and l.category == category), None)
    if existing:
        existing.frequency += 1
        if jira_id and jira_id not in existing.jira_ids:
            existing.jira_ids.append(jira_id)
        if working_alternative and len(working_alternative) > len(existing.working_alternative):
            existing.working_alternative = working_alternative
        existing.last_seen = now
        if existing.frequency >= auto_promote_threshold and category in {
            "COMPILE_ROLLBACK", "ASSERTION_GUARD_BLOCK", "HEALED_TEST_BUG"
        }:
            existing.promoted = True
        lesson = existing
    else:
        should_promote = (auto_promote_threshold <= 1) and category in {
            "COMPILE_ROLLBACK", "ASSERTION_GUARD_BLOCK", "HEALED_TEST_BUG"
        }
        lesson = LearnedLesson(
            signature=norm_sig,
            category=category,
            scope=scope,
            bad_pattern=bad_pattern[:140],
            root_cause=root_cause[:260],
            working_alternative=working_alternative[:260],
            jira_ids=[jira_id] if jira_id else [],
            frequency=1,
            promoted=should_promote,
            last_seen=now
        )
        store.lessons.append(lesson)

    _memory_file(repo_path).write_text(store.model_dump_json(indent=2), encoding="utf-8")
    _sync_markdown_ledgers(repo_path, store)
    return lesson

def get_known_defect_or_env_hint(repo_path: Path, failure_signature: str) -> str | None:
    """Checks past memory to immediately recognize recurring ENV_FLAKY or known APP_DEFECT signatures."""
    store = load_learning_memory(repo_path)
    norm_sig = re.sub(r"\s+", " ", failure_signature).strip()[:160]
    for les in store.lessons:
        if les.signature == norm_sig and les.category in {"APP_DEFECT", "ENV_FLAKY"}:
            return (
                f"Known historical {les.category} (seen {les.frequency}x in {', '.join(les.jira_ids[-3:])}): "
                f"{les.root_cause} -> Guidance: {les.working_alternative}"
            )
    return None

def load_learned_guardrails_context(repo_path: Path, max_chars: int = 4000) -> str:
    """Builds a concise prompt block of promoted AVOID_LIST rules & recent FAILURE_LEDGER lessons."""
    ai_dir = repo_path / ".ai-factory"
    sections: list[str] = []

    avoid_file = ai_dir / "AVOID_LIST.md"
    if avoid_file.exists():
        avoid_text = avoid_file.read_text(encoding="utf-8", errors="ignore").strip()
        if len(avoid_text.splitlines()) > 3:
            sections.append(f"### AVOID_LIST.md (STRICT DENYLIST — NEVER REPEAT)\n{avoid_text[:2000]}")

    store = load_learning_memory(repo_path)
    if store.lessons:
        recent = sorted(store.lessons, key=lambda x: (x.promoted, x.frequency), reverse=True)[:10]
        lines = ["### LEARNED PAST LESSONS (FROM FAILURE_LEDGER)"]
        for les in recent:
            lines.append(
                f"- [{les.category} | {les.frequency}x] Avoid `{les.bad_pattern}` "
                f"(Cause: {les.root_cause}) -> Instead: {les.working_alternative}"
            )
        sections.append("\n".join(lines))

    combined = "\n\n".join(sections).strip()
    return combined[:max_chars] if combined else "No past failure lessons recorded yet."
