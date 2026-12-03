import re
from pathlib import Path
from pydantic import BaseModel, Field
from .config import ProjectConfig

class StepImplementation(BaseModel):
    annotation_type: str  # Given, When, Then, And
    pattern: str
    file_path: str
    method_name: str
    line_number: int
    body_preview: str

class FeatureScenarioTemplate(BaseModel):
    feature_file: str
    feature_title: str
    scenario_title: str
    tags: list[str] = Field(default_factory=list)
    steps: list[str] = Field(default_factory=list)

class StepDictionary(BaseModel):
    unique_feature_steps: dict[str, list[str]]  # Bound normalized step -> [Original step examples]
    unbound_feature_steps: list[str] = Field(default_factory=list)
    step_implementations: list[StepImplementation]
    scenario_templates: list[FeatureScenarioTemplate]

STEP_PREFIX_RE = re.compile(r"^\s*(Given|When|Then|And|But|\*)\s+(.+)$", re.IGNORECASE)
JAVA_STEP_ANNOT_RE = re.compile(
    r"@(?:io\.cucumber\.java\.(?:[a-z]+\.)?)?(Given|When|Then|And|But)\s*\(\s*\"([^\"]+)\"\s*\)\s*"
    r"(?:(?:public|protected|private)\s+)?(?:[A-Za-z0-9_<>\[\]]+\s+)+([A-Za-z0-9_]+)\s*\([^)]*\)\s*(?:throws\s+[^{]+)?\{",
    re.MULTILINE
)

def normalize_step(step_line: str) -> str:
    """Replaces quoted strings and numbers with placeholders so identical steps group together."""
    m = STEP_PREFIX_RE.match(step_line.strip())
    core = m.group(2).strip() if m else step_line.strip()
    core = re.sub(r'"[^"]*"', '"{string}"', core)
    core = re.sub(r"'[^']*'", "'{string}'", core)
    core = re.sub(r"<[^>]+>", "<param>", core)
    core = re.sub(r"\b\d+\b", "{int}", core)
    return core

def _normalize_annotation_pattern(pattern: str) -> str:
    core = pattern.strip().lstrip("^").rstrip("$")
    core = re.sub(r"\{string\}", '"{string}"', core)
    core = re.sub(r'""\{string\}""', '"{string}"', core)
    core = re.sub(r"\(\?:[^\)]+\)|\([^\)]+\)", '"{string}"', core)
    core = re.sub(r"\{int\}|\{long\}|\\d\+", "{int}", core)
    return core

def build_or_update_step_dictionary(proj_cfg: ProjectConfig) -> StepDictionary:
    repo_path = proj_cfg.repo_path
    exclude_low = [x.lower() for x in proj_cfg.exclude_paths]

    raw_feature_steps: dict[str, list[str]] = {}
    implementations: list[StepImplementation] = []
    scenarios: list[FeatureScenarioTemplate] = []

    for path in repo_path.rglob("*"):
        if not path.is_file():
            continue
        rel = str(path.relative_to(repo_path)).replace("\\", "/")
        rel_low = rel.lower()
        if any(ex in rel_low for ex in exclude_low) or ".git/" in rel_low or "target/" in rel_low or ".ai-factory/" in rel_low:
            continue

        suffix = path.suffix.lower()

        if suffix == ".feature":
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
            feat_title = path.stem
            curr_scen_title = None
            curr_tags: list[str] = []
            curr_steps: list[str] = []
            pending_tags: list[str] = []

            for line in lines:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                if s.startswith("@"):
                    pending_tags.extend(s.split())
                elif s.lower().startswith("feature:"):
                    feat_title = s.split(":", 1)[1].strip()
                    pending_tags = []
                elif s.lower().startswith(("scenario:", "scenario outline:")):
                    if curr_scen_title and curr_steps:
                        scenarios.append(FeatureScenarioTemplate(
                            feature_file=rel,
                            feature_title=feat_title,
                            scenario_title=curr_scen_title,
                            tags=curr_tags,
                            steps=curr_steps
                        ))
                    curr_scen_title = s.split(":", 1)[1].strip()
                    curr_tags = pending_tags[:]
                    pending_tags = []
                    curr_steps = []
                else:
                    m = STEP_PREFIX_RE.match(s)
                    if m:
                        curr_steps.append(s)
                        norm = normalize_step(s)
                        if norm not in raw_feature_steps:
                            raw_feature_steps[norm] = []
                        if s not in raw_feature_steps[norm] and len(raw_feature_steps[norm]) < 3:
                            raw_feature_steps[norm].append(s)

            if curr_scen_title and curr_steps:
                scenarios.append(FeatureScenarioTemplate(
                    feature_file=rel,
                    feature_title=feat_title,
                    scenario_title=curr_scen_title,
                    tags=curr_tags,
                    steps=curr_steps
                ))

        elif suffix == ".java":
            raw = path.read_text(encoding="utf-8", errors="ignore")
            for match in JAVA_STEP_ANNOT_RE.finditer(raw):
                annot_type = match.group(1)
                pattern = match.group(2)
                method_name = match.group(3) or "stepMethod"
                line_no = raw[:match.start()].count("\n") + 1
                snippet = raw[match.start():match.start() + 450].splitlines()
                preview = "\n".join(snippet[:10])
                implementations.append(StepImplementation(
                    annotation_type=annot_type,
                    pattern=pattern,
                    file_path=rel,
                    method_name=method_name,
                    line_number=line_no,
                    body_preview=preview
                ))

    # Filter out unbound Gherkin steps so Stage 4 never treats unimplemented steps as REUSE_EXISTING
    bound_norms = {_normalize_annotation_pattern(imp.pattern).lower() for imp in implementations}
    bound_steps: dict[str, list[str]] = {}
    unbound_steps: list[str] = []

    for norm_step, examples in sorted(raw_feature_steps.items()):
        if not implementations or norm_step.lower() in bound_norms or any(
            norm_step.lower().replace('"', "") == b.replace('"', "") for b in bound_norms
        ):
            bound_steps[norm_step] = examples
        else:
            unbound_steps.append(norm_step)

    dictionary = StepDictionary(
        unique_feature_steps=bound_steps,
        unbound_feature_steps=unbound_steps,
        step_implementations=implementations,
        scenario_templates=scenarios
    )

    ai_dir = repo_path / ".ai-factory"
    ai_dir.mkdir(parents=True, exist_ok=True)
    (ai_dir / "STEP_DICTIONARY.json").write_text(dictionary.model_dump_json(indent=2), encoding="utf-8")

    md_lines = [
        f"# STEP_DICTIONARY.md — Extracted Gherkin Steps & Code Bindings (`{repo_path.name}`)",
        f"- **Total Bound Unique Gherkin Steps (Safe to REUSE):** `{len(dictionary.unique_feature_steps)}`",
        f"- **Total Unbound Gherkin Steps (Require NEW Java Method):** `{len(dictionary.unbound_feature_steps)}`",
        f"- **Total Step-Definition Methods Bound:** `{len(dictionary.step_implementations)}`",
        f"- **Total Existing Scenario Templates:** `{len(dictionary.scenario_templates)}`",
        "",
        "## 1. Unique Bound Gherkin Steps (Safe for REUSE_EXISTING)",
    ]
    for norm_step, examples in dictionary.unique_feature_steps.items():
        ex_str = f" *(e.g. `{examples[0]}`)*" if examples else ""
        md_lines.append(f"- `{norm_step}`{ex_str}")

    md_lines.extend([
        "",
        "## 2. Step Definition -> Code Implementation Bindings (`@Given/@When/@Then`)",
        "| Step Annotation & Regex/Expression | Source File & Line | Method Name |",
        "|---|---|---|",
    ])
    for imp in dictionary.step_implementations:
        md_lines.append(f"| `@{imp.annotation_type}(\"{imp.pattern}\")` | `{imp.file_path}:{imp.line_number}` | `{imp.method_name}()` |")

    md_lines.extend([
        "",
        "## 3. Existing Mature Scenario Blueprints",
    ])
    for sc in dictionary.scenario_templates:
        tag_str = " ".join(sc.tags)
        md_lines.append(f"### [{sc.feature_file}] Scenario: {sc.scenario_title} {tag_str}")
        for st in sc.steps:
            md_lines.append(f"  - `{st}`")
        md_lines.append("")

    (ai_dir / "STEP_DICTIONARY.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return dictionary
