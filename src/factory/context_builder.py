import json
import re
from pathlib import Path
from pydantic import BaseModel, Field
from .config import ProjectConfig

class ProjectProfile(BaseModel):
    project_name: str
    archetype: str = "BDD_GHERKIN"
    discovered_flavours: list[str] = Field(default_factory=list)
    flavour_to_features: dict[str, list[str]] = Field(default_factory=dict)
    feature_roots: list[str] = Field(default_factory=list)
    step_def_roots: list[str] = Field(default_factory=list)

class StackEvidence(BaseModel):
    classification: str  # NEW_PROJECT or EXISTING_PROJECT
    test_layers: str     # API, UI, or MIXED (API + UI)
    discovered_flavours: list[str] = Field(default_factory=list)
    languages: list[str]
    frameworks: list[str]
    canonical_features: list[str]
    excluded_draft_files: list[str]
    property_files: list[str]
    api_components: list[str]
    ui_components: list[str]

BASE_IGNORE_DIRS = {
    ".git", "node_modules", ".venv", "venv", "__pycache__", "dist",
    "build", ".ai-factory", "target", ".idea", ".vscode", "allure-results", "allure-report", "test-code"
}

SECRET_PATTERNS = re.compile(r"(password|secret|token|apikey|api_key|credential)", re.IGNORECASE)

FLAVOUR_SIGNALS: dict[str, list[str]] = {
    "SMPP": ["smpp", "bind_transceiver", "submit_sm", "deliver_sm", "tlv", "udh", "pdu"],
    "WEB": ["selenium", "webdriver", "playwright", "xpath", "findelement", "pageobject", "browser", "click("],
    "GRAPHQL": ["graphql", "mutation ", "query "],
    "KAFKA_EVENT": ["kafka", "consumerrecord", "producerecord", "topic"],
    "GRPC": ["grpc", "protobuf", "managedchannel"],
    "API": ["restassured", "given()", "http", "endpoint", "payload", "webhook", "statuscode", "jsonpath", "oauth"],
}

def _mask_secrets(text: str) -> str:
    out = []
    for line in text.splitlines():
        if ("=" in line or ":" in line) and SECRET_PATTERNS.search(line.split("=")[0].split(":")[0]):
            key = re.split(r"[=:]", line, maxsplit=1)[0]
            out.append(f"{key}=***REDACTED***")
        else:
            out.append(line)
    return "\n".join(out)

def _detect_file_flavour_and_layer(rel_path: str, content: str, configured_map: dict[str, list[str]]) -> tuple[str, str]:
    for flv, paths in configured_map.items():
        if rel_path in paths or any(rel_path.endswith(p) for p in paths):
            layer = "UI" if "WEB" in flv.upper() or "UI" in flv.upper() else "API"
            return flv, layer

    low_path = rel_path.lower()
    stem_low = Path(rel_path).stem.lower()
    low_content = content.lower()
    combined = f"{low_path}\n{low_content}"

    if "smpp" in stem_low and "smsc" in stem_low:
        return "SMPP_SMSC", "API"
    if "smpp" in stem_low:
        return "SMPP", "API"
    if "api" in stem_low:
        return "API", "API"
    if "_ui" in low_path or "web" in stem_low or any(s in combined for s in FLAVOUR_SIGNALS["WEB"]):
        if not any(s in low_path for s in ("smpp", "api", "oath", "oauth")):
            return "WEB", "UI"

    if sum(1 for s in FLAVOUR_SIGNALS["SMPP"] if s in combined) >= 2:
        return "SMPP", "API"

    for flv in ("GRAPHQL", "KAFKA_EVENT", "GRPC"):
        if sum(1 for s in FLAVOUR_SIGNALS[flv] if s in combined) >= 2:
            return flv, "API"

    return "API", "API"

def chunk_scan_repository(proj_cfg: ProjectConfig) -> tuple[StackEvidence, dict[str, dict]]:
    repo_path = proj_cfg.repo_path
    exclude_tokens = [x.lower() for x in proj_cfg.exclude_paths]
    canonical_tokens = [c.lower() for c in proj_cfg.canonical_paths]

    languages, frameworks = set(), set()
    flavours = set(proj_cfg.flavour_map.keys())
    flavour_to_features: dict[str, list[str]] = {
        k: list(v) for k, v in proj_cfg.flavour_map.items()
    }
    feature_dirs, step_dirs = set(), set()
    canonical_features, excluded_drafts = [], []
    property_files, api_components, ui_components = [], [], []
    content_index: dict[str, dict] = {}

    for path in repo_path.rglob("*"):
        if any(part in BASE_IGNORE_DIRS for part in path.parts) or not path.is_file():
            continue
        rel = str(path.relative_to(repo_path)).replace("\\", "/")
        rel_low = rel.lower()

        if any(ex in rel_low for ex in exclude_tokens):
            if path.suffix.lower() == ".feature":
                excluded_drafts.append(rel)
            continue

        try:
            if path.stat().st_size > 2_000_000:
                continue
        except OSError:
            continue

        suffix = path.suffix.lower()
        raw = path.read_text(encoding="utf-8", errors="ignore")
        masked = _mask_secrets(raw[:6500])
        flavour, layer = _detect_file_flavour_and_layer(rel, raw, proj_cfg.flavour_map)
        is_canonical = any(can in rel_low for can in canonical_tokens) if canonical_tokens else True

        if path.name.lower() in {"pom.xml", "build.gradle", "pyproject.toml", "package.json"}:
            low = raw.lower()
            if "cucumber" in low: frameworks.add("Cucumber-BDD")
            if "rest-assured" in low: frameworks.add("RestAssured-API")
            if "selenium" in low: frameworks.add("Selenium-UI")
            if "playwright" in low: frameworks.add("Playwright")
            if "pytest" in low: frameworks.add("Pytest")

        if suffix == ".java":
            languages.add("Java")
            if any(a in raw for a in ("@Given(", "@When(", "@Then(", "@And(")):
                step_dirs.add(str(Path(rel).parent).replace("\\", "/"))
        elif suffix == ".py":
            languages.add("Python")

        if suffix == ".feature":
            languages.add("Gherkin-BDD")
            canonical_features.append(rel)
            flavours.add(flavour)
            if rel not in flavour_to_features.setdefault(flavour, []):
                flavour_to_features[flavour].append(rel)
            feature_dirs.add(str(Path(rel).parent).replace("\\", "/"))
            content_index[rel] = {
                "layer": layer,
                "flavour": flavour,
                "canonical": is_canonical,
                "type": "FEATURE",
                "content": masked
            }
        elif suffix in {".properties", ".yaml", ".yml", ".conf"}:
            property_files.append(rel)
            content_index[rel] = {
                "layer": "CONFIG",
                "flavour": "CONFIG",
                "canonical": is_canonical,
                "type": "CONFIG",
                "content": masked
            }
        elif suffix in {".java", ".py", ".json", ".xml"}:
            if layer == "UI":
                ui_components.append(rel)
            else:
                api_components.append(rel)
            content_index[rel] = {
                "layer": layer,
                "flavour": flavour,
                "canonical": is_canonical,
                "type": "CODE_OR_PAYLOAD",
                "content": masked
            }

    default_feat_roots = sorted(feature_dirs) or [c for c in proj_cfg.canonical_paths if "resources" in c or "feature" in c] or ["src/test/resources/com/syniverse/features"]
    default_step_roots = sorted(step_dirs) or [c for c in proj_cfg.canonical_paths if "steps" in c or "java" in c] or ["src/test/java/steps"]

    profile = ProjectProfile(
        project_name=repo_path.name,
        archetype="BDD_GHERKIN" if canonical_features else "CODE_TEST",
        discovered_flavours=sorted(flavours) or ["API"],
        flavour_to_features={k: sorted(set(v)) for k, v in sorted(flavour_to_features.items())},
        feature_roots=default_feat_roots,
        step_def_roots=default_step_roots
    )
    ai_dir = repo_path / ".ai-factory"
    ai_dir.mkdir(parents=True, exist_ok=True)
    (ai_dir / "PROJECT_PROFILE.json").write_text(profile.model_dump_json(indent=2), encoding="utf-8")

    classification = "EXISTING_PROJECT" if (canonical_features or api_components or ui_components) else "NEW_PROJECT"
    test_layers = "MIXED (API + UI)" if (api_components and ui_components) else ("UI" if ui_components else "API")

    return StackEvidence(
        classification=classification,
        test_layers=test_layers,
        discovered_flavours=profile.discovered_flavours,
        languages=sorted(languages),
        frameworks=sorted(frameworks),
        canonical_features=sorted(canonical_features),
        excluded_draft_files=sorted(excluded_drafts),
        property_files=sorted(property_files),
        api_components=sorted(api_components),
        ui_components=sorted(ui_components),
    ), content_index

def load_project_profile(repo_path: Path) -> ProjectProfile:
    pf = repo_path / ".ai-factory" / "PROJECT_PROFILE.json"
    if pf.exists():
        return ProjectProfile(**json.loads(pf.read_text(encoding="utf-8")))
    return ProjectProfile(
        project_name=repo_path.name,
        discovered_flavours=["API", "SMPP", "SMPP_SMSC", "WEB"],
        feature_roots=["src/test/resources/com/syniverse/features"],
        step_def_roots=["src/test/java/steps"]
    )

def retrieve_layer_scoped_context(
    repo_path: Path,
    query_text: str,
    required_layer: str = "API",
    preferred_flavour: str | None = None,
    max_files: int = 12
) -> str:
    index_file = repo_path / ".ai-factory" / "REPO_KNOWLEDGE_INDEX.json"
    if not index_file.exists():
        return "No indexed files found."
    content_index: dict[str, dict] = json.loads(index_file.read_text(encoding="utf-8"))

    tokens = {t.lower() for t in re.findall(r"[A-Za-z0-9_]{3,}", query_text.lower())}
    scored = []

    for rel_path, meta in content_index.items():
        file_layer = meta.get("layer", "API")
        file_flavour = meta.get("flavour", "API")
        if required_layer in {"API", "UI"} and file_layer not in {required_layer, "CONFIG"}:
            continue

        score = 0
        if meta.get("canonical"):
            score += 25
        if preferred_flavour and file_flavour == preferred_flavour:
            score += 20
        if meta.get("type") == "FEATURE":
            score += 10
        elif meta.get("type") == "CONFIG":
            score += 6

        haystack = (rel_path + "\n" + meta.get("content", "")).lower()
        for tok in tokens:
            if tok in rel_path.lower():
                score += 8
            if tok in haystack:
                score += 2

        if score > 0:
            scored.append((score, rel_path, meta))

    scored.sort(key=lambda x: x[0], reverse=True)
    blocks = []
    for score, rel_path, meta in scored[:max_files]:
        blocks.append(
            f"--- FILE: `{rel_path}` [LAYER: {meta['layer']} | FLAVOUR: {meta.get('flavour', 'API')} | CANONICAL: {meta['canonical']} | SCORE: {score}] ---\n"
            f"```\n{meta['content'][:3500]}\n```"
        )
    return "\n\n".join(blocks) or "No matching canonical files found for this layer."
