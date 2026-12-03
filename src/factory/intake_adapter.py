import csv
import io
import re
import zipfile
from pathlib import Path
from pydantic import Field
from .config import Settings, ProjectConfig
from .jira_client import JiraCloudClient, JiraStoryBundle

SUPPORTED_FALLBACK_EXTS = {".okf", ".txt", ".md", ".feature", ".csv"}

class RequirementBundle(JiraStoryBundle):
    source_type: str = Field(default="JIRA", description="JIRA, OKF, FILE_SPEC, or FILE_TC_LIST")
    source_path: str = ""
    has_explicit_test_cases: bool = False
    okf_concepts: list[str] = Field(default_factory=list)

def _slugify_id(name: str, prefix: str = "LOCAL") -> str:
    clean = re.sub(r"[^A-Za-z0-9]+", "_", Path(name).stem).strip("_").upper()
    return f"{prefix}-{clean[:24] or 'SPEC'}"

def _detect_explicit_test_cases(text: str) -> bool:
    signals = [
        r"\bTC[-_]?\d+\b",
        r"\bTest\s*Case\s*\d*\s*:",
        r"^\s*Scenario(?:\s+Outline)?:",
        r"\bExpected\s+Result\s*:",
        r"^\s*(?:Given|When|Then)\s+",
    ]
    hits = sum(1 for pat in signals if re.search(pat, text, flags=re.IGNORECASE | re.MULTILINE))
    return hits >= 2

def _parse_yaml_frontmatter(md_text: str) -> tuple[dict[str, str], str]:
    meta: dict[str, str] = {}
    if not md_text.lstrip().startswith("---"):
        return meta, md_text
    parts = re.split(r"^---\s*$", md_text.lstrip(), maxsplit=2, flags=re.MULTILINE)
    if len(parts) < 3:
        return meta, md_text
    raw_yaml, body = parts[1], parts[2].strip()
    for line in raw_yaml.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip().lower()] = v.strip().strip('"').strip("'")
    return meta, body

def _load_okf_bundle(okf_path: Path, topic_filter: str | None = None, run_id_override: str | None = None) -> RequirementBundle:
    docs: list[tuple[str, dict[str, str], str]] = []

    if okf_path.is_dir():
        md_files = sorted(okf_path.rglob("*.md"))
        for mf in md_files:
            rel = str(mf.relative_to(okf_path)).replace("\\", "/")
            meta, body = _parse_yaml_frontmatter(mf.read_text(encoding="utf-8", errors="ignore"))
            docs.append((rel, meta, body))
    elif zipfile.is_zipfile(okf_path):
        with zipfile.ZipFile(okf_path, "r") as zf:
            for name in sorted(zf.namelist()):
                if name.lower().endswith(".md") and not name.startswith("__MACOSX"):
                    raw = zf.read(name).decode("utf-8", errors="ignore")
                    meta, body = _parse_yaml_frontmatter(raw)
                    docs.append((name, meta, body))
    else:
        raw = okf_path.read_text(encoding="utf-8", errors="ignore")
        meta, body = _parse_yaml_frontmatter(raw)
        docs.append((okf_path.name, meta, body))

    docs.sort(key=lambda item: (0 if item[0].lower().endswith("index.md") else 1, item[0]))

    selected_sections: list[str] = []
    concepts: list[str] = []
    bundle_title = okf_path.stem

    for rel_name, meta, body in docs:
        doc_title = meta.get("title") or Path(rel_name).stem
        if rel_name.lower().endswith("index.md") and meta.get("title"):
            bundle_title = meta["title"]
        concepts.append(f"{doc_title} ({rel_name})")

        if topic_filter and not rel_name.lower().endswith("index.md"):
            haystack = f"{rel_name} {doc_title} {meta.get('tags', '')} {body}".lower()
            if topic_filter.lower() not in haystack:
                continue

        header_meta = ", ".join(f"{k}={v}" for k, v in meta.items() if k in {"type", "tags", "description"})
        selected_sections.append(
            f"### OKF DOCUMENT: `{rel_name}` — {doc_title}"
            + (f" [{header_meta}]" if header_meta else "")
            + f"\n{body[:6000]}"
        )

    combined_desc = "\n\n".join(selected_sections) or "No matching OKF documents found for topic filter."
    has_tcs = _detect_explicit_test_cases(combined_desc)
    run_id = run_id_override or _slugify_id(okf_path.name, prefix="OKF")

    return RequirementBundle(
        jira_id=run_id,
        issue_type="OKF_Spec",
        summary=f"OKF Specification: {bundle_title}" + (f" (Topic: {topic_filter})" if topic_filter else ""),
        status="Ready",
        reporter="Local-OKF",
        description=combined_desc[:24000],
        comments=[],
        labels=["okf-input"],
        source_type="OKF",
        source_path=str(okf_path),
        has_explicit_test_cases=has_tcs,
        okf_concepts=concepts
    )

def _load_text_or_tc_file(file_path: Path, run_id_override: str | None = None) -> RequirementBundle:
    raw = file_path.read_text(encoding="utf-8", errors="ignore").strip()
    suffix = file_path.suffix.lower()

    if suffix == ".csv":
        reader = csv.reader(io.StringIO(raw))
        rows = list(reader)
        formatted_rows = []
        headers = rows[0] if rows else []
        for idx, row in enumerate(rows[1:], start=1):
            pairs = [f"{headers[i] if i < len(headers) else f'Col{i}'}: {val}" for i, val in enumerate(row) if val.strip()]
            if pairs:
                formatted_rows.append(f"TC-{idx}: " + " | ".join(pairs))
        body_text = "\n".join(formatted_rows) if formatted_rows else raw
        has_tcs = True
    else:
        meta, body_text = _parse_yaml_frontmatter(raw)
        has_tcs = (suffix == ".feature") or _detect_explicit_test_cases(body_text)

    first_line = next((l.strip("# ").strip() for l in body_text.splitlines() if l.strip()), file_path.stem)
    run_id = run_id_override or _slugify_id(file_path.name, prefix="LOCAL")
    src_type = "FILE_TC_LIST" if has_tcs else "FILE_SPEC"

    return RequirementBundle(
        jira_id=run_id,
        issue_type="TestCases" if has_tcs else "Spec",
        summary=first_line[:120],
        status="Ready",
        reporter="Local-File",
        description=body_text[:24000],
        comments=[],
        labels=[src_type.lower()],
        source_type=src_type,
        source_path=str(file_path),
        has_explicit_test_cases=has_tcs,
        okf_concepts=[]
    )

def _discover_inbox_candidate(repo_path: Path, proj_cfg: ProjectConfig, input_path: str | None = None) -> Path:
    if input_path:
        p = Path(input_path)
        if not p.is_absolute() and not p.exists():
            alt = repo_path / input_path
            if alt.exists():
                p = alt
        if not p.exists():
            raise FileNotFoundError(f"Specified --input path not found: {input_path}")
        return p

    inbox_dir = Path(proj_cfg.input_dir)
    if not inbox_dir.is_absolute():
        inbox_dir = repo_path / proj_cfg.input_dir
    inbox_dir.mkdir(parents=True, exist_ok=True)

    candidates = [
        p for p in sorted(inbox_dir.iterdir())
        if (p.is_file() and p.suffix.lower() in SUPPORTED_FALLBACK_EXTS)
        or (p.is_dir() and (p.suffix.lower() == ".okf" or (p / "index.md").exists()))
    ]
    if not candidates:
        raise FileNotFoundError(
            f"No Jira ID provided and no input files (.okf, .txt, .md, .feature, .csv) found in fallback folder: {inbox_dir}"
        )
    if len(candidates) > 1:
        names = ", ".join(p.name for p in candidates)
        raise ValueError(
            f"Multiple files found in fallback folder {inbox_dir} ({names}). Pass --input <filename> to select one."
        )
    return candidates[0]

def resolve_requirement_input(
    settings: Settings,
    proj_cfg: ProjectConfig,
    jira_id: str | None = None,
    mock_jira: str | None = None,
    input_path: str | None = None,
    topic_filter: str | None = None,
    run_id_override: str | None = None
) -> RequirementBundle:
    if input_path:
        target = _discover_inbox_candidate(proj_cfg.repo_path, proj_cfg, input_path=input_path)
        eff_id = run_id_override or jira_id
        if target.suffix.lower() == ".okf" or target.is_dir():
            return _load_okf_bundle(target, topic_filter=topic_filter, run_id_override=eff_id)
        return _load_text_or_tc_file(target, run_id_override=eff_id)

    if jira_id and not jira_id.upper().startswith(("LOCAL-", "OKF-", "FILE-")):
        jira_client = JiraCloudClient(settings)
        mock_p = Path(mock_jira) if mock_jira else None
        if (mock_p and mock_p.exists()) or (settings.jira_base_url and settings.jira_api_key):
            try:
                jb = jira_client.fetch_story(jira_id, mock_file=mock_p)
                return RequirementBundle(
                    **jb.model_dump(),
                    source_type="JIRA",
                    source_path=f"{settings.jira_base_url}/browse/{jira_id}" if settings.jira_base_url else str(mock_p or jira_id),
                    has_explicit_test_cases=_detect_explicit_test_cases(jb.description)
                )
            except Exception:
                pass

    target = _discover_inbox_candidate(proj_cfg.repo_path, proj_cfg, input_path=None)
    eff_id = run_id_override or jira_id
    if target.suffix.lower() == ".okf" or target.is_dir():
        return _load_okf_bundle(target, topic_filter=topic_filter, run_id_override=eff_id)
    return _load_text_or_tc_file(target, run_id_override=eff_id)
