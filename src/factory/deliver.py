import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote
import httpx
from pydantic import BaseModel
from .config import Settings, ProjectConfig
from .design_and_critic import TestDesignPlan
from .gate_analyst import GateDecision
from .git_manager import commit_and_push_story
from .jira_client import JiraCloudClient, JiraStoryBundle
from .qa_reporter import generate_qa_reports
from .verifier import VerificationResult

class DeliveryResult(BaseModel):
    jira_id: str
    outcome: str  # MR_READY, APP_DEFECT, ENV_BLOCKED, ESCALATED
    commit_sha: str | None = None
    branch_pushed: bool = False
    mr_url: str | None = None
    jira_comment_posted: bool = False
    mr_draft_path: str
    test_report_path: str
    test_cases_path: str

def _determine_outcome_and_label(
    ver_res: VerificationResult | None,
    triage_status: str | None
) -> tuple[str, str]:
    if ver_res and ver_res.overall_passed:
        return "MR_READY", "ai-factory-mr-ready"
    if triage_status == "APP_DEFECT_REPORTED":
        return "APP_DEFECT", "ai-factory-defect"
    if triage_status == "ENV_FLAKY_RETRY":
        return "ENV_BLOCKED", "ai-factory-env-blocked"
    return "ESCALATED", "ai-factory-escalated"

def _create_gitlab_draft_mr(
    settings: Settings,
    source_branch: str,
    target_branch: str,
    title: str,
    description: str
) -> str | None:
    if not (settings.gitlab_api_url and settings.gitlab_token and settings.gitlab_project_id):
        return None

    proj_encoded = quote(settings.gitlab_project_id, safe="")
    headers = {"PRIVATE-TOKEN": settings.gitlab_token, "Content-Type": "application/json"}
    base_api = f"{settings.gitlab_api_url}/api/v4/projects/{proj_encoded}/merge_requests"

    with httpx.Client(headers=headers, timeout=30.0) as client:
        existing = client.get(base_api, params={"state": "opened", "source_branch": source_branch})
        if existing.status_code == 200:
            items = existing.json()
            if items:
                return items[0].get("web_url")

        payload = {
            "source_branch": source_branch,
            "target_branch": target_branch,
            "title": title if title.startswith("Draft:") else f"Draft: {title}",
            "description": description,
            "remove_source_branch": False
        }
        created = client.post(base_api, json=payload)
        if created.status_code in {200, 201}:
            return created.json().get("web_url")
    return None

def execute_delivery_stage(
    settings: Settings,
    proj_cfg: ProjectConfig,
    jira_client: JiraCloudClient,
    story: JiraStoryBundle,
    active_branch: str,
    run_dir: Path,
    decision: GateDecision | None,
    plan: TestDesignPlan | None,
    ver_res: VerificationResult | None,
    triage_status: str | None = None,
    push: bool = False,
    post_jira: bool = False
) -> DeliveryResult:
    repo_path = proj_cfg.repo_path
    outcome, outcome_label = _determine_outcome_and_label(ver_res, triage_status)

    triage_data = None
    triage_file = run_dir / "triage_and_heal.json"
    if triage_file.exists():
        triage_data = json.loads(triage_file.read_text(encoding="utf-8"))

    test_report_file, test_cases_file = generate_qa_reports(
        run_dir, story, active_branch, decision, plan, ver_res, triage_data=triage_data
    )

    ver_summary = "Not executed"
    if ver_res:
        ver_summary = (
            f"overall_passed={ver_res.overall_passed} | "
            f"consecutive_passes={ver_res.consecutive_passes}/{len(ver_res.runs)} | "
            f"flaky={ver_res.is_flaky} | "
            f"security_leaks={len(ver_res.security_findings)}"
        )
        if ver_res.runs and not ver_res.overall_passed:
            ver_summary += f" | last_error={ver_res.runs[-1].failure_type}: {ver_res.runs[-1].error_summary}"

    touched_files: list[str] = []
    if plan:
        for sc in plan.scenarios:
            touched_files.append(sc.target_feature_file)
            if any("NEW" in st.status.upper() for st in sc.steps):
                touched_files.append(sc.target_step_def_file)

    run_rel = str(run_dir.relative_to(repo_path)).replace("\\", "/")
    artifacts_to_commit = touched_files + [
        f"{run_rel}/TRACKING.MD",
        f"{run_rel}/TODO.MD",
        f"{run_rel}/WORKING.MD",
        f"{run_rel}/DESIGN_PLAN.md",
        f"{run_rel}/TEST_REPORT.md",
        f"{run_rel}/TEST_CASES.md",
        f"{run_rel}/verification_result.json",
    ]
    if (run_dir / "TRIAGE_REPORT.md").exists():
        artifacts_to_commit.append(f"{run_rel}/TRIAGE_REPORT.md")

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    mr_title = f"Draft: [{story.jira_id}] {story.summary}"
    mr_body = "\n".join([
        f"## AI Test Factory Delivery — `{story.jira_id}`",
        f"- **Outcome:** `{outcome}`",
        f"- **Branch:** `{active_branch}` → `{proj_cfg.default_branch}`",
        f"- **Verification:** {ver_summary}",
        f"- **QA Report:** `{run_rel}/TEST_REPORT.md`",
        f"- **Generated:** `{now}`",
        "",
        "### Touched Test Files",
        "\n".join(f"- `{f}`" for f in sorted(set(touched_files))) or "- None",
        "",
        "### Human Review Gate",
        "- Draft MR only; a human reviewer must verify assertions and merge.",
    ])
    mr_draft_file = run_dir / "MR_DRAFT.md"
    mr_draft_file.write_text(f"# {mr_title}\n\n{mr_body}\n", encoding="utf-8")
    artifacts_to_commit.append(f"{run_rel}/MR_DRAFT.md")

    commit_sha: str | None = None
    pushed = False
    mr_url: str | None = None

    if outcome == "MR_READY":
        commit_sha, pushed = commit_and_push_story(
            repo_path,
            story.jira_id,
            active_branch,
            artifacts_to_commit,
            remote=proj_cfg.git_remote,
            push=push
        )
        if pushed:
            mr_url = _create_gitlab_draft_mr(
                settings,
                active_branch,
                proj_cfg.default_branch,
                mr_title,
                mr_body
            )

    jira_comment = (
        f"AI Test Factory Update for {story.jira_id} ({outcome}):\n"
        f"- Branch: {active_branch}\n"
        f"- Verification: {ver_summary}\n"
        f"- QA Report: TEST_REPORT.md & TEST_CASES.md generated\n"
        + (f"- Draft MR: {mr_url}\n" if mr_url else "- Draft MR: Ready locally (MR_DRAFT.md generated)\n")
    )
    jira_posted = jira_client.post_delivery_comment(
        story.jira_id,
        jira_comment,
        outcome_label=outcome_label,
        existing_labels=story.labels,
        dry_run=not post_jira
    )

    result = DeliveryResult(
        jira_id=story.jira_id,
        outcome=outcome,
        commit_sha=commit_sha,
        branch_pushed=pushed,
        mr_url=mr_url,
        jira_comment_posted=jira_posted,
        mr_draft_path=str(mr_draft_file),
        test_report_path=str(test_report_file),
        test_cases_path=str(test_cases_file)
    )
    (run_dir / "delivery_result.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return result
