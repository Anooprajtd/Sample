import json
from pathlib import Path
from typing import Any, TypedDict
from rich.console import Console
from .config import Settings, ProjectConfig, load_project_config
from .context_builder import chunk_scan_repository, retrieve_layer_scoped_context
from .deliver import execute_delivery_stage
from .design_and_critic import run_test_design_and_critic, TestDesignPlan
from .gate_analyst import detect_story_layer, evaluate_story_readiness, GateDecision
from .git_manager import ensure_repo_and_detect_branch, GitSyncStatus
from .intake_adapter import resolve_requirement_input, RequirementBundle
from .jira_client import JiraCloudClient
from .openhands_builder import execute_code_build
from .repo_analyzer import ensure_or_update_project_knowledge, append_verified_story_to_knowledge_base
from .state_markdown import (
    RunState,
    ensure_global_guardrail_files,
    get_run_dir,
    load_state,
    extract_human_clarifications_from_working_md,
    save_state_and_render_markdowns,
)
from .step_dictionary import build_or_update_step_dictionary
from .triage_and_heal import run_triage_and_heal
from .ui_explorer import explore_ui_with_aria_tree, UIDiscoveryTrace
from .verifier import VerificationResult, run_verification_stage

try:
    from langgraph.graph import StateGraph, END
    from langgraph.checkpoint.memory import MemorySaver
    HAS_NATIVE_LANGGRAPH = True
except ImportError:
    HAS_NATIVE_LANGGRAPH = False
    END = "__END__"

console = Console()

class CliArgs(dict):
    """Msgpack-serializable dict wrapper supporting attribute access for LangGraph MemorySaver."""
    def __getattr__(self, name: str) -> Any:
        return self.get(name)

class FactoryGraphState(TypedDict, total=False):
    args: dict[str, Any]
    settings: Settings
    proj_cfg: ProjectConfig
    story: RequirementBundle
    git_status: GitSyncStatus
    run_dir: Path
    human_clarifications: str
    detected_layer: str
    relevant_snippets: str
    project_base_md: str
    step_dictionary_md: str
    decision: GateDecision
    ui_trace: UIDiscoveryTrace | None
    plan: TestDesignPlan | None
    ver_res: VerificationResult | None
    triage_status: str | None
    phase: str
    status: str

def _args(state: FactoryGraphState) -> CliArgs:
    raw = state["args"]
    return raw if isinstance(raw, CliArgs) else CliArgs(raw)

def _should_run_ui_explorer(state: FactoryGraphState) -> bool:
    args = _args(state)
    decision = state["decision"]
    if args.ui_explore:
        return True
    flavour_up = (decision.target_flavour or "").upper()
    is_ui_story = (
        state.get("detected_layer") == "UI"
        or decision.story_primary_layer.upper() == "UI"
        or "WEB" in flavour_up
        or "UI" in flavour_up
    )
    has_ui_url = bool(args.ui_url or state["proj_cfg"].ui_base_url)
    return is_ui_story and has_ui_url and (args.auto or args.design)

def node_intake_and_git(state: FactoryGraphState) -> dict:
    args = _args(state)
    settings = state["settings"]
    is_local = bool(args.input or not args.jira)
    proj_cfg = load_project_config(args.project, args.jira, is_local_input=is_local)

    story = resolve_requirement_input(
        settings,
        proj_cfg,
        jira_id=args.jira,
        mock_jira=args.mock_jira,
        input_path=args.input,
        topic_filter=args.topic,
        run_id_override=args.run_id
    )
    console.print(
        f"[green]✔ Stage 1 Intake ({story.source_type}):[/green] [bold]{story.jira_id}[/bold] — {story.summary}"
        + (f" ({story.source_path})" if story.source_path else "")
    )

    base_run_dir = get_run_dir(proj_cfg.repo_path, story.jira_id)
    prior_state = load_state(base_run_dir)
    last_sha = prior_state.last_indexed_commit_sha if prior_state else None

    git_status = ensure_repo_and_detect_branch(
        proj_cfg.repo_path,
        story.jira_id,
        proj_cfg.default_branch,
        proj_cfg.branch_prefix,
        last_sha,
        use_worktree=args.worktree
    )
    if git_status.worktree_path:
        proj_cfg.repo_path = git_status.worktree_path

    ensure_global_guardrail_files(proj_cfg.repo_path, settings.active_model_profile)
    run_dir = get_run_dir(proj_cfg.repo_path, story.jira_id)
    console.print(f"[green]✔ Branch Gate:[/green] [bold]{git_status.active_branch}[/bold] ({git_status.tier})")

    return {
        "proj_cfg": proj_cfg,
        "story": story,
        "git_status": git_status,
        "run_dir": run_dir,
    }

def node_repo_scan_and_kb(state: FactoryGraphState) -> dict:
    args = _args(state)
    settings = state["settings"]
    proj_cfg = state["proj_cfg"]
    git_status = state["git_status"]
    run_dir = state["run_dir"]

    step_dict = build_or_update_step_dictionary(proj_cfg)
    console.print(
        f"[green]✔ Step Dictionary Synced:[/green] [bold]{len(step_dict.unique_feature_steps)}[/bold] unique Gherkin steps | "
        f"[bold]{len(step_dict.step_implementations)}[/bold] Java bindings | "
        f"[bold]{len(step_dict.scenario_templates)}[/bold] scenario templates"
    )

    evidence, content_index = chunk_scan_repository(proj_cfg)
    console.print(
        f"[green]✔ Auto-Discovered Repo Profile:[/green] Flavours={evidence.discovered_flavours} | "
        f"Features={len(evidence.canonical_features)}"
    )
    ai_dir = proj_cfg.repo_path / ".ai-factory"
    (ai_dir / "REPO_KNOWLEDGE_INDEX.json").write_text(json.dumps(content_index, indent=2), encoding="utf-8")

    ensure_or_update_project_knowledge(
        settings,
        proj_cfg,
        evidence,
        content_index,
        git_status.head_sha,
        git_status.changed_files,
        force_rebuild=args.rebuild_kb,
        run_dir=run_dir
    )

    project_base_md = (ai_dir / "PROJECT_BASE.md").read_text(encoding="utf-8")
    step_dictionary_md = (ai_dir / "STEP_DICTIONARY.md").read_text(encoding="utf-8")
    return {
        "project_base_md": project_base_md,
        "step_dictionary_md": step_dictionary_md,
    }

def node_evidence_gate(state: FactoryGraphState) -> dict:
    args = _args(state)
    settings = state["settings"]
    proj_cfg = state["proj_cfg"]
    story = state["story"]
    run_dir = state["run_dir"]

    human_clarifications = extract_human_clarifications_from_working_md(run_dir)
    detected_layer = detect_story_layer(story, human_clarifications)
    query = f"{story.summary}\n{story.description}\n{human_clarifications}"
    relevant_snippets = retrieve_layer_scoped_context(proj_cfg.repo_path, query, required_layer=detected_layer)

    console.print(f"[yellow]⏳ Running Zero-Assumption Evidence Gate ({settings.model_analyst})...[/yellow]")
    decision = evaluate_story_readiness(
        settings,
        proj_cfg,
        story,
        state["project_base_md"],
        relevant_snippets,
        human_clarifications,
        detected_layer,
        run_dir=run_dir
    )

    if not decision.is_ready:
        console.print(f"[bold red]⚠ EVIDENCE GATE PAUSED (Confidence: {decision.confidence} — Zero-Assumption Lock):[/bold red]")
        for q in decision.clarification_questions:
            console.print(f"  [yellow]?[/yellow] {q}")
        if args.post_jira and story.source_type == "JIRA" and decision.clarification_questions:
            jira_client = JiraCloudClient(settings)
            posted = jira_client.post_clarification_comment(
                story.jira_id,
                decision.clarification_questions,
                reporter=story.reporter,
                existing_labels=story.labels,
                dry_run=False
            )
            console.print(f"[cyan]Jira clarification posted:[/cyan] {posted}")
        return {
            "human_clarifications": human_clarifications,
            "detected_layer": detected_layer,
            "relevant_snippets": relevant_snippets,
            "decision": decision,
            "phase": "EVIDENCE",
            "status": "WAITING_FOR_HUMAN",
        }

    console.print(
        f"[bold green]✔ EVIDENCE GATE PASSED (Confidence: {decision.confidence} | "
        f"Target Flavour: {decision.target_flavour or detected_layer}):[/bold green]"
    )
    append_verified_story_to_knowledge_base(
        proj_cfg.repo_path, story.jira_id, story.summary, decision, human_clarifications
    )

    plan_file = run_dir / "design_plan.json"
    plan = None
    if plan_file.exists() and not args.design and not args.auto:
        plan = TestDesignPlan(**json.loads(plan_file.read_text(encoding="utf-8")))
        if plan.jira_id != story.jira_id:
            plan.jira_id = story.jira_id
            plan_file.write_text(plan.model_dump_json(indent=2), encoding="utf-8")

    ver_res = None
    if (args.heal or args.deliver) and not args.verify and not args.auto and (run_dir / "verification_result.json").exists():
        ver_res = VerificationResult(**json.loads((run_dir / "verification_result.json").read_text(encoding="utf-8")))

    triage_status = None
    if args.deliver and not args.heal and not args.auto and (run_dir / "triage_and_heal.json").exists():
        triage_status = json.loads((run_dir / "triage_and_heal.json").read_text(encoding="utf-8")).get("final_status")

    return {
        "human_clarifications": human_clarifications,
        "detected_layer": detected_layer,
        "relevant_snippets": relevant_snippets,
        "decision": decision,
        "plan": plan,
        "ver_res": ver_res,
        "triage_status": triage_status,
        "phase": "DESIGN",
        "status": "READY_FOR_BUILD",
    }

def node_ui_explore(state: FactoryGraphState) -> dict:
    args = _args(state)
    settings = state["settings"]
    proj_cfg = state["proj_cfg"]
    story = state["story"]
    run_dir = state["run_dir"]

    console.print(f"[yellow]⏳ Running Live Playwright ARIA-Tree UI Explorer (max {args.ui_max_steps} steps)...[/yellow]")
    trace = explore_ui_with_aria_tree(
        settings=settings,
        proj_cfg=proj_cfg,
        jira_id=story.jira_id,
        decision=state["decision"],
        human_clarifications=state.get("human_clarifications", ""),
        run_dir=run_dir,
        ui_url=args.ui_url,
        storage_state_path=args.storage_state,
        headless=not args.ui_headed,
        max_steps=args.ui_max_steps
    )
    if trace.status == "COMPLETED":
        ok_steps = sum(1 for s in trace.steps if s.ok)
        console.print(
            f"[bold green]✔ LIVE UI EXPLORATION COMPLETE:[/bold green] "
            f"{ok_steps}/{len(trace.steps)} live-verified steps -> {run_dir / 'UI_DISCOVERY_TRACE.md'}"
        )
        return {"ui_trace": trace, "phase": "DESIGN"}

    console.print(f"[bold yellow]⚠ UI EXPLORER STOPPED ({trace.status}):[/bold yellow] {trace.summary}")
    return {"ui_trace": trace, "phase": "EVIDENCE", "status": trace.status}

def node_design_and_critic(state: FactoryGraphState) -> dict:
    settings = state["settings"]
    proj_cfg = state["proj_cfg"]
    story = state["story"]
    decision = state["decision"]
    run_dir = state["run_dir"]

    console.print(f"[yellow]⏳ Running Stage 4 (QA Edge-Case & Step-Dictionary Design: {settings.model_coder}) & Stage 5 (Critic)...[/yellow]")
    plan = run_test_design_and_critic(
        settings,
        proj_cfg,
        story.jira_id,
        decision,
        state["step_dictionary_md"],
        state["relevant_snippets"],
        state["human_clarifications"],
        run_dir
    )
    for stale_file in ("verification_result.json", "triage_and_heal.json"):
        sf = run_dir / stale_file
        if sf.exists():
            sf.unlink()

    console.print(f"[bold green]✔ DESIGN & CRITIC PASSED:[/bold green] {len(plan.scenarios)} scenarios mapped to STEP_DICTIONARY.md! (Deferred: {len(plan.deferred_items)})")
    for sc in plan.scenarios:
        reused_cnt = sum(1 for st in sc.steps if "REUSE" in st.status.upper())
        new_cnt = len(sc.steps) - reused_cnt
        console.print(f"  • [{sc.category}] {sc.scenario_id} ({','.join(sc.ac_ids)}): {sc.title} (Reused: {reused_cnt}, New: {new_cnt})")
    for note in plan.critic_notes_applied:
        if "warning" in note.lower() or "verify" in note.lower():
            console.print(f"  [yellow]⚠ {note}[/yellow]")

    return {"plan": plan, "ver_res": None, "triage_status": None, "phase": "IMPLEMENT"}

def node_build(state: FactoryGraphState) -> dict:
    settings = state["settings"]
    proj_cfg = state["proj_cfg"]
    plan = state["plan"]
    run_dir = state["run_dir"]

    console.print(f"[yellow]⏳ Running Stage 6 (Code Build [Engine={settings.build_engine}] + Line-1 Attribution Header Gate)...[/yellow]")
    build_res = execute_code_build(settings, proj_cfg, plan, state["relevant_snippets"], run_dir)
    for stale_file in ("verification_result.json", "triage_and_heal.json"):
        sf = run_dir / stale_file
        if sf.exists():
            sf.unlink()

    console.print(f"[bold green]✔ STAGE 6 BUILD COMPLETE ({build_res.engine_used}):[/bold green]")
    console.print(f"  Scenarios appended: {build_res.scenarios_appended} | Java methods inserted: {build_res.java_methods_inserted}")
    for tf in build_res.touched_files:
        console.print(f"  [green]✔ Stamped Line-1 Attribution Header:[/green] `{tf}`")

    return {"ver_res": None, "triage_status": None, "phase": "VERIFY", "status": "CODE_GENERATED"}

def node_verify(state: FactoryGraphState) -> dict:
    args = _args(state)
    proj_cfg = state["proj_cfg"]
    story = state["story"]
    run_dir = state["run_dir"]

    mode_label = "Compile-Only Check" if args.compile_only else f"{args.repeat}x E2E Execution"
    console.print(f"[yellow]⏳ Running Stage 7 Verification ({mode_label})...[/yellow]")
    ver_res = run_verification_stage(
        proj_cfg, story.jira_id, run_dir, repeat_count=args.repeat, compile_only=args.compile_only
    )
    if ver_res.security_findings:
        console.print(f"[bold red]⚠ Security Leak Scan Alert:[/bold red] {len(ver_res.security_findings)} potential leak(s) detected in logs.")

    if ver_res.overall_passed:
        console.print(f"[bold green]✔ STAGE 7 VERIFICATION PASSED ({ver_res.consecutive_passes} consecutive green runs)![/bold green]")
        return {"ver_res": ver_res, "phase": "DONE", "status": "VERIFIED_PASSED"}

    last_run = ver_res.runs[-1]
    console.print(
        f"[bold red]✖ STAGE 7 VERIFICATION FAILED:[/bold red] Type: [yellow]{last_run.failure_type}[/yellow]\n"
        f"  Summary: {last_run.error_summary}\n"
        f"  Evidence Log: {last_run.evidence_dir}/execution.log"
    )
    return {"ver_res": ver_res, "phase": "VERIFY", "status": "FAILED_NEEDS_TRIAGE"}

def node_triage_and_heal(state: FactoryGraphState) -> dict:
    args = _args(state)
    settings = state["settings"]
    proj_cfg = state["proj_cfg"]
    story = state["story"]
    run_dir = state["run_dir"]

    console.print("[yellow]⏳ Running Stage 8 (Triage) & Stage 9 (Bounded Self-Heal)...[/yellow]")
    heal_res = run_triage_and_heal(
        settings,
        proj_cfg,
        story.jira_id,
        state["decision"],
        state["plan"],
        state["ver_res"],
        run_dir,
        max_attempts=args.max_heal,
        repeat_count=args.repeat
    )
    ver_res = heal_res.final_verification or state["ver_res"]
    if heal_res.final_status == "VERIFIED_PASSED":
        phase, status = "DONE", "VERIFIED_PASSED"
        console.print("[bold green]✔ STAGE 9 SELF-HEAL SUCCEEDED (3x green)![/bold green]")
    elif heal_res.final_status == "APP_DEFECT_REPORTED":
        phase, status = "TRIAGE", "APP_DEFECT_REPORTED"
        console.print(f"[bold red]⚠ APP DEFECT DETECTED (Not Healed):[/bold red] {heal_res.triage.root_cause_summary}")
    else:
        phase, status = "HEAL", heal_res.final_status
        console.print(f"[bold yellow]⚠ TRIAGE/HEAL STOPPED ({heal_res.final_status}):[/bold yellow] See {run_dir / 'TRIAGE_REPORT.md'}")

    return {"ver_res": ver_res, "triage_status": heal_res.final_status, "phase": phase, "status": status}

def node_deliver(state: FactoryGraphState) -> dict:
    args = _args(state)
    settings = state["settings"]
    proj_cfg = state["proj_cfg"]
    story = state["story"]
    git_status = state["git_status"]
    run_dir = state["run_dir"]

    console.print("[yellow]⏳ Running Stage 10 Delivery (TEST_REPORT.md + MR_DRAFT + Git/Jira)...[/yellow]")
    jira_client = JiraCloudClient(settings)
    allow_jira_post = bool(args.post_jira and story.source_type == "JIRA")
    del_res = execute_delivery_stage(
        settings,
        proj_cfg,
        jira_client,
        story,
        git_status.active_branch,
        run_dir,
        state["decision"],
        state.get("plan"),
        state.get("ver_res"),
        triage_status=state.get("triage_status"),
        push=args.push,
        post_jira=allow_jira_post
    )
    console.print(
        f"[bold green]✔ STAGE 10 DELIVERY COMPLETE ({del_res.outcome}):[/bold green] "
        f"QA Report: {del_res.test_report_path} | MR Draft: {del_res.mr_draft_path} | "
        f"Commit: {del_res.commit_sha or 'None'} | Pushed: {del_res.branch_pushed}"
    )
    if del_res.mr_url:
        console.print(f"  [cyan]Draft MR URL:[/cyan] {del_res.mr_url}")
    return {}

def node_finalize_state(state: FactoryGraphState) -> dict:
    args = _args(state)
    proj_cfg = state["proj_cfg"]
    story = state["story"]
    git_status = state["git_status"]
    decision = state["decision"]
    run_dir = state["run_dir"]

    run_state = RunState(
        jira_id=story.jira_id,
        project_name=args.project,
        current_phase=state.get("phase", "EVIDENCE"),
        status=state.get("status", "WAITING_FOR_HUMAN"),
        confidence=decision.confidence,
        last_indexed_commit_sha=git_status.head_sha,
        active_branch=git_status.active_branch,
        updated_at="",
        open_questions=decision.clarification_questions
    )
    save_state_and_render_markdowns(proj_cfg.repo_path, run_state, decision, state.get("human_clarifications", ""))

    usage_file = run_dir / "token_usage.json"
    if usage_file.exists():
        usage = json.loads(usage_file.read_text(encoding="utf-8"))
        console.print(
            f"[dim]Token Usage: {usage.get('total_tokens', 0)} / {usage.get('story_token_budget', 0)} "
            f"({len(usage.get('calls', []))} LLM calls)[/dim]"
        )
    console.print(f"[cyan]Updated state & knowledge files in:[/cyan] {run_dir}")
    return {}

# --- Conditional Edge Routers ---

def route_after_gate(state: FactoryGraphState) -> str:
    args = _args(state)
    decision = state["decision"]
    if not decision.is_ready:
        return "finalize_state"
    if _should_run_ui_explorer(state):
        return "ui_explore"
    plan_exists = (state["run_dir"] / "design_plan.json").exists()
    if args.auto or args.design or (args.build and not plan_exists):
        return "design_and_critic"
    if args.build:
        return "build"
    if args.verify:
        return "verify"
    if args.heal and state.get("ver_res") and not state["ver_res"].overall_passed:
        return "triage_and_heal"
    if args.deliver:
        return "deliver"
    return "finalize_state"

def route_after_ui_explore(state: FactoryGraphState) -> str:
    args = _args(state)
    trace = state.get("ui_trace")
    if trace and trace.status in {"BLOCKED_NEEDS_HUMAN", "PLAYWRIGHT_NOT_INSTALLED", "ENV_UNREACHABLE"}:
        return "finalize_state"
    if args.auto or args.design or args.build:
        return "design_and_critic"
    return "finalize_state"

def route_after_design(state: FactoryGraphState) -> str:
    args = _args(state)
    if args.auto or args.build:
        return "build"
    if args.verify:
        return "verify"
    if args.deliver:
        return "deliver"
    return "finalize_state"

def route_after_build(state: FactoryGraphState) -> str:
    args = _args(state)
    if args.auto or args.verify:
        return "verify"
    if args.deliver:
        return "deliver"
    return "finalize_state"

def route_after_verify(state: FactoryGraphState) -> str:
    args = _args(state)
    ver_res = state.get("ver_res")
    if ver_res and not ver_res.overall_passed and (args.auto or args.heal) and state.get("plan"):
        return "triage_and_heal"
    if args.auto or args.deliver:
        return "deliver"
    return "finalize_state"

def route_after_heal(state: FactoryGraphState) -> str:
    args = _args(state)
    if args.auto or args.deliver:
        return "deliver"
    return "finalize_state"

def run_factory_graph(args: Any, settings: Settings) -> None:
    engine_tag = "[LangGraph: native StateGraph]" if HAS_NATIVE_LANGGRAPH else "[LangGraph-equivalent: StateGraph fallback]"
    console.print(f"[dim]Orchestrator: {engine_tag} | Code Engine: {settings.build_engine}[/dim]")

    serializable_args = CliArgs(vars(args) if hasattr(args, "__dict__") else dict(args))
    initial_state: FactoryGraphState = {"args": serializable_args, "settings": settings}

    if HAS_NATIVE_LANGGRAPH:
        workflow = StateGraph(FactoryGraphState)
        workflow.add_node("intake_and_git", node_intake_and_git)
        workflow.add_node("repo_scan_and_kb", node_repo_scan_and_kb)
        workflow.add_node("evidence_gate", node_evidence_gate)
        workflow.add_node("ui_explore", node_ui_explore)
        workflow.add_node("design_and_critic", node_design_and_critic)
        workflow.add_node("build", node_build)
        workflow.add_node("verify", node_verify)
        workflow.add_node("triage_and_heal", node_triage_and_heal)
        workflow.add_node("deliver", node_deliver)
        workflow.add_node("finalize_state", node_finalize_state)

        workflow.set_entry_point("intake_and_git")
        workflow.add_edge("intake_and_git", "repo_scan_and_kb")
        workflow.add_edge("repo_scan_and_kb", "evidence_gate")
        workflow.add_conditional_edges("evidence_gate", route_after_gate)
        workflow.add_conditional_edges("ui_explore", route_after_ui_explore)
        workflow.add_conditional_edges("design_and_critic", route_after_design)
        workflow.add_conditional_edges("build", route_after_build)
        workflow.add_conditional_edges("verify", route_after_verify)
        workflow.add_conditional_edges("triage_and_heal", route_after_heal)
        workflow.add_edge("deliver", "finalize_state")
        workflow.add_edge("finalize_state", END)

        app = workflow.compile(checkpointer=MemorySaver())
        thread_id = serializable_args.get("jira") or serializable_args.get("run_id") or serializable_args.get("input") or serializable_args.get("project")
        app.invoke(initial_state, config={"configurable": {"thread_id": str(thread_id)}})
        return

    nodes = {
        "intake_and_git": (node_intake_and_git, lambda _: "repo_scan_and_kb"),
        "repo_scan_and_kb": (node_repo_scan_and_kb, lambda _: "evidence_gate"),
        "evidence_gate": (node_evidence_gate, route_after_gate),
        "ui_explore": (node_ui_explore, route_after_ui_explore),
        "design_and_critic": (node_design_and_critic, route_after_design),
        "build": (node_build, route_after_build),
        "verify": (node_verify, route_after_verify),
        "triage_and_heal": (node_triage_and_heal, route_after_heal),
        "deliver": (node_deliver, lambda _: "finalize_state"),
        "finalize_state": (node_finalize_state, lambda _: END),
    }
    curr = "intake_and_git"
    state = dict(initial_state)
    while curr != END:
        fn, router = nodes[curr]
        updates = fn(state)
        if updates:
            state.update(updates)
        curr = router(state)
