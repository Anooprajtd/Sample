import argparse
from rich.console import Console
from rich.panel import Panel
from .config import Settings
from .graph_orchestrator import run_factory_graph

console = Console()

def main():
    parser = argparse.ArgumentParser(description="AI Test Factory - Universal LangGraph & OpenHands Orchestrator")
    parser.add_argument("--project", required=True, help="Project key from project_map.json")
    parser.add_argument("--jira", required=False, default=None, help="Jira story ID (if omitted, falls back to .ai-factory/inbox/ or --input)")
    parser.add_argument("--input", type=str, default=None, help="Path to .okf bundle/dir or .txt/.md/.feature/.csv file")
    parser.add_argument("--topic", type=str, default=None, help="Optional topic filter when reading a multi-module .okf bundle")
    parser.add_argument("--run-id", type=str, default=None, help="Optional custom run/branch/tag ID for file/OKF inputs")
    parser.add_argument("--engine", type=str, default=None, choices=["auto", "openhands", "surgical"], help="Code build engine (default: auto)")
    parser.add_argument("--auto", action="store_true", help="Run full LangGraph pipeline (Gate -> [UI Explore] -> Design -> Build -> Verify -> Heal -> Deliver)")
    parser.add_argument("--ui-explore", action="store_true", help="Force Live Playwright ARIA-Tree UI Explorer before Design/Build")
    parser.add_argument("--ui-url", type=str, default=None, help="Target web app URL for Live UI Explorer (overrides project_map.json ui_base_url)")
    parser.add_argument("--storage-state", type=str, default=None, help="Path to Playwright storageState.json for pre-authenticated seed login")
    parser.add_argument("--ui-headed", action="store_true", help="Run Playwright UI Explorer in headed (visible browser) mode")
    parser.add_argument("--ui-max-steps", type=int, default=15, help="Max live UI exploration steps (default: 15)")
    parser.add_argument("--mock-jira", type=str, default=None)
    parser.add_argument("--post-jira", action="store_true", help="Post idempotent comments/labels to Jira (default: dry run)")
    parser.add_argument("--worktree", action="store_true", help="Run inside an isolated git worktree under .ai-worktrees/")
    parser.add_argument("--rebuild-kb", action="store_true", help="Force one-time regeneration of PROJECT_BASE.md and BUSINESS_KNOWLEDGE.md")
    parser.add_argument("--design", action="store_true", help="Run Stage 4 (Test Design + CT/SEC/CC/NFR Edge Cases) & Stage 5 (Critic)")
    parser.add_argument("--build", action="store_true", help="Run Stage 6 (Code Build + Line-1 Attribution Header)")
    parser.add_argument("--verify", action="store_true", help="Run Stage 7 (Execute tests & capture Evidence Bundle)")
    parser.add_argument("--heal", action="store_true", help="Run Stage 8 (Triage) & Stage 9 (Bounded Self-Heal T0-T2) if verification fails")
    parser.add_argument("--deliver", action="store_true", help="Run Stage 10 (TEST_REPORT.md, MR_DRAFT.md, optional push/MR & Jira write-back)")
    parser.add_argument("--push", action="store_true", help="With --deliver, push branch and open Draft GitLab MR if configured")
    parser.add_argument("--max-heal", type=int, default=3, help="Max bounded heal attempts (default: 3)")
    parser.add_argument("--compile-only", action="store_true", help="With --verify, run mvn test-compile first to verify syntax without hitting live endpoints")
    parser.add_argument("--repeat", type=int, default=3, help="Number of repeat runs for Stage 7 flakiness check (default: 3)")
    args = parser.parse_args()

    settings = Settings()
    if args.engine:
        settings.build_engine = args.engine

    target_label = args.jira or args.input or "Inbox Fallback (.okf / .txt)"
    console.print(
        Panel(
            f"[bold cyan]AI Test Factory (Universal LangGraph + OpenHands + Live ARIA UI Explorer)[/bold cyan]\n"
            f"Project: {args.project} | Input: {target_label}"
        )
    )
    run_factory_graph(args, settings)

if __name__ == "__main__":
    main()
