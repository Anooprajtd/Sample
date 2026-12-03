from pathlib import Path
from git import Repo, InvalidGitRepositoryError, GitCommandError
from pydantic import BaseModel

class GitSyncStatus(BaseModel):
    tier: str
    active_branch: str
    base_branch: str
    head_sha: str
    changed_files: list[str]
    needs_context_update: bool
    worktree_path: Path | None = None

def ensure_repo_and_detect_branch(
    repo_path: Path,
    jira_id: str,
    default_branch: str = "main",
    branch_prefix: str = "ai/cline-",
    last_indexed_sha: str | None = None,
    use_worktree: bool = False
) -> GitSyncStatus:
    repo_path.mkdir(parents=True, exist_ok=True)
    ai_branch_name = f"{branch_prefix}{jira_id}"
    human_branch_name = f"feature/{jira_id}"

    try:
        repo = Repo(repo_path)
    except InvalidGitRepositoryError:
        repo = Repo.init(repo_path)

    if not repo.head.is_valid():
        readme = repo_path / "README.md"
        if not readme.exists():
            readme.write_text(f"# {repo_path.name}\n", encoding="utf-8")
        repo.index.add([str(readme)])
        repo.index.commit("chore: initial greenfield scaffold (⚠️ AI-assisted)")
        repo.git.branch("-M", default_branch)
        repo.git.checkout("-b", ai_branch_name)
        return GitSyncStatus(
            tier="NEW_PROJECT",
            active_branch=ai_branch_name,
            base_branch=default_branch,
            head_sha=repo.head.commit.hexsha,
            changed_files=["README.md"],
            needs_context_update=True,
            worktree_path=None
        )

    if repo.remotes:
        try:
            repo.remotes.origin.fetch()
        except Exception:
            pass

    existing_branches = [b.name for b in repo.branches]
    base_branch = human_branch_name if human_branch_name in existing_branches else default_branch
    if base_branch not in existing_branches:
        base_branch = repo.active_branch.name

    worktree_dir: Path | None = None
    if use_worktree:
        worktree_dir = repo_path.parent / ".ai-worktrees" / f"{repo_path.name}-{jira_id}"
        worktree_dir.parent.mkdir(parents=True, exist_ok=True)
        tier = "EXISTING_PROJECT_WORKTREE_RESUME" if ai_branch_name in existing_branches else "EXISTING_PROJECT_WORKTREE_NEW"

        # Ensure ai_branch_name is not currently checked out in main repo_path before attaching worktree
        try:
            if not repo.head.is_detached and repo.active_branch.name == ai_branch_name:
                repo.git.checkout(base_branch)
        except Exception:
            pass

        if not worktree_dir.exists():
            if ai_branch_name in existing_branches:
                repo.git.worktree("add", str(worktree_dir), ai_branch_name)
            else:
                repo.git.worktree("add", "-b", ai_branch_name, str(worktree_dir), base_branch)
        wt_repo = Repo(worktree_dir)
        current_sha = wt_repo.head.commit.hexsha
        active_repo = wt_repo
    else:
        if ai_branch_name in existing_branches:
            tier = "EXISTING_PROJECT_RESUME"
            repo.git.checkout(ai_branch_name)
        else:
            tier = "EXISTING_PROJECT_FIRST_RUN"
            repo.git.checkout(base_branch)
            repo.git.checkout("-b", ai_branch_name)
        current_sha = repo.head.commit.hexsha
        active_repo = repo

    changed_files: list[str] = []
    if last_indexed_sha and last_indexed_sha != current_sha:
        try:
            diff_out = active_repo.git.diff("--name-only", last_indexed_sha, current_sha)
            changed_files = [line.strip().replace("\\", "/") for line in diff_out.splitlines() if line.strip()]
        except GitCommandError:
            changed_files = ["INITIAL_OR_UPDATED"]
    elif last_indexed_sha != current_sha:
        changed_files = ["INITIAL_OR_UPDATED"]

    return GitSyncStatus(
        tier=tier,
        active_branch=ai_branch_name,
        base_branch=base_branch,
        head_sha=current_sha,
        changed_files=changed_files,
        needs_context_update=(last_indexed_sha != current_sha),
        worktree_path=worktree_dir
    )

def commit_and_push_story(
    repo_path: Path,
    jira_id: str,
    active_branch: str,
    files_to_stage: list[str],
    remote: str = "origin",
    push: bool = False
) -> tuple[str | None, bool]:
    """Stages story-specific files (never .env/secrets), commits if changed, and optionally pushes."""
    repo = Repo(repo_path)
    safe_files = [
        f for f in sorted(set(files_to_stage))
        if f and not Path(f).name.startswith(".env") and (repo_path / f).exists()
    ]
    if safe_files:
        repo.index.add(safe_files)

    has_changes = bool(repo.index.diff("HEAD")) if repo.head.is_valid() else bool(safe_files)
    commit_sha: str | None = None
    if has_changes:
        commit_msg = f"test({jira_id}): automated E2E tests and evidence (⚠️ AI-assisted)"
        commit = repo.index.commit(commit_msg)
        commit_sha = commit.hexsha
    elif repo.head.is_valid():
        commit_sha = repo.head.commit.hexsha

    pushed = False
    if push and repo.remotes:
        try:
            repo.git.push("-u", remote, active_branch)
            pushed = True
        except GitCommandError:
            pushed = False

    return commit_sha, pushed
