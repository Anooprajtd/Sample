import json
import os
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

class ProjectConfig(BaseModel):
    repo_path: Path
    jira_project_key: str
    git_remote: str = "origin"
    default_branch: str = "main"
    branch_prefix: str = "ai/cline-"
    canonical_paths: list[str] = Field(default_factory=list)
    exclude_paths: list[str] = Field(default_factory=lambda: ["Draft.features", "draft", "allure-results", "test-code"])
    flavour_map: dict[str, list[str]] = Field(default_factory=dict)
    input_dir: str = ".ai-factory/inbox"
    dev_base_url: str | None = None
    ui_base_url: str | None = None
    ui_storage_state: str | None = None
    api_spec_url: str | None = None

class Settings(BaseModel):
    jira_base_url: str = os.getenv("JIRA_BASE_URL", "").rstrip("/")
    jira_email: str = os.getenv("JIRA_EMAIL", "")
    jira_api_key: str = os.getenv("JIRA_API_KEY", "")
    llm_base_url: str = os.getenv("LLM_BASE_URL", "")
    llm_api_key: str = os.getenv("LLM_API_KEY", "")
    model_analyst: str = os.getenv("MODEL_ANALYST", "vllm/us-east-2/gemma4-31b-it")
    model_critic: str = os.getenv("MODEL_CRITIC", "vllm/us-east-2/gemma4-31b-it")
    model_coder: str = os.getenv("MODEL_CODER", "vllm/us-east-2/qwen3.8-27b")
    active_model_profile: str = "Qwen3.8 (Remote: Syniverse Gateway)"
    gitlab_api_url: str = os.getenv("GITLAB_API_URL", "").rstrip("/")
    gitlab_token: str = os.getenv("GITLAB_TOKEN", "")
    gitlab_project_id: str = os.getenv("GITLAB_PROJECT_ID", "")
    story_token_budget: int = int(os.getenv("STORY_TOKEN_BUDGET", "250000"))
    llm_max_concurrency: int = int(os.getenv("LLM_MAX_CONCURRENCY", "2"))
    build_engine: str = os.getenv("BUILD_ENGINE", "auto")  # auto, openhands, surgical
    openhands_timeout_sec: int = int(os.getenv("OPENHANDS_TIMEOUT_SEC", "300"))

def load_project_config(
    project_name: str,
    jira_id: str | None = None,
    map_path: str = "project_map.json",
    is_local_input: bool = False
) -> ProjectConfig:
    with open(map_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if project_name not in data:
        raise ValueError(f"Project '{project_name}' not found in {map_path}.")
    cfg = ProjectConfig(**data[project_name])
    if jira_id and not is_local_input and not jira_id.upper().startswith(("LOCAL-", "OKF-", "FILE-")):
        if not jira_id.upper().startswith(f"{cfg.jira_project_key.upper()}-"):
            raise ValueError(f"Isolation Violation: '{jira_id}' does not match '{cfg.jira_project_key}-'")
    return cfg
