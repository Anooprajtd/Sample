import json
from pathlib import Path
import httpx
from pydantic import BaseModel
from .config import Settings

class JiraComment(BaseModel):
    author: str
    created: str
    body: str

class JiraStoryBundle(BaseModel):
    jira_id: str
    issue_type: str = "Story"
    summary: str
    status: str
    reporter: str
    description: str
    comments: list[JiraComment]
    labels: list[str]

def _extract_text_from_adf(node: dict | list | str | None) -> str:
    if node is None:
        return ""
    if isinstance(node, str):
        return node
    if isinstance(node, list):
        return " ".join(_extract_text_from_adf(item) for item in node)
    if isinstance(node, dict):
        text_parts = []
        if node.get("type") == "text" and "text" in node:
            text_parts.append(node["text"])
        if "content" in node:
            text_parts.append(_extract_text_from_adf(node["content"]))
        if node.get("type") in {"paragraph", "heading", "listItem", "codeBlock"}:
            text_parts.append("\n")
        return "".join(text_parts)
    return ""

class JiraCloudClient:
    def __init__(self, settings: Settings):
        self.base_url = settings.jira_base_url
        self.auth = (settings.jira_email, settings.jira_api_key)
        self.headers = {"Accept": "application/json", "Content-Type": "application/json"}

    def _is_configured(self) -> bool:
        return bool(self.base_url and self.auth[0] and self.auth[1])

    def _post_comment_and_update_labels(
        self,
        jira_id: str,
        body_text: str,
        add_label: str | None = None,
        remove_label: str | None = None
    ) -> bool:
        if not self._is_configured():
            return False

        payload = {
            "body": {
                "type": "doc",
                "version": 1,
                "content": [{"type": "paragraph", "content": [{"type": "text", "text": body_text}]}]
            }
        }
        comment_url = f"{self.base_url}/rest/api/3/issue/{jira_id}/comment"
        issue_url = f"{self.base_url}/rest/api/3/issue/{jira_id}"

        with httpx.Client(auth=self.auth, headers=self.headers, timeout=30.0) as client:
            resp = client.post(comment_url, json=payload)
            if resp.status_code not in {200, 201}:
                return False

            label_ops = []
            if add_label:
                label_ops.append({"add": add_label})
            if remove_label:
                label_ops.append({"remove": remove_label})
            if label_ops:
                client.put(issue_url, json={"update": {"labels": label_ops}})
        return True

    def fetch_story(self, jira_id: str, mock_file: Path | None = None) -> JiraStoryBundle:
        if mock_file and mock_file.exists():
            data = json.loads(mock_file.read_text(encoding="utf-8"))
            return JiraStoryBundle(**data)

        url = f"{self.base_url}/rest/api/3/issue/{jira_id}"
        with httpx.Client(auth=self.auth, headers=self.headers, timeout=30.0) as client:
            resp = client.get(url)
            if resp.status_code != 200:
                raise RuntimeError(f"Jira API Error ({resp.status_code}) fetching {jira_id}: {resp.text}")
            raw = resp.json()

        fields = raw.get("fields", {})
        desc_raw = fields.get("description")
        description = _extract_text_from_adf(desc_raw).strip() if isinstance(desc_raw, dict) else str(desc_raw or "")

        comments_list = []
        for c in fields.get("comment", {}).get("comments", []):
            c_body = _extract_text_from_adf(c.get("body")).strip()
            comments_list.append(JiraComment(
                author=c.get("author", {}).get("displayName", "Unknown"),
                created=c.get("created", ""),
                body=c_body
            ))

        reporter_info = fields.get("reporter") or {}
        issue_type_info = fields.get("issuetype") or {}
        return JiraStoryBundle(
            jira_id=jira_id,
            issue_type=issue_type_info.get("name", "Story"),
            summary=fields.get("summary", ""),
            status=fields.get("status", {}).get("name", "Unknown"),
            reporter=reporter_info.get("displayName", "Unknown"),
            description=description,
            comments=comments_list,
            labels=fields.get("labels", [])
        )

    def post_clarification_comment(
        self,
        jira_id: str,
        questions: list[str],
        reporter: str = "",
        existing_labels: list[str] | None = None,
        dry_run: bool = True
    ) -> bool:
        waiting_label = "ai-factory-waiting"
        if dry_run:
            return False
        if existing_labels and waiting_label in existing_labels:
            return False

        reporter_tag = f"@{reporter} " if reporter and reporter != "Unknown" else ""
        body_text = (
            f"{reporter_tag}AI Test Factory requires clarification before generating tests:\n"
            + "\n".join(f"- {q}" for q in questions)
        )
        return self._post_comment_and_update_labels(jira_id, body_text, add_label=waiting_label)

    def post_delivery_comment(
        self,
        jira_id: str,
        body_text: str,
        outcome_label: str,
        existing_labels: list[str] | None = None,
        dry_run: bool = True
    ) -> bool:
        if dry_run:
            return False
        if existing_labels and outcome_label in existing_labels:
            return False
        remove_lbl = "ai-factory-waiting" if (existing_labels and "ai-factory-waiting" in existing_labels) else None
        return self._post_comment_and_update_labels(
            jira_id,
            body_text,
            add_label=outcome_label,
            remove_label=remove_lbl
        )
