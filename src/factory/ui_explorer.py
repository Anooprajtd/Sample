import json
from datetime import datetime, timezone
from pathlib import Path
from pydantic import BaseModel, Field
from .config import Settings, ProjectConfig
from .gate_analyst import GateDecision
from .llm_client import call_llm_json

class AriaElementSnapshot(BaseModel):
    ref: str
    frame_index: int = 0
    frame_hint: str = ""
    role: str
    name: str = ""
    tag: str = ""
    testid: str = ""
    element_id: str = ""
    placeholder: str = ""
    input_type: str = ""
    disabled: bool = False
    value_preview: str = ""

class UIExplorerAction(BaseModel):
    action: str = Field(description="goto, click, fill, select, press, wait, wait_text, assert_visible, done, or blocked")
    ref: str = Field(default="", description="Element ref like e5 or f1_e5")
    value: str = Field(default="", description="URL for goto, text for fill/wait_text/assert_visible, option for select, key for press")
    rationale: str = Field(default="", description="Short reason for this step")

class VerifiedUIStep(BaseModel):
    step_number: int
    action: str
    ref: str = ""
    value: str = ""
    url_before: str
    url_after: str
    opened_new_tab: bool = False
    playwright_java_locator: str = ""
    playwright_ts_locator: str = ""
    locator_unique: bool = False
    ok: bool = True
    error: str = ""
    rationale: str = ""

class UIDiscoveryTrace(BaseModel):
    jira_id: str
    start_url: str
    status: str  # COMPLETED, BLOCKED_NEEDS_HUMAN, MAX_STEPS_REACHED, PLAYWRIGHT_NOT_INSTALLED, ENV_UNREACHABLE
    summary: str
    steps: list[VerifiedUIStep] = Field(default_factory=list)
    console_errors: list[str] = Field(default_factory=list)
    http_5xx_errors: list[str] = Field(default_factory=list)
    screenshot_path: str = ""

ARIA_SNAPSHOT_JS = """
(refPrefix) => {
  const INTERACTIVE_SELECTOR = [
    'a[href]', 'button', 'input', 'select', 'textarea',
    'sui-button', 'sui-datatable', 'mat-row', 'mat-header-cell', 'mat-cell',
    '[routerlink]', '[ng-reflect-router-link]', '[mat-button]', '[mat-raised-button]',
    '[role="button"]', '[role="link"]', '[role="textbox"]', '[role="combobox"]',
    '[role="checkbox"]', '[role="radio"]', '[role="tab"]', '[role="menuitem"]',
    '[role="option"]', '[role="switch"]', '[role="dialog"]', '[role="alert"]',
    '[role="row"]', '[role="columnheader"]', '[role="cell"]', '[role="gridcell"]',
    'table', 'th', 'td', 'h1', 'h2', 'h3', '[data-testid]', '[data-test]', '[data-cy]'
  ].join(',');

  const collectRoots = (root, out = []) => {
    out.push(root);
    const all = root.querySelectorAll('*');
    for (const el of all) {
      if (el.shadowRoot) {
        collectRoots(el.shadowRoot, out);
      }
    }
    return out;
  };

  const roots = collectRoots(document);
  for (const r of roots) {
    r.querySelectorAll('[data-ai-ref]').forEach(el => el.removeAttribute('data-ai-ref'));
  }

  const results = [];
  const seen = new Set();
  const nodes = [];
  for (const r of roots) {
    nodes.push(...Array.from(r.querySelectorAll(INTERACTIVE_SELECTOR)));
  }

  const inferRole = (el) => {
    const explicit = el.getAttribute('role');
    if (explicit) return explicit.toLowerCase();
    const tag = el.tagName.toLowerCase();
    if (tag === 'a' || el.hasAttribute('routerlink') || el.hasAttribute('ng-reflect-router-link')) return 'link';
    if (tag === 'button' || tag === 'sui-button' || el.hasAttribute('mat-button')) return 'button';
    if (tag === 'select') return 'combobox';
    if (tag === 'textarea') return 'textbox';
    if (tag === 'h1' || tag === 'h2' || tag === 'h3') return 'heading';
    if (tag === 'table' || tag === 'sui-datatable') return 'table';
    if (tag === 'th' || tag === 'mat-header-cell') return 'columnheader';
    if (tag === 'td' || tag === 'mat-cell') return 'cell';
    if (tag === 'mat-row') return 'row';
    if (tag === 'input') {
      const t = (el.getAttribute('type') || 'text').toLowerCase();
      if (t === 'checkbox') return 'checkbox';
      if (t === 'radio') return 'radio';
      if (t === 'submit' || t === 'button') return 'button';
      return 'textbox';
    }
    return tag;
  };

  const getAccessibleName = (el) => {
    const ariaLabel = el.getAttribute('aria-label');
    if (ariaLabel && ariaLabel.trim()) return ariaLabel.trim();
    const labelledBy = el.getAttribute('aria-labelledby');
    if (labelledBy) {
      const lbl = document.getElementById(labelledBy);
      if (lbl && lbl.innerText) return lbl.innerText.trim();
    }
    if (el.id) {
      const lbl = document.querySelector(`label[for="${CSS.escape(el.id)}"]`);
      if (lbl && lbl.innerText) return lbl.innerText.trim();
    }
    const parentLabel = el.closest('label');
    if (parentLabel && parentLabel.innerText) return parentLabel.innerText.trim();
    const text = (el.innerText || el.textContent || '').replace(/\\s+/g, ' ').trim();
    if (text) return text.slice(0, 90);
    return (el.getAttribute('placeholder') || el.getAttribute('title') || el.getAttribute('name') || '').trim();
  };

  let idx = 1;
  let cellCount = 0;
  let rowCount = 0;
  for (const el of nodes) {
    if (seen.has(el)) continue;
    seen.add(el);

    const style = window.getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0') continue;
    const rect = el.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) continue;

    const role = inferRole(el);
    if (role === 'cell' || role === 'gridcell') {
      cellCount++;
      if (cellCount > 25) continue;
    }
    if (role === 'row') {
      rowCount++;
      if (rowCount > 12) continue;
    }

    const ref = `${refPrefix}${idx++}`;
    el.setAttribute('data-ai-ref', ref);

    const inputType = el.tagName.toLowerCase() === 'input' ? (el.getAttribute('type') || 'text').toLowerCase() : '';
    let valPreview = '';
    if ('value' in el && typeof el.value === 'string' && el.value) {
      valPreview = inputType === 'password' ? '***' : el.value.slice(0, 50);
    }

    results.push({
      ref,
      role,
      name: getAccessibleName(el).slice(0, 90),
      tag: el.tagName.toLowerCase(),
      testid: el.getAttribute('data-testid') || el.getAttribute('data-test') || el.getAttribute('data-cy') || '',
      element_id: el.id || '',
      placeholder: el.getAttribute('placeholder') || '',
      input_type: inputType,
      disabled: Boolean(el.disabled || el.getAttribute('aria-disabled') === 'true'),
      value_preview: valPreview
    });

    if (results.length >= 110) break;
  }
  return results;
}
"""

JAVA_ROLE_MAP = {
    "button": "AriaRole.BUTTON",
    "link": "AriaRole.LINK",
    "textbox": "AriaRole.TEXTBOX",
    "combobox": "AriaRole.COMBOBOX",
    "checkbox": "AriaRole.CHECKBOX",
    "radio": "AriaRole.RADIO",
    "tab": "AriaRole.TAB",
    "menuitem": "AriaRole.MENUITEM",
    "option": "AriaRole.OPTION",
    "heading": "AriaRole.HEADING",
    "dialog": "AriaRole.DIALOG",
    "alert": "AriaRole.ALERT",
    "switch": "AriaRole.SWITCH",
    "table": "AriaRole.TABLE",
    "columnheader": "AriaRole.COLUMNHEADER",
    "cell": "AriaRole.CELL",
    "row": "AriaRole.ROW",
}

IGNORED_FRAME_URLS = ("cookiebot", "fullstory", "doubleclick", "googletagmanager", "about:blank")

BLOCKER_SIGNALS = (
    "recaptcha", "hcaptcha", "cf-turnstile", "verify you are human",
    "two-factor authentication", "authenticator app", "one-time passcode", "enter mfa"
)

def _escape_quotes(val: str) -> str:
    return val.replace("\\", "\\\\").replace('"', '\\"').replace("'", "\\'")

def _resolve_verified_locators(target_frame, elem: AriaElementSnapshot | None) -> tuple[str, str, bool]:
    if elem is None:
        return "", "", False

    java_prefix = "page" if elem.frame_index == 0 else f'page.frameLocator("iframe").nth({elem.frame_index - 1})'
    ts_prefix = "page" if elem.frame_index == 0 else f"page.frameLocator('iframe').nth({elem.frame_index - 1})"

    if elem.testid:
        esc = _escape_quotes(elem.testid)
        try:
            if target_frame.get_by_test_id(elem.testid).count() == 1:
                return f'{java_prefix}.getByTestId("{esc}")', f"{ts_prefix}.getByTestId('{esc}')", True
        except Exception:
            pass

    if elem.role in JAVA_ROLE_MAP and elem.name:
        esc = _escape_quotes(elem.name)
        try:
            if target_frame.get_by_role(elem.role, name=elem.name, exact=True).count() == 1:
                java_role = JAVA_ROLE_MAP[elem.role]
                return (
                    f'{java_prefix}.getByRole({java_role}, new Page.GetByRoleOptions().setName("{esc}").setExact(true))',
                    f"{ts_prefix}.getByRole('{elem.role}', {{ name: '{esc}', exact: true }})",
                    True
                )
        except Exception:
            pass

    if elem.name and elem.tag in {"input", "textarea", "select"}:
        esc = _escape_quotes(elem.name)
        try:
            if target_frame.get_by_label(elem.name, exact=True).count() == 1:
                return f'{java_prefix}.getByLabel("{esc}")', f"{ts_prefix}.getByLabel('{esc}')", True
        except Exception:
            pass

    if elem.placeholder:
        esc = _escape_quotes(elem.placeholder)
        try:
            if target_frame.get_by_placeholder(elem.placeholder, exact=True).count() == 1:
                return f'{java_prefix}.getByPlaceholder("{esc}")', f"{ts_prefix}.getByPlaceholder('{esc}')", True
        except Exception:
            pass

    if elem.element_id:
        esc = _escape_quotes(elem.element_id)
        try:
            if target_frame.locator(f"#{elem.element_id}").count() == 1:
                return f'{java_prefix}.locator("#{esc}")', f"{ts_prefix}.locator('#{esc}')", True
        except Exception:
            pass

    if elem.role in JAVA_ROLE_MAP and elem.name:
        esc = _escape_quotes(elem.name)
        return (
            f'{java_prefix}.getByRole({JAVA_ROLE_MAP[elem.role]}, new Page.GetByRoleOptions().setName("{esc}")).first()',
            f"{ts_prefix}.getByRole('{elem.role}', {{ name: '{esc}' }}).first()",
            False
        )
    return f'{java_prefix}.locator("{elem.tag}")', f"{ts_prefix}.locator('{elem.tag}')", False

def _snapshot_all_frames(page) -> tuple[list[AriaElementSnapshot], dict[str, object]]:
    all_elements: list[AriaElementSnapshot] = []
    ref_to_frame: dict[str, object] = {}

    for f_idx, frame in enumerate(page.frames):
        f_url = (frame.url or "").lower()
        if f_idx > 0 and (not f_url or any(ign in f_url for ign in IGNORED_FRAME_URLS)):
            continue
        prefix = "e" if f_idx == 0 else f"f{f_idx}_e"
        try:
            raw_elems = frame.evaluate(ARIA_SNAPSHOT_JS, prefix)
        except Exception:
            continue
        for item in raw_elems:
            elem = AriaElementSnapshot(
                **item,
                frame_index=f_idx,
                frame_hint=(frame.name or frame.url[:60]) if f_idx > 0 else "main"
            )
            all_elements.append(elem)
            ref_to_frame[elem.ref] = frame
            if len(all_elements) >= 130:
                return all_elements, ref_to_frame
    return all_elements, ref_to_frame

def _wait_for_spa_hydration(page, max_wait_sec: int = 12) -> tuple[list[AriaElementSnapshot], dict[str, object]]:
    """Waits for networkidle and polls until SPA renders interactive ARIA elements."""
    try:
        page.wait_for_load_state("networkidle", timeout=8000)
    except Exception:
        pass

    elements, ref_to_frame = _snapshot_all_frames(page)
    elapsed = 0
    while not elements and elapsed < max_wait_sec:
        page.wait_for_timeout(1500)
        elapsed += 1.5
        elements, ref_to_frame = _snapshot_all_frames(page)
    return elements, ref_to_frame

def _extract_visible_text_all_frames(page, max_chars: int = 1500) -> str:
    chunks = []
    for f_idx, frame in enumerate(page.frames):
        f_url = (frame.url or "").lower()
        if f_idx > 0 and (not f_url or any(ign in f_url for ign in IGNORED_FRAME_URLS)):
            continue
        try:
            txt = frame.evaluate("() => (document.body && document.body.innerText) ? document.body.innerText : ''")
            txt = " ".join((txt or "").split())
            if txt:
                prefix = "[MAIN] " if f_idx == 0 else f"[IFRAME#{f_idx}] "
                chunks.append(prefix + txt[:900])
        except Exception:
            continue
    return "\n".join(chunks)[:max_chars]

def _format_aria_elements(elements: list[AriaElementSnapshot]) -> str:
    lines = []
    for e in elements:
        parts = [f"[{e.ref}]"]
        if e.frame_index > 0:
            parts.append(f"(iframe#{e.frame_index})")
        parts.append(e.role)
        if e.name:
            parts.append(f'"{e.name}"')
        if e.testid:
            parts.append(f"testid={e.testid}")
        if e.placeholder and e.placeholder != e.name:
            parts.append(f'placeholder="{e.placeholder}"')
        if e.value_preview:
            parts.append(f'val="{e.value_preview}"')
        if e.disabled:
            parts.append("(disabled)")
        lines.append(" ".join(parts))
    return "\n".join(lines) or "(No visible interactive ARIA elements found yet — consider `wait` if SPA is loading)"

def _write_trace_outputs(run_dir: Path, trace: UIDiscoveryTrace) -> None:
    (run_dir / "UI_DISCOVERY_TRACE.json").write_text(trace.model_dump_json(indent=2), encoding="utf-8")

    md_lines = [
        f"# UI DISCOVERY TRACE (Live Playwright ARIA-Tree) — `{trace.jira_id}`",
        f"- **Start URL:** `{trace.start_url}`",
        f"- **Status:** `{trace.status}`",
        f"- **Summary:** {trace.summary}",
        f"- **Generated:** `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}`",
        "",
        "## Live-Verified UI Steps & Semantic Locators",
        "| # | Action | Value | New Tab? | Unique? | Java Playwright Locator | TS Playwright Locator | Result |",
        "|---:|---|---|---|---|---|---|---|",
    ]
    for st in trace.steps:
        status_str = "OK" if st.ok else f"FAIL: {st.error[:80]}"
        md_lines.append(
            f"| {st.step_number} | `{st.action}` (`{st.ref or '-'}`) | `{st.value[:40]}` | "
            f"{'Yes' if st.opened_new_tab else 'No'} | {'Yes' if st.locator_unique else 'No'} | "
            f"`{st.playwright_java_locator}` | `{st.playwright_ts_locator}` | {status_str} |"
        )
    if trace.http_5xx_errors:
        md_lines.append("\n## HTTP 5xx Responses Observed During Exploration")
        for err in trace.http_5xx_errors[:10]:
            md_lines.append(f"- `{err}`")
    if trace.console_errors:
        md_lines.append("\n## Browser Console Errors Observed")
        for err in trace.console_errors[:10]:
            md_lines.append(f"- `{err}`")
    if trace.screenshot_path:
        md_lines.append(f"\n- **Evidence Screenshot:** `{trace.screenshot_path}`")

    (run_dir / "UI_DISCOVERY_TRACE.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

def explore_ui_with_aria_tree(
    settings: Settings,
    proj_cfg: ProjectConfig,
    jira_id: str,
    decision: GateDecision,
    human_clarifications: str,
    run_dir: Path,
    ui_url: str | None = None,
    storage_state_path: str | None = None,
    headless: bool = True,
    max_steps: int = 15
) -> UIDiscoveryTrace:
    """Explores the live web UI via multi-tab, iframe & Shadow-DOM-aware Playwright ARIA Tree snapshots."""
    start_url = ui_url or proj_cfg.ui_base_url or proj_cfg.dev_base_url or ""
    if not start_url:
        trace = UIDiscoveryTrace(
            jira_id=jira_id,
            start_url="",
            status="BLOCKED_NEEDS_HUMAN",
            summary="No UI URL provided. Set `ui_base_url` in project_map.json or pass `--ui-url <URL>`."
        )
        _write_trace_outputs(run_dir, trace)
        return trace

    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        trace = UIDiscoveryTrace(
            jira_id=jira_id,
            start_url=start_url,
            status="PLAYWRIGHT_NOT_INSTALLED",
            summary="Playwright Python package not installed. Run: `uv add playwright && uv run playwright install chromium`"
        )
        _write_trace_outputs(run_dir, trace)
        return trace

    ac_json = json.dumps([ac.model_dump() for ac in decision.acceptance_criteria], indent=2)
    steps_log: list[VerifiedUIStep] = []
    console_errors: list[str] = []
    http_5xx_errors: list[str] = []
    screenshot_out = ""
    final_status = "MAX_STEPS_REACHED"
    final_summary = "Reached max exploration steps before goal state completed."

    sys_prompt = """You are a Live UI Test Explorer driving Chromium via multi-tab, iframe & Shadow-DOM-aware Accessibility (ARIA) Tree snapshots.
GOAL: Walk through the live UI step-by-step to verify the Acceptance Criteria flow and discover real semantic locators.

AVAILABLE ACTIONS (choose ONE per step):
- `goto`: navigate to `value` (URL) — NEVER navigate back to the home/login URL just because a new SPA page is still loading!
- `click`: click element `ref` (e.g. `e4` or `f1_e4`)
- `fill`: type `value` into textbox/input `ref` (ONLY pick `textbox` / `input` / `textarea` refs)
- `select`: select dropdown option `value` on combobox `ref`
- `press`: press keyboard key `value` (e.g. `Enter`, `Escape`) on `ref`
- `wait`: wait 4 seconds + networkidle for an Angular/SPA page or spinner to finish loading
- `wait_text`: wait for text `value` to appear in any frame
- `assert_visible`: verify element `ref` or text `value` is visible to prove an AC
- `done`: all required UI flows and goal states have been verified live (`value` = short summary including observed countries/channels/data)
- `blocked`: hit CAPTCHA, MFA, permission error (403/Access Denied), or broken screen (`value` = exact blocker reason from visible page text)

RULES:
1. Only pick `ref` values present in `CURRENT INTERACTIVE ARIA ELEMENTS`.
2. Check `VISIBLE PAGE TEXT EXCERPT` carefully — if it shows a loading spinner, use `wait`; if it shows an error/403/blank page after waiting, use `blocked`.
3. Never invent credentials; only use credentials explicitly given in the story/clarifications.

Respond ONLY with valid JSON:
{
  "action": "click | fill | select | press | goto | wait | wait_text | assert_visible | done | blocked",
  "ref": "e5 or f1_e5 or empty string",
  "value": "string",
  "rationale": "short 1-line reason"
}"""

    storage_file = storage_state_path or proj_cfg.ui_storage_state
    storage_arg = str(storage_file) if (storage_file and Path(storage_file).exists()) else None

    def _attach_listeners(pg) -> None:
        pg.on("console", lambda msg: console_errors.append(msg.text[:200]) if msg.type == "error" else None)
        pg.on("response", lambda resp: http_5xx_errors.append(f"{resp.status} {resp.url}") if resp.status >= 500 else None)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=headless)
        context_kwargs = {"ignore_https_errors": True}
        if storage_arg:
            context_kwargs["storage_state"] = storage_arg
        context = browser.new_context(**context_kwargs)
        page = context.new_page()
        _attach_listeners(page)

        try:
            page.goto(start_url, wait_until="domcontentloaded", timeout=30000)
            _wait_for_spa_hydration(page, max_wait_sec=10)
        except Exception as e:
            browser.close()
            trace = UIDiscoveryTrace(
                jira_id=jira_id,
                start_url=start_url,
                status="ENV_UNREACHABLE",
                summary=f"Could not open start URL `{start_url}`: {e}"
            )
            _write_trace_outputs(run_dir, trace)
            return trace

        for step_idx in range(1, max_steps + 1):
            curr_url = page.url
            page_title = page.title()
            open_tabs = [f"Tab#{i+1}: {pg.url}" for i, pg in enumerate(context.pages)]
            elements, ref_to_frame = _wait_for_spa_hydration(page, max_wait_sec=9)
            visible_text = _extract_visible_text_all_frames(page)

            if any(sig in visible_text.lower() for sig in BLOCKER_SIGNALS):
                ev_img = run_dir / "evidence" / "ui_blocked.png"
                ev_img.parent.mkdir(parents=True, exist_ok=True)
                page.screenshot(path=str(ev_img), full_page=True)
                screenshot_out = str(ev_img)
                final_status = "BLOCKED_NEEDS_HUMAN"
                final_summary = f"CAPTCHA / MFA challenge detected at `{curr_url}`."
                break

            elem_by_ref = {e.ref: e for e in elements}

            history_summary = "\n".join(
                f"{s.step_number}. {s.action} ref={s.ref or '-'} val='{s.value}' ({s.url_before} -> {s.url_after}) -> {'OK' if s.ok else 'ERR:' + s.error}"
                + (" [OPENED NEW TAB]" if s.opened_new_tab else "")
                for s in steps_log[-10:]
            ) or "None yet."

            user_prompt = f"""### ACCEPTANCE CRITERIA TO EXPLORE & VERIFY
{ac_json}

### HUMAN CLARIFICATIONS
{human_clarifications or "None"}

### CURRENT BROWSER STATE (Step {step_idx}/{max_steps})
Active URL: {curr_url}
Active Title: {page_title}
Open Tabs ({len(open_tabs)}): {', '.join(open_tabs)}
Frames on Active Page: {len(page.frames)}

### VISIBLE PAGE TEXT EXCERPT
{visible_text or "(Empty body text)"}

### PREVIOUS ACTIONS TAKEN
{history_summary}

### CURRENT INTERACTIVE ARIA ELEMENTS (MAIN + IFRAMES + SHADOW DOM)
{_format_aria_elements(elements)}
"""
            parsed = call_llm_json(
                settings,
                settings.model_analyst,
                sys_prompt,
                user_prompt,
                run_dir=run_dir
            )
            act = UIExplorerAction(**parsed)

            if act.action == "done":
                final_status = "COMPLETED"
                final_summary = act.value or act.rationale or "UI flow explored and verified live."
                ev_img = run_dir / "evidence" / "ui_final_state.png"
                ev_img.parent.mkdir(parents=True, exist_ok=True)
                page.screenshot(path=str(ev_img), full_page=True)
                screenshot_out = str(ev_img)
                break

            if act.action == "blocked":
                final_status = "BLOCKED_NEEDS_HUMAN"
                final_summary = act.value or act.rationale or "Explorer reported blocker."
                ev_img = run_dir / "evidence" / "ui_blocked.png"
                ev_img.parent.mkdir(parents=True, exist_ok=True)
                page.screenshot(path=str(ev_img), full_page=True)
                screenshot_out = str(ev_img)
                break

            target_elem = elem_by_ref.get(act.ref)
            target_frame = ref_to_frame.get(act.ref, page.main_frame)
            java_loc, ts_loc, is_unique = _resolve_verified_locators(target_frame, target_elem)
            ok = True
            err_msg = ""
            opened_new_tab = False
            pages_before = list(context.pages)

            try:
                if act.action == "goto":
                    page.goto(act.value, wait_until="domcontentloaded", timeout=25000)
                elif act.action == "wait":
                    page.wait_for_timeout(4000)
                    try:
                        page.wait_for_load_state("networkidle", timeout=8000)
                    except Exception:
                        pass
                elif act.action == "click":
                    target_frame.locator(f'[data-ai-ref="{act.ref}"]').first.click(timeout=10000)
                elif act.action == "fill":
                    target_frame.locator(f'[data-ai-ref="{act.ref}"]').first.fill(act.value, timeout=10000)
                elif act.action == "select":
                    target_frame.locator(f'[data-ai-ref="{act.ref}"]').first.select_option(act.value, timeout=10000)
                elif act.action == "press":
                    if act.ref:
                        target_frame.locator(f'[data-ai-ref="{act.ref}"]').first.press(act.value or "Enter", timeout=10000)
                    else:
                        page.keyboard.press(act.value or "Enter")
                elif act.action == "wait_text":
                    found = False
                    for fr in page.frames:
                        try:
                            if fr.get_by_text(act.value).count() > 0:
                                fr.get_by_text(act.value).first.wait_for(state="visible", timeout=8000)
                                found = True
                                break
                        except Exception:
                            continue
                    if not found:
                        page.get_by_text(act.value).first.wait_for(state="visible", timeout=10000)
                    java_loc = f'page.getByText("{_escape_quotes(act.value)}")'
                    ts_loc = f"page.getByText('{_escape_quotes(act.value)}')"
                    is_unique = True
                elif act.action == "assert_visible":
                    if act.ref:
                        target_frame.locator(f'[data-ai-ref="{act.ref}"]').first.wait_for(state="visible", timeout=10000)
                    elif act.value:
                        page.get_by_text(act.value).first.wait_for(state="visible", timeout=10000)
                        java_loc = f'page.getByText("{_escape_quotes(act.value)}")'
                        ts_loc = f"page.getByText('{_escape_quotes(act.value)}')"
                        is_unique = True
                else:
                    ok = False
                    err_msg = f"Unsupported action `{act.action}`"

                page.wait_for_timeout(1500)

                if len(context.pages) > len(pages_before):
                    new_page = context.pages[-1]
                    _attach_listeners(new_page)
                    try:
                        new_page.wait_for_load_state("domcontentloaded", timeout=20000)
                        _wait_for_spa_hydration(new_page, max_wait_sec=10)
                    except Exception:
                        pass
                    page = new_page
                    opened_new_tab = True
                elif page.url != curr_url:
                    _wait_for_spa_hydration(page, max_wait_sec=12)
            except Exception as e:
                ok = False
                err_msg = str(e)[:220]

            logged_val = "***REDACTED***" if (target_elem and target_elem.input_type == "password") else act.value
            steps_log.append(VerifiedUIStep(
                step_number=step_idx,
                action=act.action,
                ref=act.ref,
                value=logged_val,
                url_before=curr_url,
                url_after=page.url,
                opened_new_tab=opened_new_tab,
                playwright_java_locator=java_loc,
                playwright_ts_locator=ts_loc,
                locator_unique=is_unique,
                ok=ok,
                error=err_msg,
                rationale=act.rationale
            ))

        browser.close()

    trace = UIDiscoveryTrace(
        jira_id=jira_id,
        start_url=start_url,
        status=final_status,
        summary=final_summary,
        steps=steps_log,
        console_errors=console_errors[:15],
        http_5xx_errors=http_5xx_errors[:15],
        screenshot_path=screenshot_out
    )
    _write_trace_outputs(run_dir, trace)
    return trace
