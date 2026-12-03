from datetime import datetime, timezone
from pathlib import Path
from .design_and_critic import TestDesignPlan
from .gate_analyst import GateDecision
from .jira_client import JiraStoryBundle
from .verifier import VerificationResult

CATEGORY_LABELS = {
    "FUNC": "Functional (AC Coverage)",
    "CT": "Contract & Boundary",
    "CC": "Concurrency & Idempotency",
    "SEC": "Security & Leak Checks",
    "NFR": "Non-Functional Resilience",
}

def generate_qa_reports(
    run_dir: Path,
    story: JiraStoryBundle,
    active_branch: str,
    decision: GateDecision | None,
    plan: TestDesignPlan | None,
    ver_res: VerificationResult | None,
    triage_data: dict | None = None
) -> tuple[Path, Path]:
    now_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if ver_res is None:
        verdict = "PENDING EXECUTION — run --build and --verify before merge"
    elif ver_res.overall_passed:
        verdict = "PASS — ready to merge (human review required)"
    else:
        verdict = "BLOCKED / FAIL — review defects or environment evidence"

    scenario_status_map: dict[str, str] = {}
    if ver_res and ver_res.scenario_results:
        for sr in ver_res.scenario_results:
            scenario_status_map[sr.scenario_title.strip()] = sr.status

    scenarios = plan.scenarios if plan else []
    total_sc = len(scenarios)
    cat_counts: dict[str, dict[str, int]] = {
        k: {"count": 0, "pass": 0, "fail": 0, "skip": 0}
        for k in CATEGORY_LABELS
    }

    for sc in scenarios:
        cat = sc.category.upper() if sc.category.upper() in CATEGORY_LABELS else "FUNC"
        cat_counts[cat]["count"] += 1
        st = scenario_status_map.get(sc.title.strip(), "NOT_RUN")
        if st == "PASS":
            cat_counts[cat]["pass"] += 1
        elif st == "FAIL":
            cat_counts[cat]["fail"] += 1
        elif st == "SKIP":
            cat_counts[cat]["skip"] += 1

    run_count = len(ver_res.runs) if ver_res else 0
    consec = ver_res.consecutive_passes if ver_res else 0
    leak_count = len(ver_res.security_findings) if ver_res else 0
    triage_status = (triage_data or {}).get("final_status", "PENDING_RUN" if ver_res is None else "N/A")
    triage_info = (triage_data or {}).get("triage", {})

    # 1. TEST_REPORT.md
    report_lines = [
        f"# Test Report — {story.summary} ({story.jira_id})",
        "",
        f"- **Jira ID:** `{story.jira_id}`",
        "- **Report Owner:** AI Test Factory (QA Agents)",
        f"- **Date:** {now_date}",
        f"- **Branch:** `{active_branch}`",
        f"- **Layer:** `{decision.story_primary_layer if decision else 'API'}`",
        f"- **Verdict:** {verdict}",
        "",
        "> Executive QA summary for automated E2E validation. Full case inventory in [TEST_CASES.md](TEST_CASES.md).",
        "",
        "---",
        "",
        "## 1. Bottom Line",
        "",
        "| Dimension | Result |",
        "|---|---|",
        f"| Automated E2E scenarios | **{total_sc} scenarios** (`{consec}/{run_count}` consecutive green runs) |",
        f"| Acceptance criteria | **{len(decision.acceptance_criteria) if decision else 0} verified ACs** mapped |",
        f"| Contract & Boundary (`CT`) | {cat_counts['CT']['count']} scenarios ({cat_counts['CT']['pass']} pass / {cat_counts['CT']['fail']} fail) |",
        f"| Security (`SEC`) & Leak Scan | {cat_counts['SEC']['count']} scenarios (**{leak_count} response leak findings**) |",
        f"| Concurrency & Idempotency (`CC`) | {cat_counts['CC']['count']} scenarios ({cat_counts['CC']['pass']} pass / {cat_counts['CC']['fail']} fail) |",
        f"| NFR Resilience (`NFR`) | {cat_counts['NFR']['count']} scenarios ({cat_counts['NFR']['pass']} pass / {cat_counts['NFR']['fail']} fail) |",
        "| Performance (`PF`) | Parked by policy (out of scope for this pipeline) |",
        f"| Triage / Defect Status | `{triage_status}` |",
        "",
        "---",
        "",
        "## 2. Test Execution Summary by Category",
        "",
        "| Suite | Count | Pass | Fail | Skip |",
        "|---|---:|---:|---:|---:|",
    ]
    total_pass = sum(v["pass"] for v in cat_counts.values())
    total_fail = sum(v["fail"] for v in cat_counts.values())
    total_skip = sum(v["skip"] for v in cat_counts.values())
    for cat_key, cat_label in CATEGORY_LABELS.items():
        c = cat_counts[cat_key]
        report_lines.append(f"| {cat_label} (`{cat_key}`) | {c['count']} | {c['pass']} | {c['fail']} | {c['skip']} |")
    report_lines.append(f"| Performance (`PF`) | 0 | 0 | 0 | Parked |")
    report_lines.append(f"| **Total** | **{total_sc}** | **{total_pass}** | **{total_fail}** | **{total_skip}** |")

    report_lines.extend([
        "",
        "---",
        "",
        "## 3. Acceptance Criteria Coverage",
        "",
        "| AC | Description | Verified By | Status |",
        "|---|---|---|---|",
    ])
    if decision:
        for ac in decision.acceptance_criteria:
            matching_scs = [sc for sc in scenarios if ac.ac_id in sc.ac_ids]
            sc_refs = ", ".join(f"`{sc.scenario_id}` (`{sc.category}`)" for sc in matching_scs) or "None"
            if not matching_scs:
                ac_st = "NOT COVERED"
            elif ver_res is None:
                ac_st = "PENDING_RUN"
            elif all(scenario_status_map.get(sc.title.strip()) == "PASS" for sc in matching_scs):
                ac_st = "PASS"
            elif any(scenario_status_map.get(sc.title.strip()) == "FAIL" for sc in matching_scs):
                ac_st = "FAIL"
            else:
                ac_st = "PENDING_RUN"
            report_lines.append(f"| `{ac.ac_id}` | {ac.criterion} | {sc_refs} | {ac_st} |")

    leak_status = "PENDING_RUN" if ver_res is None else ("PASS (0 leaks)" if leak_count == 0 else f"ALERT ({leak_count} findings)")
    report_lines.extend([
        "",
        "---",
        "",
        "## 4. Security, Contract, Concurrency & NFR Results",
        "",
        "| Check | Category | Result | Notes |",
        "|---|---|---|---|",
        f"| Response Stack-Trace / Secret Leak Scan | `SEC` | {leak_status} | Passive scan over executed HTTP logs |",
        f"| Auth / Access Negative Scenarios | `SEC` | {cat_counts['SEC']['pass']}/{cat_counts['SEC']['count']} passed | - |",
        f"| Boundary & Payload Contract Scenarios | `CT` | {cat_counts['CT']['pass']}/{cat_counts['CT']['count']} passed | - |",
        f"| Concurrency / Idempotency Scenarios | `CC` | {cat_counts['CC']['pass']}/{cat_counts['CC']['count']} passed | - |",
        f"| Resilience / Retry Scenarios | `NFR` | {cat_counts['NFR']['pass']}/{cat_counts['NFR']['count']} passed | - |",
        "| Performance / Load Testing | `PF` | Parked | Deferred to dedicated performance testing |",
    ])
    if ver_res and ver_res.security_findings:
        report_lines.append("\n### Security Leak Findings")
        for lf in ver_res.security_findings:
            report_lines.append(f"- `{lf.pattern}`: `{lf.snippet}`")

    report_lines.extend([
        "",
        "---",
        "",
        "## 5. Defects & Triage Summary",
        "",
    ])
    if ver_res is None:
        report_lines.append("- Pending verification run.")
    elif triage_info:
        report_lines.extend([
            "| Category | Tier | Confidence | Root Cause | Action |",
            "|---|---|---|---|---|",
            f"| `{triage_info.get('category', 'N/A')}` | `{triage_info.get('tier', 'N/A')}` | `{triage_info.get('confidence', 'N/A')}` | {triage_info.get('root_cause_summary', '')} | {triage_info.get('recommended_action', '')} |",
        ])
    elif not ver_res.overall_passed and ver_res.runs:
        last_r = ver_res.runs[-1]
        report_lines.append(f"- `{last_r.failure_type}`: {last_r.error_summary}")
    else:
        report_lines.append("- None")

    report_lines.extend([
        "",
        "---",
        "",
        "## 6. Deferred Items (Tracked, Non-Guessing)",
        "",
        "| ID | Category | Item | Why Deferred | Pay-back Path |",
        "|---|---|---|---|---|",
        "| `DEF-PF` | `PF` | Throughput / load / latency benchmarks | Parked per QA scope | Run dedicated load suite in staging |",
    ])
    if plan and plan.deferred_items:
        for d in plan.deferred_items:
            report_lines.append(f"| `{d.id}` | `{d.category}` | {d.scenario_title} | {d.why_deferred} | {d.payback_path} |")

    report_lines.extend([
        "",
        "---",
        "",
        "## 7. Sign-Off",
        "",
        "| Gate | Status |",
        "|---|---|",
        f"| AI Test Factory Automated Verification (3x repeat) | {'PASS' if (ver_res and ver_res.overall_passed) else 'PENDING / BLOCKED'} |",
        "| Human QA / TL Merge Review | PENDING |",
    ])

    test_report_path = run_dir / "TEST_REPORT.md"
    test_report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    # 2. TEST_CASES.md
    tc_lines = [
        f"# Test Cases Inventory — `{story.jira_id}`",
        "",
        "| ID | Category | ACs | Title | Feature File | Status |",
        "|---|---|---|---|---|---|",
    ]
    for sc in scenarios:
        st = scenario_status_map.get(sc.title.strip(), "NOT_RUN")
        ac_str = ", ".join(sc.ac_ids) if sc.ac_ids else "N/A (Edge Case)"
        tc_lines.append(
            f"| `{sc.scenario_id}` | `{sc.category}` | `{ac_str}` | {sc.title} | `{sc.target_feature_file}` | `{st}` |"
        )
    test_cases_path = run_dir / "TEST_CASES.md"
    test_cases_path.write_text("\n".join(tc_lines) + "\n", encoding="utf-8")

    return test_report_path, test_cases_path
