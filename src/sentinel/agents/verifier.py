from sentinel.agents.state import IncidentGraphState


def compile_verified_dossier(state: IncidentGraphState) -> str:
    diagnosis = state.get("diagnosis", {})
    remediation_type = state.get("remediation_type", "UNKNOWN")
    lines = [
        f"# Incident Dossier: `{state.get('incident_id', 'N/A')}`",
        (
            "- **Root Cause Classification:** "
            f"`{diagnosis.get('root_cause_class')}`"
        ),
        f"- **Diagnosis Summary:** {diagnosis.get('root_cause_summary')}",
        (
            "- **Grounded Runbook Citations:** "
            f"`{diagnosis.get('cited_chunk_ids', [])}`"
        ),
        f"- **Selected Remediation Path:** `{remediation_type}`",
    ]

    if remediation_type == "SQL_PATCH":
        sandbox = state.get("sql_patch_result", {})
        lines.extend(
            [
                (
                    "- **Sandbox Distinct Orders:** "
                    f"`{sandbox.get('patched_distinct_orders')} / "
                    f"{sandbox.get('source_distinct_orders')}` "
                    f"(Row Loss: `{sandbox.get('row_loss_pct')}%`)"
                ),
                (
                    "- **Post-Patch Contract Violations:** "
                    f"`{len(sandbox.get('contract_violations', []))}`"
                ),
                "### Verified Unified SQL Diff",
                f"```diff\n{sandbox.get('unified_diff', '')}\n```",
            ]
        )
    else:
        challenger = state.get("challenger_result", {})
        lines.extend(
            [
                (
                    "- **MLflow Challenger Run ID:** "
                    f"`{challenger.get('run_id')}`"
                ),
                (
                    "- **Challenger ROC-AUC:** "
                    f"`{challenger.get('roc_auc')}` | "
                    f"**Brier Score:** `{challenger.get('brier_score')}` "
                    f"(Worst Cohort: `{challenger.get('worst_state_brier')}`)"
                ),
                f"- **Top TreeSHAP Drivers:** `{challenger.get('top_shap_features')}`",
            ]
        )

    verdict = "PASSED" if state.get("critic_passed") else "FLAGGED"
    lines.append(f"- **Governance Critic Verdict:** `{verdict}`")
    lines.append(
        "- **Human Decision:** "
        f"`{state.get('human_decision', 'PENDING')}` "
        f"({state.get('applied_status', 'AWAITING_SIGN_OFF')})"
    )
    return "\n".join(lines)
