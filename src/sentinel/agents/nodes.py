import json
from dataclasses import asdict

from sentinel.agents.sandbox_runner import test_sql_patch_in_sandbox
from sentinel.agents.state import (
    ForensicsOutput,
    IncidentGraphState,
    SQLPatchProposal,
)
from sentinel.agents.verifier import compile_verified_dossier
from sentinel.config import Settings
from sentinel.lineage.ast_lineage import (
    parse_sql_dag_lineage,
    trace_upstream_chain,
)
from sentinel.lineage.sql_guard import profile_warehouse_layers
from sentinel.llm.router import LLMRouter
from sentinel.ml.sla_model import train_and_evaluate_lgbm
from sentinel.rag.hybrid_store import search_runbooks_hybrid
from sentinel.warehouse.duckdb_client import DuckDBWarehouse


class SentinelNodes:
    def __init__(
        self,
        wh: DuckDBWarehouse,
        router: LLMRouter,
        settings: Settings,
    ) -> None:
        self.wh = wh
        self.router = router
        self.settings = settings

    def triage_lineage_node(self, state: IncidentGraphState) -> dict:
        dag = parse_sql_dag_lineage(self.settings.sql_dir)
        failing_table = state["drift_report"]["failing_table"]
        chain = [
            asdict(node)
            for node in trace_upstream_chain(dag, failing_table)
        ]
        profile = profile_warehouse_layers(self.wh)
        return {
            "lineage_chain": chain,
            "warehouse_profile": profile,
            "revision_count": state.get("revision_count", 0),
            "total_tokens": state.get("total_tokens", 0),
        }

    def forensics_rag_node(self, state: IncidentGraphState) -> dict:
        drift = state["drift_report"]
        query = (
            f"{drift['primary_failing_column']} "
            f"{json.dumps(drift['contract_violations'])} drift"
        )
        chunks = search_runbooks_hybrid(query, self.router, top_k=2)
        valid_chunk_ids = {chunk.chunk_id for chunk in chunks}

        prompt = [
            {
                "role": "user",
                "content": (
                    "Diagnose this data/ML pipeline incident.\n"
                    f"Drift Report: {json.dumps(drift)}\n"
                    "Warehouse Layer Stats: "
                    f"{json.dumps(state['warehouse_profile'])}\n"
                    "Upstream SQL Lineage: "
                    f"{json.dumps(state['lineage_chain'])}\n"
                    f"Runbooks: {json.dumps([asdict(chunk) for chunk in chunks])}\n"
                    "Classify strictly per Runbook RB-204."
                ),
            }
        ]
        parsed, metadata = self.router.complete_structured(
            prompt, ForensicsOutput, tier="reasoning"
        )
        parsed.cited_chunk_ids = [
            chunk_id
            for chunk_id in parsed.cited_chunk_ids
            if chunk_id in valid_chunk_ids
        ]
        remediation_type = (
            "ML_CHALLENGER"
            if parsed.root_cause_class == "GENUINE_CONCEPT_DRIFT"
            else "SQL_PATCH"
        )
        return {
            "retrieved_runbooks": [asdict(chunk) for chunk in chunks],
            "diagnosis": parsed.model_dump(),
            "remediation_type": remediation_type,
            "total_tokens": (
                state.get("total_tokens", 0)
                + metadata.prompt_tokens
                + metadata.completion_tokens
            ),
        }

    def sql_patch_sandbox_node(self, state: IncidentGraphState) -> dict:
        diagnosis = state["diagnosis"]
        target_file = diagnosis.get("target_sql_file") or (
            "01_stg_orders_enriched.sql"
        )
        if target_file == "NONE":
            target_file = "01_stg_orders_enriched.sql"
        target_path = self.settings.sql_dir / target_file
        if not target_path.is_file():
            raise FileNotFoundError(f"Target SQL file does not exist: {target_path}")
        current_sql = target_path.read_text(encoding="utf-8")
        feedback = state.get("critic_issues", [])

        prompt = [
            {
                "role": "user",
                "content": (
                    f"Write a minimal DuckDB SQL fix for `{target_file}`.\n"
                    f"Diagnosis: {json.dumps(diagnosis)}\n"
                    "Warehouse Stats: "
                    f"{json.dumps(state['warehouse_profile'])}\n"
                    "Previous Critic Rejections (MUST FIX): "
                    f"{json.dumps(feedback)}\n"
                    f"Current SQL:\n```sql\n{current_sql}\n```\n"
                    "CRITICAL RULE: Never filter or drop rows with WHERE "
                    "to hide bad values."
                ),
            }
        ]
        proposal, metadata = self.router.complete_structured(
            prompt, SQLPatchProposal, tier="reasoning"
        )
        sandbox_result = test_sql_patch_in_sandbox(
            self.wh,
            self.settings.sql_dir,
            target_file,
            proposal.patched_sql,
            run_id=f"inc_{state.get('revision_count', 0)}",
        )
        result = asdict(sandbox_result)
        result["target_sql_file"] = target_file
        result["patched_sql"] = proposal.patched_sql
        result["explanation"] = proposal.explanation
        return {
            "sql_patch_result": result,
            "total_tokens": (
                state.get("total_tokens", 0)
                + metadata.prompt_tokens
                + metadata.completion_tokens
            ),
        }

    def ml_challenger_node(self, state: IncidentGraphState) -> dict:
        with self.wh.connect(read_only=True) as conn:
            frame = conn.execute(
                "SELECT * FROM mart.ml_order_features "
                "ORDER BY order_purchase_ts"
            ).df()
        if len(frame) < 40:
            raise ValueError(
                "Challenger training requires at least 40 mart feature rows"
            )
        recent = frame.iloc[len(frame) // 2 :].copy()
        split = int(len(recent) * 0.75)
        if split < 10 or len(recent) - split < 10:
            raise ValueError(
                "Challenger train/evaluation split is too small"
            )
        _, summary = train_and_evaluate_lgbm(
            recent.iloc[:split],
            recent.iloc[split:],
            register_as_champion=False,
            tracking_uri=self.settings.mlflow_tracking_uri,
        )
        return {"challenger_result": asdict(summary)}

    def governance_critic_node(self, state: IncidentGraphState) -> dict:
        issues: list[str] = []
        if state["remediation_type"] == "SQL_PATCH":
            sandbox = state.get("sql_patch_result", {})
            if not sandbox.get("syntax_valid"):
                issues.append(
                    f"SQL_SYNTAX_ERROR: {sandbox.get('error_message', '')}"
                )
            if sandbox.get("row_loss_pct", 100.0) > 1.0:
                issues.append(
                    "SILENT_ROW_LOSS_VIOLATION: Patch dropped "
                    f"{sandbox.get('row_loss_pct')}% of distinct orders "
                    "(>1% limit)."
                )
            if sandbox.get("contract_violations"):
                issues.append(
                    "CONTRACT_VIOLATIONS_REMAIN: "
                    f"{sandbox.get('contract_violations')}"
                )
        else:
            challenger = state.get("challenger_result", {})
            if challenger.get("roc_auc", 0.0) < 0.60:
                issues.append(
                    f"CHALLENGER_AUC_TOO_LOW: {challenger.get('roc_auc')}"
                )
            if challenger.get("worst_state_brier", 1.0) > 0.30:
                issues.append(
                    "SUBGROUP_CALIBRATION_REGRESSION: "
                    f"worst_state_brier="
                    f"{challenger.get('worst_state_brier')}"
                )

        critic_passed = not issues
        revision_count = state.get("revision_count", 0)
        if not critic_passed:
            revision_count += 1
        updated_state = {
            **state,
            "critic_passed": critic_passed,
            "critic_issues": issues,
            "revision_count": revision_count,
            "human_decision": "PENDING",
            "applied_status": "AWAITING_HUMAN_APPROVAL",
        }
        return {
            "critic_passed": critic_passed,
            "critic_issues": issues,
            "revision_count": revision_count,
            "human_decision": "PENDING",
            "applied_status": "AWAITING_HUMAN_APPROVAL",
            "executive_dossier": compile_verified_dossier(updated_state),
        }

    def apply_approved_action_node(self, state: IncidentGraphState) -> dict:
        decision = state.get("human_decision", "REJECTED")
        if decision != "APPROVED":
            applied_status = "ABORTED_BY_HUMAN"
        elif state["remediation_type"] == "SQL_PATCH":
            sandbox = state["sql_patch_result"]
            target = self.settings.sql_dir / sandbox["target_sql_file"]
            target.write_text(sandbox["patched_sql"], encoding="utf-8")
            applied_status = f"SQL_PATCH_WRITTEN:{sandbox['target_sql_file']}"
        else:
            applied_status = (
                "CHALLENGER_PROMOTED:"
                f"{state['challenger_result']['run_id']}"
            )

        updated_state = {**state, "applied_status": applied_status}
        return {
            "applied_status": applied_status,
            "executive_dossier": compile_verified_dossier(updated_state),
        }
