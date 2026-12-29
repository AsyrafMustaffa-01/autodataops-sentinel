import os
import uuid

import httpx
import pandas as pd
import streamlit as st

from sentinel.config import get_settings
from sentinel.ml.drift_monitor import evaluate_pipeline_and_drift
from sentinel.ml.sla_model import FEATURE_COLS, train_and_evaluate_lgbm
from sentinel.warehouse.duckdb_client import DuckDBWarehouse
from sentinel.warehouse.pipeline_runner import (
    run_sql_dag,
    seed_olist_raw_tables,
)

API_BASE = os.getenv("SENTINEL_API_URL", "http://localhost:8000")


@st.cache_resource
def get_warehouse() -> DuckDBWarehouse:
    settings = get_settings()
    return DuckDBWarehouse(settings.duckdb_path)


def echarts_bar(
    frame: pd.DataFrame,
    category: str,
    value: str,
    title: str,
    alt: str,
    horizontal: bool = False,
) -> None:
    if horizontal:
        option = {
            "title": {"text": title},
            "tooltip": {"trigger": "axis"},
            "dataset": {"source": frame},
            "xAxis": {},
            "yAxis": {"type": "category"},
            "series": [
                {
                    "type": "bar",
                    "encode": {"x": value, "y": category},
                    "selectedMode": "multiple",
                }
            ],
            "dataZoom": [{"type": "inside"}, {"type": "slider"}],
        }
    else:
        option = {
            "title": {"text": title},
            "tooltip": {"trigger": "axis"},
            "dataset": {"source": frame},
            "xAxis": {"type": "category"},
            "yAxis": {},
            "series": [
                {
                    "type": "bar",
                    "encode": {"x": category, "y": value},
                    "selectedMode": "multiple",
                }
            ],
            "dataZoom": [{"type": "inside"}, {"type": "slider"}],
        }
    st.echarts_chart(option, alt=alt)


st.set_page_config(
    page_title="AutoDataOps-Sentinel incident cockpit",
    layout="wide",
)
st.title(
    "AutoDataOps-Sentinel",
    icon=":material/shield:",
)
st.caption(
    "Autonomous data and ML reliability cockpit"
)

settings = get_settings()
warehouse = get_warehouse()

st.session_state.setdefault("active_incident", None)

with st.sidebar:
    st.header("Live chaos fault simulator")
    st.caption(
        "Inject a reproducible upstream defect or operational shift."
    )
    scenario = st.segmented_control(
        "Scenario",
        [
            "100x cents bug",
            "Carrier congestion surge",
        ],
        default="100x cents bug",
        required=True,
    )

    if st.button(
        "Inject fault and trigger Sentinel",
        icon=":material/bolt:",
        type="primary",
        width="stretch",
    ):
        with st.status(
            "Running incident simulation...",
            expanded=True,
        ) as status:
            st.write("Seeding a 3,000-order baseline...")
            seed_olist_raw_tables(
                warehouse,
                n_orders=3000,
                seed=42,
            )
            run_sql_dag(warehouse, settings.sql_dir)
            with warehouse.connect(read_only=True) as conn:
                reference_frame = conn.execute(
                    "SELECT * FROM mart.ml_order_features "
                    "ORDER BY order_purchase_ts"
                ).df()

            if len(reference_frame) < 40:
                status.update(
                    label="Simulation failed",
                    state="error",
                )
                st.error(
                    "The warehouse did not produce enough feature rows."
                )
                st.stop()

            st.write("Training the reference model...")
            split = int(len(reference_frame) * 0.67)
            model, _ = train_and_evaluate_lgbm(
                reference_frame.iloc[:split],
                reference_frame.iloc[split:],
                tracking_uri=settings.mlflow_tracking_uri,
            )
            reference_predictions = model.predict_proba(
                reference_frame[FEATURE_COLS]
            )[:, 1]

            st.write("Injecting the selected fault...")
            with warehouse.connect(read_only=False) as conn:
                if scenario == "100x cents bug":
                    conn.execute(
                        "UPDATE raw.payments "
                        "SET payment_value = payment_value * 100.0"
                    )
                else:
                    conn.execute(
                        """
                        UPDATE raw.orders
                        SET carrier_backlog_idx = carrier_backlog_idx * 2.1,
                            sla_breached = CASE
                                WHEN carrier_backlog_idx > 0.9
                                THEN 1 ELSE sla_breached
                            END
                        """
                    )

            run_sql_dag(warehouse, settings.sql_dir)
            with warehouse.connect(read_only=True) as conn:
                current_frame = conn.execute(
                    "SELECT * FROM mart.ml_order_features "
                    "ORDER BY order_purchase_ts"
                ).df()
            current_predictions = model.predict_proba(
                current_frame[FEATURE_COLS]
            )[:, 1]
            drift_report = evaluate_pipeline_and_drift(
                reference_frame,
                current_frame,
                reference_predictions,
                current_predictions,
            )

            incident_id = f"inc_{uuid.uuid4().hex[:8]}"
            st.write("Submitting the incident for triage...")
            try:
                response = httpx.post(
                    f"{API_BASE}/api/v1/incidents",
                    json={
                        "incident_id": incident_id,
                        "drift_report": drift_report.__dict__,
                    },
                    timeout=90.0,
                )
                response.raise_for_status()
            except httpx.HTTPError as exc:
                status.update(
                    label="API triage failed",
                    state="error",
                )
                st.error(
                    "The Sentinel API could not accept the incident.",
                    icon=":material/error:",
                )
                st.caption(f"{type(exc).__name__}: {exc}")
                st.stop()

            st.session_state.active_incident = response.json()
            status.update(
                label="Incident submitted",
                state="complete",
            )

incident = st.session_state.active_incident
if incident is None:
    st.info(
        "Choose a fault scenario in the sidebar, then inject it "
        "to start Sentinel triage.",
        icon=":material/info:",
    )
else:
    state = incident["state"]
    diagnosis = state.get("diagnosis", {})

    with st.container(horizontal=True):
        st.metric(
            "Incident",
            incident["incident_id"],
            border=True,
        )
        st.metric(
            "Root cause",
            diagnosis.get("root_cause_class", "N/A"),
            border=True,
        )
        st.metric(
            "Remediation",
            incident.get("remediation_type", "N/A"),
            border=True,
        )
        critic_label = (
            "Passed"
            if incident.get("critic_passed")
            else "Flagged"
        )
        st.metric(
            "Governance critic",
            critic_label,
            border=True,
        )

    view = st.segmented_control(
        "Cockpit view",
        [
            "Lineage and drift",
            "Remediation",
            "Human sign-off",
        ],
        default="Lineage and drift",
        required=True,
    )

    if view == "Lineage and drift":
        st.subheader("Drift and lineage")
        psi_map = state.get(
            "drift_report",
            {},
        ).get("feature_psi", {})
        if psi_map:
            psi_frame = pd.DataFrame(
                {
                    "feature": list(psi_map),
                    "PSI": list(psi_map.values()),
                }
            ).sort_values("PSI", ascending=False)
            echarts_bar(
                psi_frame,
                "feature",
                "PSI",
                "Feature PSI drift",
                "Feature PSI scores, with 0.25 used as the drift threshold",
            )
            threshold_rows = psi_frame[
                psi_frame["PSI"] >= 0.25
            ]
            if not threshold_rows.empty:
                st.warning(
                    "PSI threshold exceeded for: "
                    + ", ".join(threshold_rows["feature"]),
                    icon=":material/warning:",
                )
        else:
            st.caption("No feature PSI scores were supplied.")

        st.subheader("Traced upstream SQL lineage")
        lineage = state.get("lineage_chain", [])
        if lineage:
            st.dataframe(
                lineage,
                hide_index=True,
                alt="SQL lineage nodes and upstream table dependencies",
                width="stretch",
            )
        else:
            st.caption("No SQL lineage nodes were supplied.")

    elif view == "Remediation":
        st.subheader("Verified remediation")
        if incident.get("remediation_type") == "SQL_PATCH":
            sandbox = state.get("sql_patch_result", {})
            st.metric(
                "Distinct order retention",
                (
                    f"{sandbox.get('patched_distinct_orders', 0)} / "
                    f"{sandbox.get('source_distinct_orders', 0)}"
                ),
                delta=f"{sandbox.get('row_loss_pct', 100.0)}% row loss",
                border=True,
            )
            st.markdown("**Unified SQL diff**")
            st.code(
                sandbox.get("unified_diff", ""),
                language="diff",
            )
            violations = sandbox.get("contract_violations", [])
            if violations:
                st.error(
                    f"{len(violations)} post-patch contract violation(s)",
                    icon=":material/error:",
                )
            else:
                st.success(
                    "No post-patch contract violations",
                    icon=":material/check_circle:",
                )
        else:
            challenger = state.get("challenger_result", {})
            with st.container(horizontal=True):
                st.metric(
                    "Challenger ROC-AUC",
                    challenger.get("roc_auc", "N/A"),
                    border=True,
                )
                st.metric(
                    "Brier score",
                    challenger.get("brier_score", "N/A"),
                    border=True,
                )
                st.metric(
                    "Worst-state Brier",
                    challenger.get("worst_state_brier", "N/A"),
                    border=True,
                )
            shap_importance = challenger.get(
                "top_shap_features",
                {},
            )
            if shap_importance:
                shap_frame = pd.DataFrame(
                    {
                        "feature": list(shap_importance),
                        "mean_abs_shap": list(
                            shap_importance.values()
                        ),
                    }
                ).sort_values(
                    "mean_abs_shap",
                    ascending=True,
                )
                echarts_bar(
                    shap_frame,
                    "feature",
                    "mean_abs_shap",
                    "Challenger TreeSHAP drivers",
                    "Horizontal bar chart of mean absolute SHAP values",
                    horizontal=True,
                )

    else:
        st.subheader("Human-in-the-loop sign-off")
        st.markdown(
            incident.get(
                "executive_dossier",
                "No executive dossier is available.",
            )
        )
        if incident.get("next_node") == ["apply_approved_action"]:
            reviewer_notes = st.text_input(
                "Engineering reviewer notes",
                value="Verified blast radius and invariants.",
                key="reviewer_notes",
                max_chars=4000,
            )
            with st.container(horizontal=True):
                approve = st.button(
                    "Approve and apply",
                    icon=":material/check:",
                    type="primary",
                )
                reject = st.button(
                    "Reject remediation",
                    icon=":material/block:",
                )

            if approve or reject:
                decision = "APPROVED" if approve else "REJECTED"
                try:
                    response = httpx.post(
                        (
                            f"{API_BASE}/api/v1/incidents/"
                            f"{incident['incident_id']}/decision"
                        ),
                        json={
                            "decision": decision,
                            "reviewer_notes": reviewer_notes,
                        },
                        timeout=30.0,
                    )
                    response.raise_for_status()
                except httpx.HTTPError as exc:
                    st.error(
                        "The reviewer decision could not be submitted.",
                        icon=":material/error:",
                    )
                    st.caption(f"{type(exc).__name__}: {exc}")
                else:
                    st.session_state.active_incident = response.json()
                    st.rerun()
        else:
            st.success(
                "Final resolution state: "
                f"`{incident.get('applied_status', 'UNKNOWN')}`",
                icon=":material/check_circle:",
            )
