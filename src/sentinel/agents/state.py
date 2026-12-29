from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field


class ForensicsOutput(BaseModel):
    root_cause_class: Literal[
        "SQL_LOGIC_BUG",
        "SCHEMA_CONTRACT_BREAK",
        "GENUINE_CONCEPT_DRIFT",
    ]
    root_cause_summary: str
    target_sql_file: str = Field(
        description="SQL file to patch, or NONE for genuine drift"
    )
    cited_chunk_ids: list[str]


class SQLPatchProposal(BaseModel):
    target_sql_file: str
    patched_sql: str
    explanation: str


class IncidentGraphState(TypedDict, total=False):
    incident_id: str
    drift_report: dict[str, Any]
    lineage_chain: list[dict[str, Any]]
    warehouse_profile: dict[str, Any]
    retrieved_runbooks: list[dict[str, Any]]
    diagnosis: dict[str, Any]
    remediation_type: Literal["SQL_PATCH", "ML_CHALLENGER"]
    sql_patch_result: dict[str, Any]
    challenger_result: dict[str, Any]
    critic_passed: bool
    critic_issues: list[str]
    revision_count: int
    human_decision: Literal["PENDING", "APPROVED", "REJECTED"]
    human_notes: str
    applied_status: str
    executive_dossier: str
    total_tokens: int
    latency_ms: int
