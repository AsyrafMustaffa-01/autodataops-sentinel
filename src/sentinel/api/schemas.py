import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

_INCIDENT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


def validate_incident_id(value: str) -> str:
    if not _INCIDENT_ID_RE.fullmatch(value):
        raise ValueError(
            "incident_id must contain 1-128 letters, digits, underscores, or hyphens"
        )
    return value


class CreateIncidentRequest(BaseModel):
    incident_id: str = Field(min_length=1, max_length=128)
    drift_report: dict[str, Any]

    @field_validator("incident_id")
    @classmethod
    def incident_id_format(cls, value: str) -> str:
        return validate_incident_id(value)


class HumanDecisionRequest(BaseModel):
    decision: Literal["APPROVED", "REJECTED"]
    reviewer_notes: str = Field(default="", max_length=4000)


class IncidentStatusResponse(BaseModel):
    incident_id: str
    next_node: list[str]
    remediation_type: str | None = None
    critic_passed: bool | None = None
    applied_status: str | None = None
    executive_dossier: str | None = None
    state: dict[str, Any]
