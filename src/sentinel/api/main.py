from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, status

from sentinel.agents.graph import build_sentinel_graph
from sentinel.agents.nodes import SentinelNodes
from sentinel.api.schemas import (
    CreateIncidentRequest,
    HumanDecisionRequest,
    IncidentStatusResponse,
    validate_incident_id,
)
from sentinel.config import Settings, get_settings
from sentinel.llm.router import LLMRouter
from sentinel.warehouse.duckdb_client import DuckDBWarehouse


def _config(incident_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": incident_id}}


def _response_from_snapshot(
    incident_id: str,
    snapshot: Any,
) -> IncidentStatusResponse:
    values = dict(snapshot.values)
    return IncidentStatusResponse(
        incident_id=incident_id,
        next_node=list(snapshot.next),
        remediation_type=values.get("remediation_type"),
        critic_passed=values.get("critic_passed"),
        applied_status=values.get("applied_status"),
        executive_dossier=values.get("executive_dossier"),
        state=values,
    )


def create_app(
    custom_graph: Any | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    configured_settings = settings or get_settings()
    app = FastAPI(
        title="AutoDataOps-Sentinel API",
        version="0.1.0",
        lifespan=None,
    )
    app.state.checkpointer_backend = "memory"
    app.state.graph = custom_graph

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if custom_graph is not None:
            application.state.graph = custom_graph
            application.state.checkpointer_backend = "provided"
            yield
            return

        warehouse = DuckDBWarehouse(configured_settings.duckdb_path)
        router = LLMRouter(configured_settings)
        nodes = SentinelNodes(warehouse, router, configured_settings)

        try:
            from langgraph.checkpoint.postgres import PostgresSaver

            dsn = (
                f"{configured_settings.postgres_dsn}"
                "?connect_timeout=2"
            )
            with PostgresSaver.from_conn_string(dsn) as checkpointer:
                checkpointer.setup()
                application.state.graph = build_sentinel_graph(
                    nodes,
                    checkpointer=checkpointer,
                )
                application.state.checkpointer_backend = "postgres"
                yield
        except Exception as exc:  # noqa: BLE001
            application.state.graph = build_sentinel_graph(
                nodes,
                checkpointer=None,
            )
            application.state.checkpointer_backend = "memory"
            application.state.checkpointer_fallback = (
                f"{type(exc).__name__}: {exc}"
            )
            yield

    app.router.lifespan_context = lifespan

    @app.get("/health")
    def health() -> dict[str, str]:
        return {
            "status": "ok",
            "service": "autodataops-sentinel",
            "checkpointer": app.state.checkpointer_backend,
        }

    @app.post(
        "/api/v1/incidents",
        response_model=IncidentStatusResponse,
        status_code=status.HTTP_200_OK,
    )
    def trigger_incident_triage(
        request: CreateIncidentRequest,
    ) -> IncidentStatusResponse:
        if app.state.graph is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Incident graph is not initialized",
            )

        config = _config(request.incident_id)
        snapshot = app.state.graph.get_state(config)
        if snapshot.values:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Incident {request.incident_id} already exists",
            )

        try:
            app.state.graph.invoke(
                {
                    "incident_id": request.incident_id,
                    "drift_report": request.drift_report,
                },
                config=config,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to run incident triage: {type(exc).__name__}",
            ) from exc

        final_snapshot = app.state.graph.get_state(config)
        return _response_from_snapshot(
            request.incident_id,
            final_snapshot,
        )

    @app.get(
        "/api/v1/incidents/{incident_id}",
        response_model=IncidentStatusResponse,
    )
    def get_incident(incident_id: str) -> IncidentStatusResponse:
        try:
            validate_incident_id(incident_id)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc
        if app.state.graph is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Incident graph is not initialized",
            )

        snapshot = app.state.graph.get_state(_config(incident_id))
        if not snapshot.values:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Incident {incident_id} not found",
            )
        return _response_from_snapshot(incident_id, snapshot)

    @app.post(
        "/api/v1/incidents/{incident_id}/decision",
        response_model=IncidentStatusResponse,
    )
    def submit_human_decision(
        incident_id: str,
        request: HumanDecisionRequest,
    ) -> IncidentStatusResponse:
        try:
            validate_incident_id(incident_id)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc
        if app.state.graph is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Incident graph is not initialized",
            )

        config = _config(incident_id)
        snapshot = app.state.graph.get_state(config)
        if not snapshot.values:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Incident {incident_id} not found",
            )
        if "apply_approved_action" not in snapshot.next:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Incident {incident_id} is not awaiting approval",
            )
        if snapshot.values.get("human_decision") in {"APPROVED", "REJECTED"}:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Incident {incident_id} already has a decision",
            )

        app.state.graph.update_state(
            config,
            {
                "human_decision": request.decision,
                "human_notes": request.reviewer_notes,
            },
        )
        app.state.graph.invoke(None, config=config)
        final_snapshot = app.state.graph.get_state(config)
        return _response_from_snapshot(incident_id, final_snapshot)

    return app


app = create_app()
