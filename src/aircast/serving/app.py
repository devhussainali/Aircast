"""FastAPI application. Run with ``aircast serve`` (or uvicorn's ``--factory`` mode).

Interactive docs (OpenAPI) are served at ``/docs`` once the API is running.
"""

from __future__ import annotations

import secrets
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, Header, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse

from aircast import __version__
from aircast.config import (
    Settings,
    get_settings,
    load_data_config,
    load_feature_config,
    load_registry_config,
)
from aircast.logging_utils import configure_logging, get_logger
from aircast.serving.prediction_store import PredictionStore
from aircast.serving.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    ModelInfoResponse,
    ModelRef,
    PredictRequest,
    PredictResponse,
)
from aircast.serving.service import InvalidRequestError, ModelService, ServiceUnavailableError

log = get_logger("aircast.api")


def build_service(settings: Settings) -> ModelService:
    return ModelService(
        settings,
        load_data_config(settings=settings),
        load_feature_config(settings=settings),
        load_registry_config(settings=settings),
    )


def create_app(
    settings: Settings | None = None,
    service: ModelService | None = None,
    store: PredictionStore | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    service = service or build_service(settings)
    store = store or PredictionStore(settings.db_url)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if not service.ready:
            service.load()  # failure is reported by /health (503), not a crash loop
        yield

    app = FastAPI(
        title="AirCast PM2.5 Forecast API",
        version=__version__,
        description="24-hour-ahead PM2.5 forecasts for 12 Beijing monitoring stations. "
        "Educational project: not an official air-quality advisory.",
        lifespan=lifespan,
    )
    app.state.service, app.state.store, app.state.settings = service, store, settings

    @app.middleware("http")
    async def request_context(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = request_id
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            log.exception("unhandled error", extra={"request_id": request_id})
            response = JSONResponse(
                {"detail": "internal server error", "request_id": request_id}, status_code=500
            )
        latency = (time.perf_counter() - start) * 1000
        response.headers["X-Request-ID"] = request_id
        log.info(
            "%s %s -> %d (%.1f ms)", request.method, request.url.path, response.status_code,
            latency, extra={"request_id": request_id, "status": response.status_code,
                            "latency_ms": round(latency, 1)},
        )  # fmt: skip
        return response

    def _forecast(req: PredictRequest, request: Request) -> PredictResponse:
        start = time.perf_counter()
        try:
            result = service.predict(req)
        except ServiceUnavailableError as exc:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc
        except InvalidRequestError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, exc.errors) from exc
        assert service.info is not None
        response = PredictResponse(
            prediction_id=str(uuid.uuid4()),
            station=req.station,
            issued_at=result.issued_at,
            target_time=result.target_time,
            pm25_forecast=round(result.value, 2),
            aqi_category=result.aqi_category,
            high_pollution_alert=result.alert,
            event_threshold=service.fcfg.event_threshold,
            model=ModelRef(
                name=service.rcfg.registered_model_name,
                version=service.info.version,
                alias=service.rcfg.aliases.champion,
            ),
        )
        store.log_prediction(
            {
                "prediction_id": response.prediction_id,
                "station": response.station,
                "issued_at": response.issued_at,
                "target_time": response.target_time,
                "pm25_forecast": result.value,
                "aqi_category": response.aqi_category,
                "high_pollution_alert": response.high_pollution_alert,
                "model_name": response.model.name,
                "model_version": response.model.version,
                "request_id": getattr(request.state, "request_id", None),
                "latency_ms": (time.perf_counter() - start) * 1000,
                "source": request.headers.get("X-AirCast-Source", "api"),
            },
            result.features,
        )
        return response

    @app.get("/health", response_model=HealthResponse, tags=["ops"])
    def health(response: Response) -> HealthResponse:
        service.maybe_refresh()
        db_ok = store.ping()
        loaded = service.info.version if service.info else None
        champion = service.registry_champion_version()
        if not service.ready:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
            return HealthResponse(status="unavailable", model_loaded=False, database_ok=db_ok,
                                  registry_champion_version=champion,
                                  detail=service.load_error)  # fmt: skip
        problems = []
        if champion != loaded:
            problems.append(f"registry champion is {champion}, serving {loaded} (refresh pending)")
        if not db_ok:
            problems.append("prediction database unreachable")
        return HealthResponse(
            status="degraded" if problems else "ok",
            model_loaded=True,
            model_version=loaded,
            registry_champion_version=champion,
            database_ok=db_ok,
            detail="; ".join(problems) or None,
        )

    @app.get("/model-info", response_model=ModelInfoResponse, tags=["model"])
    def model_info() -> ModelInfoResponse:
        info = service.info
        if info is None or service.loaded_at is None:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, service.load_error)
        meta = info.metadata

        def _floats(d: dict[str, object] | None) -> dict[str, float]:
            return {k: float(v) for k, v in (d or {}).items() if isinstance(v, int | float)}

        return ModelInfoResponse(
            name=service.rcfg.registered_model_name,
            version=info.version,
            alias=service.rcfg.aliases.champion,
            model_family=str(meta.get("model_name")),
            run_id=info.run_id,
            loaded_at=service.loaded_at,
            train_window=list(meta.get("train_window", [])),
            eval_window=meta.get("eval_window"),
            horizon_hours=int(meta["horizon_hours"]),
            event_threshold=float(meta["event_threshold"]),
            stations=list(meta.get("stations", [])),
            n_features=len(meta["feature_columns"]),
            feature_columns=list(meta["feature_columns"]),
            validation_metrics=_floats(meta.get("validation_metrics")),
            test_metrics=_floats(meta.get("test_metrics")),
            tags=info.tags,
            min_history_hours=service.min_history_hours,
        )

    @app.post("/predict", response_model=PredictResponse, tags=["model"])
    def predict(req: PredictRequest, request: Request) -> PredictResponse:
        return _forecast(req, request)

    @app.post("/predict/batch", response_model=BatchPredictResponse, tags=["model"])
    def predict_batch(req: BatchPredictRequest, request: Request) -> BatchPredictResponse:
        return BatchPredictResponse(predictions=[_forecast(item, request) for item in req.items])

    @app.post("/admin/reload", tags=["ops"])
    def reload(
        x_admin_token: Annotated[str | None, Header()] = None,
    ) -> dict[str, str | None]:
        expected = settings.admin_token
        if expected is None:
            raise HTTPException(
                status.HTTP_403_FORBIDDEN, "reload disabled (no AIRCAST_ADMIN_TOKEN)"
            )
        if x_admin_token is None or not secrets.compare_digest(
            x_admin_token, expected.get_secret_value()
        ):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid admin token")
        if not service.load():
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, service.load_error)
        return {
            "status": "reloaded",
            "model_version": service.info.version if service.info else None,
        }

    return app


def create_app_from_env() -> FastAPI:
    """Factory for uvicorn: ``uvicorn aircast.serving.app:create_app_from_env --factory``.

    Building the app inside a factory (instead of at import time) means importing this module
    never touches MLflow or the database, which keeps tests and tooling side-effect free.
    """
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    return create_app(settings)
