from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.analyst import router as analyst_router
from app.api.datasets import router as datasets_router
from app.api.experiments import router as experiments_router
from app.api.health import router as health_router
from app.api.jobs import router as jobs_router
from app.api.ml import router as ml_router
from app.api.sessions import router as sessions_router
from app.config import get_settings
from app.core.errors import register_exception_handlers


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    if not get_settings().embedded_worker:
        yield
        return
    from app.worker import embedded_worker

    with embedded_worker():
        yield


def create_app() -> FastAPI:
    settings = get_settings()
    settings.upload_dir.mkdir(parents=True, exist_ok=True)

    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        lifespan=lifespan,
        description="LiftLab — AI-Powered Experimentation & Decision Intelligence Platform",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_exception_handlers(app)

    app.include_router(health_router)
    app.include_router(sessions_router)
    app.include_router(datasets_router)
    app.include_router(jobs_router)
    app.include_router(ml_router)
    app.include_router(experiments_router)
    app.include_router(analyst_router)

    return app


app = create_app()
