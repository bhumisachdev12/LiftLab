import os
from pathlib import Path
from typing import Callable, Generator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings, get_settings
from app.db.base import Base
from app.db.session import create_db_engine, get_db
from app.main import create_app
from app.services.session_service import create_workspace_session


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    db_path = tmp_path / "test_liftlab.db"
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    return Settings(
        database_url=f"sqlite:///{db_path}",
        upload_dir=upload_dir,
        max_upload_mb=1,
        max_model_artifact_mb=1,
        groq_api_key="gsk_super_secret_test_key_never_expose",
        worker_retry_base_seconds=0,
    )


@pytest.fixture()
def db_session_factory(test_settings: Settings) -> sessionmaker:
    engine = create_db_engine(test_settings.database_url)
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    try:
        yield TestingSessionLocal
    finally:
        engine.dispose()


@pytest.fixture()
def db_session(db_session_factory: sessionmaker) -> Generator[Session, None, None]:
    session = db_session_factory()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture()
def client(
    test_settings: Settings, db_session_factory: sessionmaker
) -> Generator[TestClient, None, None]:
    app = create_app()

    def override_get_db() -> Generator[Session, None, None]:
        db = db_session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_settings] = lambda: test_settings

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def session_headers(
    test_settings: Settings, db_session_factory: sessionmaker
) -> Callable[[str], dict[str, str]]:
    """Mint real DB-backed signed workspace session headers without bypassing auth."""
    cache: dict[str, dict[str, str]] = {}

    def _headers(session_id: str) -> dict[str, str]:
        if session_id not in cache:
            with db_session_factory() as db:
                _, token, _ = create_workspace_session(
                    db=db, settings=test_settings, session_id=session_id
                )
            cache[session_id] = {"X-LiftLab-Session": token}
        return cache[session_id]

    return _headers
