from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings


def normalize_sqlalchemy_database_url(url: str) -> str:
    raw = url.strip()
    if raw.startswith("postgres://"):
        return "postgresql+psycopg://" + raw[len("postgres://") :]
    if raw.startswith("postgresql://") and not raw.startswith("postgresql+"):
        return "postgresql+psycopg://" + raw[len("postgresql://") :]
    return raw


def create_db_engine(database_url: str | None = None) -> Engine:
    url = normalize_sqlalchemy_database_url(database_url or get_settings().database_url)
    connect_args = {}
    if url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
    elif url.startswith("postgresql+psycopg"):
        # Poolers in transaction mode (Neon "-pooler" hosts) and server-side prepares do not mix
        connect_args["prepare_threshold"] = None
    return create_engine(
        url,
        pool_pre_ping=True,
        connect_args=connect_args,
    )


engine = create_db_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
