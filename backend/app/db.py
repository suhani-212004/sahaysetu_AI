import logging

from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from app.config import settings

logger = logging.getLogger("collegeflow.db")


def normalize_database_url(url: str) -> str:
    """Rewrite postgres:// and postgresql:// URLs to use psycopg v3 driver."""
    if url.startswith("postgres://"):
        logger.info("Normalized DATABASE_URL scheme from postgres:// to postgresql+psycopg://")
        return "postgresql+psycopg://" + url[len("postgres://"):]
    if url.startswith("postgresql://"):
        logger.info("Normalized DATABASE_URL scheme from postgresql:// to postgresql+psycopg://")
        return "postgresql+psycopg://" + url[len("postgresql://"):]
    return url


_db_url = normalize_database_url(settings.DATABASE_URL)
_is_sqlite = _db_url.startswith("sqlite")

if _is_sqlite:
    engine = create_engine(_db_url, connect_args={"check_same_thread": False})

    @event.listens_for(engine, "connect")
    def _enable_sqlite_foreign_keys(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()
else:
    engine = create_engine(
        _db_url,
        pool_pre_ping=True,
        pool_recycle=300,
    )

SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


def init_db() -> None:
    # Import models so their tables are registered before create_all.
    from app import models  # noqa: F401

    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
