import logging
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

logger = logging.getLogger("collegeflow.config")

# Load .env file if it exists
try:
    from dotenv import load_dotenv

    env_path = Path(__file__).resolve().parent.parent / ".env"
    if env_path.exists():
        load_dotenv(env_path)
except ImportError:
    pass  # python-dotenv not installed, use system env vars only

REPO_ROOT = Path(__file__).resolve().parents[2]


def _parse_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_list(name: str, default: list[str]) -> list[str]:
    raw = os.getenv(name)
    if not raw or not raw.strip():
        return default
    return [item.strip() for item in raw.split(",") if item.strip()]


class Settings(BaseModel):
    """Typed, validated runtime configuration overridable via environment variables."""

    model_config = ConfigDict(validate_assignment=True, arbitrary_types_allowed=True)

    APP_ENV: Literal["development", "test", "production"] = "development"
    DATABASE_URL: str = "sqlite:///./collegeflow.db"
    EVAL_DATASET_PATH: Path = REPO_ROOT / "data" / "eval_dataset" / "student_emails.jsonl"
    FRONTEND_DIST: Path = REPO_ROOT / "frontend" / "out"
    CORS_ORIGINS: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"]
    )

    # --- Admin Authentication (fail-closed) --------------------------------
    ADMIN_USERNAME: str = "admin"
    ADMIN_PASSWORD: str = ""
    AUTH_SECRET: str = ""
    AUTH_TOKEN_TTL_SECONDS: int = Field(default=28800, ge=60, le=604800)

    # --- Rate limiting -----------------------------------------------------
    RATE_LIMIT_SYNC_PER_MIN: int = Field(default=10, ge=1, le=600)
    RATE_LIMIT_LOGIN_PER_MIN: int = Field(default=10, ge=1, le=600)
    TRUST_PROXY_HEADERS: bool = False

    # --- LLM (Groq — openai/gpt-oss-120b) ----------------------------------
    LLM_PROVIDER: Literal["stub", "groq"] = "stub"
    GROQ_MODEL: str = "openai/gpt-oss-120b"
    LLM_TIMEOUT_SECONDS: float = Field(default=30.0, gt=0.5, le=300.0)
    COST_PER_MTOK_INPUT: float = Field(default=0.0, ge=0.0)
    COST_PER_MTOK_OUTPUT: float = Field(default=0.0, ge=0.0)

    # --- Agent (ReAct drafting engine) -------------------------------------
    AGENT_ENABLED: bool = False
    GROQ_AGENT_MODEL: str = "openai/gpt-oss-120b"
    AGENT_TIMEOUT_SECONDS: float = Field(default=45.0, gt=1.0, le=300.0)

    # --- Gmail integration -------------------------------------------------
    GMAIL_ENABLED: bool = False
    GMAIL_CREDENTIALS_FILE: str = "credentials.json"
    GMAIL_TOKEN_FILE: str = "token.json"

    # --- RAG / Qdrant ------------------------------------------------------
    RAG_SCORE_THRESHOLD: float | None = Field(default=None, ge=-1, le=1)
    RAG_PROVIDER: Literal["stub", "qdrant"] = "stub"
    POLICY_DOCS_DIR: Path = REPO_ROOT / "data" / "policy_docs"
    QDRANT_URL: str = ""
    QDRANT_API_KEY: str = ""

    @model_validator(mode="after")
    def validate_production_security(self) -> "Settings":
        if self.APP_ENV == "production":
            if not self.ADMIN_PASSWORD or len(self.ADMIN_PASSWORD) < 12:
                raise ValueError(
                    "In production (APP_ENV=production), ADMIN_PASSWORD must be set and at least 12 characters long."
                )
            if not self.AUTH_SECRET or len(self.AUTH_SECRET) < 32:
                raise ValueError(
                    "In production (APP_ENV=production), AUTH_SECRET must be set and at least 32 characters long."
                )
            if any(origin == "*" for origin in self.CORS_ORIGINS):
                raise ValueError(
                    "In production (APP_ENV=production), CORS_ORIGINS cannot contain wildcard '*'."
                )
            if any("localhost" in o or "127.0.0.1" in o for o in self.CORS_ORIGINS):
                logger.warning(
                    "CORS_ORIGINS still contains localhost/127.0.0.1 in production; set CORS_ORIGINS to your deployed origin."
                )
        return self


def load_settings() -> Settings:
    raw_env = os.getenv("APP_ENV", "").strip().lower()
    if raw_env:
        app_env = raw_env
    elif os.getenv("RENDER") or os.getenv("RENDER_SERVICE_ID"):
        # Fail closed on Render even if APP_ENV was omitted from the dashboard.
        app_env = "production"
    else:
        app_env = "development"
    if app_env not in ("development", "test", "production"):
        raise ValueError(
            f"Invalid APP_ENV {app_env!r}; expected one of: development, test, production."
        )

    llm_provider = os.getenv("LLM_PROVIDER", "stub").strip().lower()
    rag_provider = os.getenv("RAG_PROVIDER", "stub").strip().lower()

    return Settings(
        APP_ENV=app_env,  # type: ignore[arg-type]
        DATABASE_URL=os.getenv("DATABASE_URL", "sqlite:///./collegeflow.db"),
        EVAL_DATASET_PATH=Path(
            os.getenv("EVAL_DATASET_PATH", REPO_ROOT / "data" / "eval_dataset" / "student_emails.jsonl")
        ),
        FRONTEND_DIST=Path(os.getenv("FRONTEND_DIST", REPO_ROOT / "frontend" / "out")),
        CORS_ORIGINS=_parse_list(
            "CORS_ORIGINS", ["http://localhost:3000", "http://127.0.0.1:3000"]
        ),
        ADMIN_USERNAME=os.getenv("ADMIN_USERNAME", "admin").strip() or "admin",
        ADMIN_PASSWORD=os.getenv("ADMIN_PASSWORD", ""),
        AUTH_SECRET=os.getenv("AUTH_SECRET", ""),
        AUTH_TOKEN_TTL_SECONDS=int(os.getenv("AUTH_TOKEN_TTL_SECONDS", "28800")),
        RATE_LIMIT_SYNC_PER_MIN=int(os.getenv("RATE_LIMIT_SYNC_PER_MIN", "10")),
        RATE_LIMIT_LOGIN_PER_MIN=int(os.getenv("RATE_LIMIT_LOGIN_PER_MIN", "10")),
        TRUST_PROXY_HEADERS=_parse_bool("TRUST_PROXY_HEADERS", False),
        LLM_PROVIDER=llm_provider,  # type: ignore[arg-type]
        GROQ_MODEL=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip(),
        LLM_TIMEOUT_SECONDS=float(os.getenv("LLM_TIMEOUT_SECONDS", "30")),
        COST_PER_MTOK_INPUT=float(os.getenv("COST_PER_MTOK_INPUT", "0.0")),
        COST_PER_MTOK_OUTPUT=float(os.getenv("COST_PER_MTOK_OUTPUT", "0.0")),
        AGENT_ENABLED=_parse_bool("AGENT_ENABLED", False),
        GROQ_AGENT_MODEL=os.getenv("GROQ_AGENT_MODEL", "openai/gpt-oss-120b").strip(),
        AGENT_TIMEOUT_SECONDS=float(os.getenv("AGENT_TIMEOUT_SECONDS", "45")),
        GMAIL_ENABLED=_parse_bool("GMAIL_ENABLED", False),
        GMAIL_CREDENTIALS_FILE=os.getenv("GMAIL_CREDENTIALS_FILE", "credentials.json"),
        GMAIL_TOKEN_FILE=os.getenv("GMAIL_TOKEN_FILE", "token.json"),
        RAG_SCORE_THRESHOLD=os.getenv("RAG_SCORE_THRESHOLD", "").strip() or None,
        RAG_PROVIDER=rag_provider,  # type: ignore[arg-type]
        POLICY_DOCS_DIR=Path(os.getenv("POLICY_DOCS_DIR", REPO_ROOT / "data" / "policy_docs")),
        QDRANT_URL=os.getenv("QDRANT_URL", ""),
        QDRANT_API_KEY=os.getenv("QDRANT_API_KEY", ""),
    )


settings = load_settings()
