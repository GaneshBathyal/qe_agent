"""
Central settings module using pydantic-settings.
All configuration is sourced from environment variables / .env file.
"""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── LLM ──────────────────────────────────────────────────────────────────
    llm_provider: str = "anthropic"
    anthropic_api_key: str = ""
    openai_api_key: str = ""
    llm_model: str = "claude-sonnet-4-6"
    llm_temperature: float = 0.2
    llm_max_tokens: int = 4096

    # ── PostgreSQL ────────────────────────────────────────────────────────────
    database_url: str = "postgresql+asyncpg://qe_user:qe_pass@localhost:5432/qe_agent"
    sync_database_url: str = "postgresql://qe_user:qe_pass@localhost:5432/qe_agent"

    # ── Milvus ────────────────────────────────────────────────────────────────
    milvus_host: str = "localhost"
    milvus_port: int = 19530
    milvus_collection_test_patterns: str = "test_patterns"
    milvus_collection_defects: str = "historical_defects"

    # ── Jira ──────────────────────────────────────────────────────────────────
    jira_server: str = "https://yourorg.atlassian.net"
    jira_user: str = ""
    jira_api_token: str = ""
    jira_project_key: str = "QA"

    # ── Confluence ────────────────────────────────────────────────────────────
    confluence_server: str = "https://yourorg.atlassian.net"
    confluence_user: str = ""
    confluence_api_token: str = ""
    confluence_space: str = "ENG"

    # ── Git / GitHub ─────────────────────────────────────────────────────────
    git_repo_path: str = "/tmp/repo"
    github_token: str = ""
    github_repo: str = "org/repo"

    # ── CI/CD ─────────────────────────────────────────────────────────────────
    ci_provider: str = "github_actions"
    github_actions_url: str = "https://api.github.com"
    jenkins_url: str = "http://localhost:8080"
    jenkins_user: str = ""
    jenkins_token: str = ""

    # ── QE Agent ──────────────────────────────────────────────────────────────
    max_dialogue_turns: int = 10
    webhook_secret: str = "changeme"
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()
