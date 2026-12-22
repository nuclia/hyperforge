from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    debug: bool = False
    log_level: str = "ERROR"
    http_host: str = "0.0.0.0"
    http_port: int = 8080

    memory_apikey_nucliadb: Optional[str] = None
    memory_reader_nucliadb: str = "reader.nucliadb.svc.cluster.local:8080"
    memory_writer_nucliadb: str = "writer.nucliadb.svc.cluster.local:8080"
    memory_search_nucliadb: str = "search.nucliadb.svc.cluster.local:8080"
    internal_nucliadb_url: Optional[str] = None
    postgresql_dsn: Optional[str] = None
    allow_private_network_endpoints: bool = False

    idp_regional_grpc: str = "idp-grpc.idp-regional.svc.cluster.local:9090"
    dummy_idp: bool = False

    sentry_url: Optional[str] = None
    running_environment: str = "stage"
    zone: str = "stashify"
    grpc_port: int = 8030

    valkey_url: str = "redis://arag-valkey-cluster"
    valkey_cluster_mode: bool = False
    answers_subject: str = (
        "arag.{account}.{agent_id}.{config_id}.{session}.{question}.answer"
    )
    oauth_subject: str = (
        "arag.{account}.{agent_id}.{config_id}.{session}.{question}.oauth.{oauth_uuid}"
    )
    activate_subject: str = "arag.activate"
    pubsub_keepalive_seconds: float = 20
    pubsub_stream_ttl_seconds: int = 300

    load_modules: list[str] = []

    # Hydra settings for MCP Oauth
    hydra_public_url: str = "https://oauth.progress.cloud"
    hydra_scopes_supported: list[str] = ["offline_access", "openid"]
    mcp_force_https_metadata: bool = True
    auth_success_logo_url: Optional[str] = None
    mcp_max_request_bytes: int = Field(default=1024 * 1024, ge=1)
    mcp_max_response_bytes: int = Field(default=4 * 1024 * 1024, ge=1)
    mcp_max_servers: int = Field(default=100, ge=1)
    mcp_max_sessions_per_server: int = Field(default=100, ge=1)
    mcp_session_idle_ttl_seconds: int = Field(default=1800, ge=1)
    mcp_startup_timeout_seconds: int = Field(default=30, ge=1)
