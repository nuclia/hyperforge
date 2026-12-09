from typing import ClassVar, Literal, Optional

from hyperforge.driver import DriverConfig, EncryptedPayload
from pydantic.config import ConfigDict


class GoogleInnerConfig(EncryptedPayload):
    encrypted_fields: ClassVar[list[str]] = ["api_key", "credentials"]

    api_key: Optional[str] = None
    credentials: Optional[str] = None
    vertexai: bool = False
    project: Optional[str] = None
    location: Optional[str] = None


class GoogleDriverConfig(DriverConfig[GoogleInnerConfig]):
    model_config = ConfigDict(title="Google Gemini")
    provider: Literal["google"] = "google"
    config: GoogleInnerConfig


__all__ = [
    "GoogleDriverConfig",
    "GoogleInnerConfig",
]
