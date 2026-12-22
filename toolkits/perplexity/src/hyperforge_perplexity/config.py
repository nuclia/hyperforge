from typing import ClassVar, Literal

from hyperforge.driver import DriverConfig, EncryptedPayload
from pydantic.config import ConfigDict


class PerplexityInnerConfig(EncryptedPayload):
    encrypted_fields: ClassVar[list[str]] = ["key"]
    key: str


class PerplexityDriverConfig(DriverConfig[PerplexityInnerConfig]):
    model_config = ConfigDict(title="Perplexity")
    provider: Literal["perplexity"]
    config: PerplexityInnerConfig
