import pytest
from hyperforge_nucliadb.ask.config import AskAgentConfig
from pydantic import ConfigDict

from hyperforge.agent import Agent, AgentConfig


class StubAgent(Agent):
    def __init__(self, config: AgentConfig):
        self.config = config


class CustomTitledAgentConfig(AgentConfig):
    model_config = ConfigDict(title="Custom Step")
    module: str = "custom_step"


@pytest.mark.parametrize(
    "config, description, expected",
    [
        (AskAgentConfig(), "Choose parameters", "Knowledge Box Ask: Choose parameters"),
        (CustomTitledAgentConfig(), "Run action", "Custom Step: Run action"),
    ],
)
def test_step_title_uses_schema_title(config, description, expected):
    assert StubAgent(config).step_title(description) == expected


def test_step_title_falls_back_to_instance_title():
    config = AgentConfig(module="stub", title="my-custom-bot")
    assert StubAgent(config).step_title("Do something") == "my-custom-bot: Do something"


def test_step_title_default_instance_title():
    assert (
        StubAgent(AgentConfig(module="stub")).step_title("Do something")
        == "agent: Do something"
    )


def test_step_title_schema_title_not_overridden_by_instance_title():
    config = AskAgentConfig(title="user-custom-title")
    assert (
        StubAgent(config).step_title("Choose parameters")
        == "Knowledge Box Ask: Choose parameters"
    )
