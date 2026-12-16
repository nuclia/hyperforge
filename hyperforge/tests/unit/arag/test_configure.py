from unittest.mock import Mock, patch

from hyperforge.configure import (
    ToolkitRegistry,
    create_toolkit_schema,
    enabled_driver,
    enabled_toolkit,
)


def test_create_toolkit_schema():
    registry = ToolkitRegistry(
        id="test_toolkit",
        title="Test toolkit",
        description="Toolkit used in tests",
        config_schema=Mock(model_json_schema=Mock(return_value={"type": "object"})),
    )

    schema = create_toolkit_schema(registry)

    assert schema == {
        "id": "test_toolkit",
        "title": "Test toolkit",
        "description": "Toolkit used in tests",
        "config_schema": {"type": "object"},
    }


def test_enabled_toolkit():
    tk = Mock(id="test_toolkit")
    with patch("hyperforge.configure.has_feature") as mock_has_feature:
        for env_check, account_check, enabled in (
            (True, True, True),
            (True, False, False),
            (False, True, True),
            (False, False, True),
        ):
            mock_has_feature.side_effect = [env_check, account_check]
            assert enabled_toolkit(tk, "env", "account_md5") == enabled


def test_enabled_driver():
    driver = Mock(id="test_driver")
    with patch("hyperforge.configure.has_feature") as mock_has_feature:
        for env_check, account_check, enabled in (
            (True, True, True),
            (True, False, False),
            (False, True, True),
            (False, False, True),
        ):
            mock_has_feature.side_effect = [env_check, account_check]
            assert enabled_driver(driver, "env", "account_md5") == enabled
