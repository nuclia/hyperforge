"""
UI API router for the standalone Hyperforge deployment.

Provides endpoints consumed exclusively by the built-in frontend:
  GET  /api/v2/ui/schema   — all registered driver/toolkit/skill schemas
  GET  /api/v2/ui/config   — current in-memory agent config (full JSON)
  PUT  /api/v2/ui/config   — replace config, persist to AGENTS_CONFIG file
  GET  /api/v2/ui/models   — list of known model IDs for model_select widget
"""

from __future__ import annotations

import json
import logging
from typing import Any

import yaml
from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

from hyperforge.api.request import Request
from hyperforge.standalone.agent import StaticAgentManager
from hyperforge.standalone.config import StandaloneConfig

logger = logging.getLogger(__name__)

router = APIRouter()


def _merge_defs(target: dict[str, Any], source: dict[str, Any]) -> None:
    """Merge `source["$defs"]` into target without overwriting existing keys."""
    defs = source.get("$defs") or {}
    for name, schema in defs.items():
        target.setdefault(name, schema)


@router.get("/api/v2/ui/schema", response_class=JSONResponse)
async def get_schema() -> dict[str, Any]:
    """Return all registered driver, toolkit, and skill schemas plus a merged $defs map."""
    from hyperforge.configure import (
        get_driver_agent_schemas,
        get_registered_skills,
        get_toolkit_schemas,
    )

    drivers = get_driver_agent_schemas()
    toolkits = get_toolkit_schemas()
    skills = [skill.model_dump(mode="json") for skill in get_registered_skills()]

    merged_defs: dict[str, Any] = {}
    for driver_schema in drivers.values():
        cfg = driver_schema.get("config_schema") or {}
        _merge_defs(merged_defs, cfg)

    for toolkit_schema in toolkits.values():
        cfg = toolkit_schema.get("config_schema") or {}
        _merge_defs(merged_defs, cfg)

    return {
        "drivers": drivers,
        "toolkits": toolkits,
        "skills": skills,
        "$defs": merged_defs,
    }


@router.get("/api/v2/ui/config", response_class=JSONResponse)
async def get_config(request: Request) -> dict[str, Any]:
    """Return the current in-memory config as a JSON-serialisable dict."""
    agent_manager = request.app.agent_manager
    if not isinstance(agent_manager, StaticAgentManager):
        raise HTTPException(
            status_code=501, detail="Standalone StaticAgentManager is required"
        )
    return {
        agent_id: agent_cfg.model_dump(mode="json")
        for agent_id, agent_cfg in agent_manager._config.items()
    }


@router.put("/api/v2/ui/config", response_class=JSONResponse)
async def put_config(request: Request) -> dict[str, Any]:
    """Replace the in-memory config and persist it to the config file on disk."""
    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc

    try:
        new_config = StandaloneConfig.validate_python(body)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    settings = request.app._standalone_settings
    if settings is None:
        raise HTTPException(
            status_code=501, detail="Standalone settings are not configured"
        )
    config_path = settings.agents_config
    try:
        serialised = {
            agent_id: agent_cfg.model_dump(mode="json")
            for agent_id, agent_cfg in new_config.items()
        }
        if config_path.suffix in (".yaml", ".yml"):
            config_path.write_text(yaml.dump(serialised, allow_unicode=True))
        else:
            config_path.write_text(json.dumps(serialised, indent=2, ensure_ascii=False))
        logger.info("Config persisted to %s", config_path)
    except Exception as exc:
        logger.warning("Could not persist config to %s: %s", config_path, exc)
        raise HTTPException(
            status_code=500, detail="Could not persist agent config"
        ) from exc

    agent_manager = request.app.agent_manager
    if not isinstance(agent_manager, StaticAgentManager):
        raise HTTPException(
            status_code=501, detail="Standalone StaticAgentManager is required"
        )
    current_config = request.app._agents_cfg
    changed_agents = {
        agent_id
        for agent_id in current_config.keys() | new_config.keys()
        if current_config.get(agent_id) != new_config.get(agent_id)
    }
    current_config.clear()
    current_config.update(new_config)
    agent_manager._config = current_config
    if request.app.mcp_server_pool is not None:
        await request.app.mcp_server_pool.remove_agents(changed_agents)
    await agent_manager.sync_procedural_from_config()

    return {"status": "ok", "agents": list(new_config.keys())}


_BASELINE_MODELS: list[str] = [
    "chatgpt-azure-4o-mini",
    "chatgpt-azure-4o",
    "chatgpt4o",
    "chatgpt-4.1",
    "chatgpt-5",
    "chatgpt-o3-mini",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-3-flash-preview",
    "claude-4-5-haiku",
    "claude-4-5-sonnet",
    "gcp-claude-4-5-haiku",
    "gcp-claude-4-5-sonnet",
]


def _collect_model_defaults() -> list[str]:
    """Walk all driver and toolkit config schemas and harvest model field defaults."""
    from hyperforge.configure import (
        get_driver_agent_schemas,
        get_toolkit_schemas,
    )
    from hyperforge.llm_config import llm_defaults

    seen: set[str] = set(_BASELINE_MODELS)
    for model_id in (
        llm_defaults.default,
        llm_defaults.smart,
        llm_defaults.fast,
        llm_defaults.reasoning,
    ):
        if model_id:
            seen.add(model_id)

    all_schemas = [
        *get_driver_agent_schemas().values(),
        *get_toolkit_schemas().values(),
    ]

    for schema_entry in all_schemas:
        config_schema = schema_entry.get("config_schema", {})
        for _field_name, field_schema in config_schema.get("properties", {}).items():
            if field_schema.get("widget") == "model_select":
                default = field_schema.get("default")
                if isinstance(default, str) and default:
                    seen.add(default)

    result = list(_BASELINE_MODELS)
    for m in sorted(seen - set(_BASELINE_MODELS)):
        result.append(m)
    return result


@router.get("/api/v2/ui/models", response_class=JSONResponse)
async def get_models() -> list[str]:
    """Return a sorted list of known model IDs for the model_select widget."""
    return _collect_model_defaults()
