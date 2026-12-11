from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

import yaml
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

if TYPE_CHECKING:
    from .tools import HarnessTool

_SKILL_NAME_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_FRONTMATTER_RE = re.compile(
    r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL
)
_RESOURCE_DIRS = ("references", "assets")
MAX_SKILL_NAME_LENGTH = 64
MAX_DESCRIPTION_LENGTH = 1024
MAX_COMPATIBILITY_LENGTH = 500


def slugify_skill_name(raw: str) -> str:
    """Convert an arbitrary string into a valid Agent Skills spec `name` slug."""
    cleaned = re.sub(r"[^a-z0-9]+", "-", raw.lower()).strip("-")
    cleaned = re.sub(r"-{2,}", "-", cleaned)
    if not cleaned:
        return "skill"
    return cleaned[:MAX_SKILL_NAME_LENGTH].rstrip("-") or "skill"


def _normalize_resource_path(raw: str) -> str:
    cleaned = raw.strip().replace("\\", "/")
    if not cleaned or cleaned.startswith("/"):
        raise ValueError(f"Skill resource path must be relative: {raw!r}")
    posix = PurePosixPath(cleaned)
    if any(part in {"", ".", ".."} for part in posix.parts):
        raise ValueError(f"Invalid skill resource path: {raw!r}")
    return str(posix)


class AgentSkill(BaseModel):
    """Portable Agent Skill following the open Agent Skills (`SKILL.md`) specification.

    See https://agentskills.io/specification for the standard format:
    - Required frontmatter: `name` (1-64 char lowercase slug), `description` (1-1024 chars)
    - Optional frontmatter: `license`, `compatibility`, `metadata`, `allowed-tools`
    - Markdown body: `instructions`
    - Optional bundled `references/` and `assets/` files loaded on demand via `resources`
    """

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    name: str = Field(min_length=1, max_length=MAX_SKILL_NAME_LENGTH)
    description: str = Field(min_length=1, max_length=MAX_DESCRIPTION_LENGTH)
    instructions: str = ""
    license: str | None = None
    compatibility: str | None = Field(default=None, max_length=MAX_COMPATIBILITY_LENGTH)
    metadata: dict[str, str] = Field(default_factory=dict)
    allowed_tools: tuple[str, ...] = Field(
        default=(),
        validation_alias=AliasChoices("allowed_tools", "allowed-tools"),
        serialization_alias="allowed-tools",
    )
    resources: dict[str, str] = Field(default_factory=dict)
    code_examples: tuple[str, ...] = ()
    preload: bool = False

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        if not _SKILL_NAME_RE.fullmatch(value):
            raise ValueError(
                f"Skill name {value!r} must be 1-{MAX_SKILL_NAME_LENGTH} lowercase "
                "alphanumeric characters and single hyphens (no leading/trailing/consecutive hyphens)"
            )
        return value

    @field_validator("description")
    @classmethod
    def validate_nonblank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Skill fields must not be blank")
        return value

    @field_validator("license", "compatibility")
    @classmethod
    def validate_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    @field_validator("metadata", mode="before")
    @classmethod
    def validate_metadata(cls, value: Any) -> dict[str, str]:
        if value is None:
            return {}
        if not isinstance(value, Mapping):
            raise ValueError("Skill metadata must be a key-value mapping")
        return {str(k): str(v) for k, v in value.items()}

    @field_validator("allowed_tools", mode="before")
    @classmethod
    def validate_allowed_tools(cls, value: Any) -> tuple[str, ...]:
        if value is None or value == "":
            return ()
        raw_items: Sequence[Any]
        if isinstance(value, str):
            raw_items = value.split()
        elif isinstance(value, (list, tuple, set)):
            raw_items = list(value)
        else:
            raise ValueError(
                "allowed_tools must be a space-separated string or sequence of tool names"
            )
        cleaned: list[str] = []
        for item in raw_items:
            text = str(item).strip()
            if not text:
                raise ValueError("allowed_tools entries must not be blank")
            if text not in cleaned:
                cleaned.append(text)
        return tuple(cleaned)

    @field_validator("code_examples")
    @classmethod
    def validate_code_examples(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for item in value:
            if not item.strip():
                raise ValueError("code_examples entries must not be blank")
        return value

    @field_validator("resources", mode="before")
    @classmethod
    def validate_resources(cls, value: Any) -> dict[str, str]:
        if value is None:
            return {}
        if not isinstance(value, Mapping):
            raise ValueError(
                "Skill resources must be a mapping of relative path to content"
            )
        normalized: dict[str, str] = {}
        for raw_path, content in value.items():
            if not isinstance(content, str):
                raise ValueError(
                    f"Skill resource {raw_path!r} content must be a string"
                )
            normalized[_normalize_resource_path(str(raw_path))] = content
        return normalized

    @classmethod
    def from_markdown(
        cls,
        content: str,
        *,
        expected_name: str | None = None,
        resources: Mapping[str, str] | None = None,
        preload: bool = False,
    ) -> AgentSkill:
        """Parse a standard `SKILL.md` document (YAML frontmatter + Markdown body)."""
        match = _FRONTMATTER_RE.match(content)
        if not match:
            raise ValueError(
                "SKILL.md must start with YAML frontmatter delimited by '---'"
            )
        raw_frontmatter = yaml.safe_load(match.group(1))
        if not isinstance(raw_frontmatter, Mapping):
            raise ValueError("SKILL.md YAML frontmatter must be a mapping")
        body = content[match.end() :].strip()

        payload: dict[str, Any] = {
            "name": raw_frontmatter.get("name"),
            "description": raw_frontmatter.get("description"),
            "instructions": body,
            "preload": preload,
        }
        if "license" in raw_frontmatter:
            payload["license"] = raw_frontmatter["license"]
        if "compatibility" in raw_frontmatter:
            payload["compatibility"] = raw_frontmatter["compatibility"]
        if "metadata" in raw_frontmatter:
            payload["metadata"] = raw_frontmatter["metadata"]
        if "allowed-tools" in raw_frontmatter:
            payload["allowed_tools"] = raw_frontmatter["allowed-tools"]
        elif "allowed_tools" in raw_frontmatter:
            payload["allowed_tools"] = raw_frontmatter["allowed_tools"]
        if resources:
            payload["resources"] = dict(resources)

        skill = cls.model_validate(payload)
        if expected_name is not None and skill.name != expected_name:
            raise ValueError(
                f"Skill name {skill.name!r} does not match directory name {expected_name!r}"
            )
        return skill

    @classmethod
    def from_directory(
        cls, skill_dir: str | Path, *, preload: bool = False
    ) -> AgentSkill:
        """Load a skill directory containing `SKILL.md` and optional `references/` / `assets/`."""
        root = Path(skill_dir)
        skill_file = root / "SKILL.md"
        if not skill_file.is_file():
            raise FileNotFoundError(f"Missing SKILL.md in skill directory: {root}")

        resources: dict[str, str] = {}
        for subdir_name in _RESOURCE_DIRS:
            subdir = root / subdir_name
            if not subdir.is_dir():
                continue
            for file_path in sorted(subdir.rglob("*")):
                if not file_path.is_file():
                    continue
                rel_path = file_path.relative_to(root).as_posix()
                try:
                    resources[rel_path] = file_path.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    continue

        return cls.from_markdown(
            skill_file.read_text(encoding="utf-8"),
            expected_name=root.name,
            resources=resources,
            preload=preload,
        )

    def to_markdown(self) -> str:
        """Render this skill as a standard `SKILL.md` document."""
        frontmatter: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
        }
        if self.license is not None:
            frontmatter["license"] = self.license
        if self.compatibility is not None:
            frontmatter["compatibility"] = self.compatibility
        if self.metadata:
            frontmatter["metadata"] = dict(self.metadata)
        if self.allowed_tools:
            frontmatter["allowed-tools"] = " ".join(self.allowed_tools)
        yaml_block = yaml.safe_dump(
            frontmatter,
            sort_keys=False,
            allow_unicode=True,
            width=120,
        ).strip()
        body = self.instructions.strip()
        return f"---\n{yaml_block}\n---\n" + (f"\n{body}\n" if body else "")


def load_skills_from_directory(
    root_dir: str | Path, *, preload: bool = False
) -> list[AgentSkill]:
    """Discover and load all skill subdirectories containing `SKILL.md`."""
    root = Path(root_dir)
    if not root.is_dir():
        return []
    skills: list[AgentSkill] = []
    for child in sorted(root.iterdir()):
        if child.is_dir() and (child / "SKILL.md").is_file():
            skills.append(AgentSkill.from_directory(child, preload=preload))
    return skills


def _interpolate_namespace(text: str, namespace: str | None) -> str:
    prefix = f"{namespace}__" if namespace else ""
    ns = namespace or ""
    return text.replace("{namespace_prefix}", prefix).replace("{namespace}", ns)


def _scoped_skill_name(skill_name: str, namespace: str) -> str:
    ns_slug = slugify_skill_name(namespace)
    prefix = f"{ns_slug}-"
    if skill_name.startswith(prefix):
        return skill_name
    combined = f"{prefix}{skill_name}"
    if len(combined) <= MAX_SKILL_NAME_LENGTH:
        return combined
    return combined[:MAX_SKILL_NAME_LENGTH].rstrip("-") or ns_slug


def namespace_skill(skill: AgentSkill, namespace: str | None) -> AgentSkill:
    """Scope a toolkit-provided skill to a toolkit namespace safely.

    Uses literal placeholder replacement for ``{namespace}`` and
    ``{namespace_prefix}`` rather than ``str.format`` so JSON schemas and Python
    dictionary literals in skill instructions remain untouched.
    """
    if not namespace:
        return skill.model_copy(
            update={
                "instructions": _interpolate_namespace(skill.instructions, None),
                "resources": {
                    path: _interpolate_namespace(body, None)
                    for path, body in skill.resources.items()
                },
                "code_examples": tuple(
                    _interpolate_namespace(example, None)
                    for example in skill.code_examples
                ),
            }
        )

    tool_prefix = f"{namespace}__"
    scoped_name = _scoped_skill_name(skill.name, namespace)
    scoped_tools = tuple(
        tool_name if "__" in tool_name else f"{tool_prefix}{tool_name}"
        for tool_name in skill.allowed_tools
    )
    return skill.model_copy(
        update={
            "name": scoped_name,
            "instructions": _interpolate_namespace(skill.instructions, namespace),
            "allowed_tools": scoped_tools,
            "resources": {
                path: _interpolate_namespace(body, namespace)
                for path, body in skill.resources.items()
            },
            "code_examples": tuple(
                _interpolate_namespace(example, namespace)
                for example in skill.code_examples
            ),
        }
    )


def format_skill_instructions(
    skill: AgentSkill, *, include_code_examples: bool = False
) -> str:
    """Format a single skill's full body, optionally appending Code Mode examples."""
    parts = [f"### Skill: `{skill.name}`\n{skill.instructions.strip()}"]
    if skill.allowed_tools:
        tools_list = ", ".join(f"`{name}`" for name in skill.allowed_tools)
        parts.append(f"Allowed tools: {tools_list}")
    if skill.resources:
        resource_list = ", ".join(f"`{path}`" for path in sorted(skill.resources))
        parts.append(
            f"Bundled resources (load on demand with `load_skill(name={skill.name!r}, resource_path=...)`): "
            f"{resource_list}"
        )
    if include_code_examples and skill.code_examples:
        examples_rendered = "\n\n".join(
            f"```python\n{example.strip()}\n```" for example in skill.code_examples
        )
        parts.append(f"Code Mode examples:\n{examples_rendered}")
    return "\n\n".join(parts)


def render_skills_system_prompt(
    base_prompt: str,
    skills: Sequence[AgentSkill],
    *,
    include_code_examples: bool = False,
) -> str:
    """Append preloaded skill bodies and the progressive-disclosure skill catalog to a system prompt."""
    if not skills:
        return base_prompt

    sections = [base_prompt]
    preloaded = [skill for skill in skills if skill.preload]
    catalog = [skill for skill in skills if not skill.preload]

    if preloaded:
        rendered_preloaded = "\n\n".join(
            format_skill_instructions(
                skill, include_code_examples=include_code_examples
            )
            for skill in preloaded
        )
        sections.append(f"## Active Skills\n\n{rendered_preloaded}")

    if catalog:
        entries = "\n".join(
            f"  <skill>\n"
            f"    <name>{skill.name}</name>\n"
            f"    <description>{skill.description}</description>\n"
            f"  </skill>"
            for skill in catalog
        )
        sections.append(
            "Skills provide specialized instructions, workflows, and reference files for specific tasks.\n"
            "Call `load_skill` with a skill's `name` when a task matches its description.\n"
            f"<available_skills>\n{entries}\n</available_skills>"
        )

    return "\n\n".join(sections)


def format_loaded_skill_payload(
    skill: AgentSkill,
    *,
    include_code_examples: bool = False,
    activated_tools: Sequence[HarnessTool[Any, Any]] = (),
) -> dict[str, Any]:
    """Build the structured result returned by the `load_skill` core tool."""
    payload: dict[str, Any] = {
        "name": skill.name,
        "description": skill.description,
        "instructions": skill.instructions,
    }
    if skill.license is not None:
        payload["license"] = skill.license
    if skill.compatibility is not None:
        payload["compatibility"] = skill.compatibility
    if skill.metadata:
        payload["metadata"] = dict(skill.metadata)
    if skill.allowed_tools:
        payload["allowed_tools"] = list(skill.allowed_tools)
    if include_code_examples and skill.code_examples:
        payload["code_examples"] = list(skill.code_examples)
    if activated_tools:
        payload["activated_tools"] = [
            {
                "name": item.name,
                "description": item.description,
                "parameters": item.parameters,
            }
            for item in activated_tools
        ]
    if skill.resources:
        payload["resources"] = sorted(skill.resources)
    return payload


def format_skill_resource_payload(
    skill: AgentSkill, resource_path: str
) -> dict[str, Any]:
    """Return a bundled reference/asset file from a skill on demand."""
    normalized = _normalize_resource_path(resource_path)
    content = skill.resources.get(normalized)
    if content is None:
        available = ", ".join(sorted(skill.resources)) or "none"
        raise ValueError(
            f"Unknown resource {resource_path!r} for skill {skill.name!r}. "
            f"Available resources: {available}"
        )
    return {
        "name": skill.name,
        "resource_path": normalized,
        "content": content,
    }


__all__ = [
    "AgentSkill",
    "MAX_COMPATIBILITY_LENGTH",
    "MAX_DESCRIPTION_LENGTH",
    "MAX_SKILL_NAME_LENGTH",
    "format_loaded_skill_payload",
    "format_skill_instructions",
    "format_skill_resource_payload",
    "load_skills_from_directory",
    "namespace_skill",
    "render_skills_system_prompt",
    "slugify_skill_name",
]
