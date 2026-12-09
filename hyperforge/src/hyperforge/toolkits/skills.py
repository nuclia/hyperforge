from __future__ import annotations

from pathlib import Path

from hyperforge.configure import skill
from hyperforge.harness_sdk import AgentSkill

_BUILTIN_SKILLS_DIR = Path(__file__).parent / "builtin_skills"

PLAN_AND_EXECUTE_SKILL = AgentSkill.from_directory(
    _BUILTIN_SKILLS_DIR / "plan-and-execute"
)
CITATION_GROUNDED_ANSWER_SKILL = AgentSkill.from_directory(
    _BUILTIN_SKILLS_DIR / "citation-grounded-answer"
)


@skill(id="plan-and-execute")
def get_plan_and_execute_skill() -> AgentSkill:
    return PLAN_AND_EXECUTE_SKILL


@skill(id="citation-grounded-answer")
def get_citation_grounded_answer_skill() -> AgentSkill:
    return CITATION_GROUNDED_ANSWER_SKILL


__all__ = [
    "CITATION_GROUNDED_ANSWER_SKILL",
    "PLAN_AND_EXECUTE_SKILL",
    "get_citation_grounded_answer_skill",
    "get_plan_and_execute_skill",
]
