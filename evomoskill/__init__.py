"""EvoMoSkill: evolving a mixture-of-skills for frozen LLM agents.

The public data model exposes the always-active share skill, routed expert
skills, and the serializable skill library. Training and evaluation are available
through the ``evomoskill-train`` and ``evomoskill-eval`` console commands.
"""

from .config import EvoMoSkillConfig
from .library import RoutedSkill, SharedSkill, SkillLibrary

__all__ = ["EvoMoSkillConfig", "RoutedSkill", "SharedSkill", "SkillLibrary"]
__version__ = "0.1.0"
