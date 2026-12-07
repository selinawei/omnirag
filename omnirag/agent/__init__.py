"""The agent layer: the tools the model can call, the agent loop and the `research` sub-agent tool."""

from omnirag.agent.tools import ToolContext, build_tools, execute, register_tool  # noqa: I001 - tools first
from omnirag.agent import research  # noqa: F401 - registers the `research` tool
from omnirag.agent.loop import LoopResult, run_loop, self_check

__all__ = ["LoopResult", "ToolContext", "build_tools", "execute", "register_tool", "run_loop", "self_check"]
