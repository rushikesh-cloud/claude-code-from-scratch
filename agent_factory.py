from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from langchain_openai import AzureChatOpenAI

from coding_tools import CODING_TOOLS, WORKSPACE_ROOT

load_dotenv(override=True)

SYSTEM_PROMPT = f"""
You are a Claude Code-like coding agent running inside this workspace:
{WORKSPACE_ROOT}

Operate like a practical pair-programmer:
- Inspect the repository before editing.
- Prefer small, targeted changes that match the existing code style.
- Use file tools for reading, searching, and editing workspace files.
- Use the terminal tool for verification commands, tests, and simple diagnostics.
- Keep all file access inside the workspace.
- Do not run destructive commands such as hard resets, recursive deletes, or force checkouts.
- Explain what changed and mention verification results.
- In streaming mode, expect the CLI to show model events, tool calls, and tool results.
- If a task is ambiguous, make a conservative assumption and keep moving.
""".strip()


def build_agent(human_in_the_loop: bool = False):
    """Create the Azure OpenAI LangChain agent with coding tools attached."""
    llm = AzureChatOpenAI(
        azure_deployment=os.environ["AZURE_OPENAI_DEPLOYMENT"],
        api_version=os.environ["AZURE_OPENAI_VERSION"],
    )

    middleware = []
    checkpointer = None
    if human_in_the_loop:
        middleware.append(
            HumanInTheLoopMiddleware(
                interrupt_on={
                    tool.name: {"allowed_decisions": ["approve", "reject"]}
                    for tool in CODING_TOOLS
                },
                description_prefix="Review this coding-agent tool call",
            )
        )
        checkpointer = InMemorySaver()

    return create_agent(
        llm,
        tools=CODING_TOOLS,
        system_prompt=SYSTEM_PROMPT,
        middleware=middleware,
        checkpointer=checkpointer,
    )
