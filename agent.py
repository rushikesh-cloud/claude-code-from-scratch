from __future__ import annotations

import argparse
import uuid
from typing import Any

from agent_factory import build_agent
from coding_tools import WORKSPACE_ROOT, truncate
from langgraph.types import Command


EXIT_COMMANDS = {"/exit", "exit", "quit", "/quit"}
ACCEPT_COMMANDS = {"accept", "a", "approve", "yes", "y"}
REJECT_COMMANDS = {"reject", "r", "no", "n"}


def message_text(message: Any) -> str:
    """Return printable text from a LangChain message or message chunk."""
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("content") or item))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(content)


def last_assistant_text(response: dict[str, Any]) -> str:
    """Return the most recent assistant message text from a LangChain agent response."""
    for message in reversed(response.get("messages", [])):
        content = message_text(message)
        if content:
            return content
    return "No assistant response was returned."


def print_tool_calls(message: Any) -> None:
    tool_calls = getattr(message, "tool_calls", None) or []
    for tool_call in tool_calls:
        name = tool_call.get("name", "unknown_tool")
        args = tool_call.get("args", {})
        tool_id = tool_call.get("id", "")
        print(f"\n[tool call] {name} {args} {tool_id}".rstrip())


def print_stream_update(chunk: dict[str, Any]) -> list[Any]:
    """Print LangGraph update chunks and return newly emitted messages."""
    emitted_messages: list[Any] = []

    for node_name, node_output in chunk.items():
        if node_name.startswith("__"):
            continue

        print(f"\n[{node_name}]")
        if not isinstance(node_output, dict):
            print(truncate(str(node_output)))
            continue

        for message in node_output.get("messages", []):
            emitted_messages.append(message)
            message_type = getattr(message, "type", message.__class__.__name__)

            if message_type in {"ai", "AIMessage", "AIMessageChunk"}:
                print_tool_calls(message)
                text = message_text(message)
                if text:
                    print(truncate(text))
                continue

            if message_type in {"tool", "ToolMessage"}:
                tool_name = getattr(message, "name", None) or "tool"
                print(f"[tool result] {tool_name}")
                print(truncate(message_text(message)))
                continue

            text = message_text(message)
            if text:
                print(truncate(text))

    return emitted_messages


def extract_interrupts(chunk: dict[str, Any]) -> tuple[Any, ...]:
    interrupts = chunk.get("__interrupt__")
    if interrupts:
        return tuple(interrupts)
    for node_output in chunk.values():
        if isinstance(node_output, dict) and node_output.get("__interrupt__"):
            return tuple(node_output["__interrupt__"])
    return ()


def interrupt_value(interrupt: Any) -> Any:
    if hasattr(interrupt, "value"):
        return interrupt.value
    if isinstance(interrupt, dict):
        return interrupt.get("value")
    return interrupt


def ask_human_for_decisions(interrupts: tuple[Any, ...]) -> dict[str, Any]:
    """Collect accept/reject decisions for HITL tool interrupts."""
    decisions: list[dict[str, str]] = []

    for interrupt in interrupts:
        request = interrupt_value(interrupt)
        action_requests = request.get("action_requests", []) if isinstance(request, dict) else []

        for action_request in action_requests:
            name = action_request.get("name", "unknown_tool")
            args = action_request.get("args", {})
            description = action_request.get("description")

            print("\n[human approval required]")
            if description:
                print(description)
            else:
                print(f"Tool: {name}")
                print(f"Args: {args}")
            print("Type 'accept' to run this tool or 'reject' to block it.")

            while True:
                decision = input("Decision [accept/reject]: ").strip().lower()
                if decision in ACCEPT_COMMANDS:
                    decisions.append({"type": "approve"})
                    break
                if decision in REJECT_COMMANDS:
                    reason = input("Reject reason (optional): ").strip()
                    reject_decision = {"type": "reject"}
                    if reason:
                        reject_decision["message"] = reason
                    decisions.append(reject_decision)
                    break
                print("Please type 'accept' or 'reject'.")

    return {"decisions": decisions}


def run_agent_with_optional_hitl(
    agent: Any,
    graph_input: dict[str, Any] | Command,
    *,
    config: dict[str, Any] | None,
    stream: bool,
    hitl: bool,
) -> dict[str, Any]:
    """Run an agent, optionally resuming HITL interrupts from terminal decisions."""
    emitted_messages: list[Any] = []
    current_input: dict[str, Any] | Command = graph_input

    while True:
        interrupted = False
        for chunk in agent.stream(current_input, config=config, stream_mode="updates"):
            interrupts = extract_interrupts(chunk)
            if interrupts:
                if not hitl:
                    raise RuntimeError("Agent interrupted, but HITL mode is not enabled.")
                decisions = ask_human_for_decisions(interrupts)
                current_input = Command(resume=decisions)
                interrupted = True
                break

            if stream:
                emitted_messages.extend(print_stream_update(chunk))
            else:
                emitted_messages.extend(output_messages_from_updates(chunk))

        if not interrupted:
            return {"messages": emitted_messages}


def output_messages_from_updates(updates: dict[str, Any]) -> list[Any]:
    messages: list[Any] = []
    for node_output in updates.values():
        if isinstance(node_output, dict):
            messages.extend(node_output.get("messages", []))
    return messages


def invoke_once(
    agent: Any,
    prompt: str,
    stream: bool = False,
    hitl: bool = False,
    config: dict[str, Any] | None = None,
) -> list[Any]:
    """Run a single user prompt and return the resulting message history."""
    messages: list[Any] = [{"role": "user", "content": prompt}]

    if not stream and not hitl:
        response = agent.invoke({"messages": messages})
        print(last_assistant_text(response))
        return response["messages"]

    updates = run_agent_with_optional_hitl(
        agent,
        {"messages": messages},
        config=config,
        stream=stream,
        hitl=hitl,
    )
    emitted_messages = output_messages_from_updates(updates)

    if not stream:
        print(last_assistant_text({"messages": emitted_messages}))
    return messages + emitted_messages


def run_chat(stream: bool = False, hitl: bool = False) -> None:
    """Start an interactive terminal chat with persistent conversation history."""
    agent = build_agent(human_in_the_loop=hitl)
    messages: list[Any] = []
    config = {"configurable": {"thread_id": str(uuid.uuid4())}} if hitl else None

    mode_parts = ["streaming" if stream else "normal"]
    if hitl:
        mode_parts.append("human-in-the-loop")
    mode = ", ".join(mode_parts)
    print(f"Claude Code-like LangChain agent ({mode})")
    print(f"Workspace: {WORKSPACE_ROOT}")
    print("Type /exit to quit, /reset to clear chat history.\n")
    if hitl:
        print("HITL tool review commands: accept, reject\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not user_input:
            continue
        if user_input.lower() in EXIT_COMMANDS:
            print("Exiting.")
            break
        if user_input.lower() == "/reset":
            messages.clear()
            print("Chat history cleared.\n")
            continue

        messages.append({"role": "user", "content": user_input})

        try:
            if stream or hitl:
                updates = run_agent_with_optional_hitl(
                    agent,
                    {"messages": messages},
                    config=config,
                    stream=stream,
                    hitl=hitl,
                )
                emitted_messages = output_messages_from_updates(updates)
                messages.extend(emitted_messages)
                if not stream:
                    print(f"\nAgent: {last_assistant_text({'messages': emitted_messages})}\n")
                else:
                    print()
            else:
                response = agent.invoke({"messages": messages})
                messages = response["messages"]
                print(f"\nAgent: {last_assistant_text(response)}\n")
        except Exception as exc:
            print(f"Agent error: {exc}\n")
            messages.pop()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a Claude Code-like LangChain coding agent."
    )
    parser.add_argument(
        "prompt",
        nargs="*",
        help="Optional one-shot prompt. If omitted, starts interactive chat.",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Show live agent updates, tool calls, and tool results.",
    )
    parser.add_argument(
        "--hitl",
        action="store_true",
        help="Ask the user to accept or reject every tool call before it runs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prompt = " ".join(args.prompt).strip()

    if prompt:
        agent = build_agent(human_in_the_loop=args.hitl)
        config = {"configurable": {"thread_id": str(uuid.uuid4())}} if args.hitl else None
        invoke_once(agent, prompt, stream=args.stream, hitl=args.hitl, config=config)
        return

    run_chat(stream=args.stream, hitl=args.hitl)


if __name__ == "__main__":
    main()
