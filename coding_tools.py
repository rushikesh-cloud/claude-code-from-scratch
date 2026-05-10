from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from langchain_core.tools import tool

WORKSPACE_ROOT = Path.cwd().resolve()
MAX_TOOL_OUTPUT_CHARS = 12_000
BLOCKED_COMMAND_PARTS = (
    "git reset --hard",
    "git checkout --",
    "remove-item -recurse",
    "rm -rf",
    "del /s",
    "format ",
)


def workspace_path(path: str | Path = ".") -> Path:
    """Resolve a path and make sure it stays inside the current workspace."""
    candidate = (WORKSPACE_ROOT / Path(path)).resolve()
    if candidate != WORKSPACE_ROOT and WORKSPACE_ROOT not in candidate.parents:
        raise ValueError(f"Path is outside the workspace: {path}")
    return candidate


def truncate(text: str, limit: int = MAX_TOOL_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n\n...[truncated {len(text) - limit} characters]"


@tool
def list_files(directory: str = ".", pattern: str = "*") -> str:
    """List files and folders under a workspace directory using a glob pattern."""
    base = workspace_path(directory)
    if not base.exists():
        return f"Directory does not exist: {directory}"
    if not base.is_dir():
        return f"Path is not a directory: {directory}"

    rows: list[str] = []
    for item in sorted(base.glob(pattern)):
        relative = item.relative_to(WORKSPACE_ROOT)
        suffix = "/" if item.is_dir() else ""
        rows.append(f"{relative}{suffix}")

    return "\n".join(rows) or "No files matched."


@tool
def read_file(path: str, start_line: int = 1, max_lines: int = 200) -> str:
    """Read a text file from the workspace with line numbers."""
    file_path = workspace_path(path)
    if not file_path.exists():
        return f"File does not exist: {path}"
    if not file_path.is_file():
        return f"Path is not a file: {path}"

    lines = file_path.read_text(encoding="utf-8", errors="replace").splitlines()
    start_index = max(start_line - 1, 0)
    end_index = min(start_index + max_lines, len(lines))

    rendered = [
        f"{line_number}: {lines[line_number - 1]}"
        for line_number in range(start_index + 1, end_index + 1)
    ]
    if end_index < len(lines):
        rendered.append(f"... {len(lines) - end_index} more lines")
    return "\n".join(rendered) or "File is empty."


@tool
def write_file(path: str, content: str) -> str:
    """Create or overwrite a UTF-8 text file inside the workspace."""
    file_path = workspace_path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} characters to {file_path.relative_to(WORKSPACE_ROOT)}"


@tool
def replace_in_file(path: str, old_text: str, new_text: str, occurrence: int = 0) -> str:
    """Replace text in a workspace file. occurrence=0 replaces all matches."""
    file_path = workspace_path(path)
    if not file_path.exists():
        return f"File does not exist: {path}"

    content = file_path.read_text(encoding="utf-8", errors="replace")
    matches = content.count(old_text)
    if matches == 0:
        return "No matches found."

    if occurrence <= 0:
        updated = content.replace(old_text, new_text)
        replaced = matches
    else:
        parts = content.split(old_text)
        if occurrence > len(parts) - 1:
            return f"Only found {matches} matches; occurrence {occurrence} is unavailable."
        updated = old_text.join(parts[:occurrence]) + new_text + old_text.join(parts[occurrence:])
        replaced = 1

    file_path.write_text(updated, encoding="utf-8")
    return f"Replaced {replaced} occurrence(s) in {file_path.relative_to(WORKSPACE_ROOT)}"


@tool
def search_text(query: str, directory: str = ".", file_glob: str = "*") -> str:
    """Search workspace files for text using ripgrep when available."""
    base = workspace_path(directory)
    if not base.exists():
        return f"Directory does not exist: {directory}"

    rg_path = shutil.which("rg")
    if rg_path:
        command = [
            rg_path,
            "--line-number",
            "--hidden",
            "--glob",
            file_glob,
            query,
            str(base),
        ]
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
        output = result.stdout or result.stderr
        return truncate(output) if output else "No matches found."

    rows: list[str] = []
    for file_path in base.rglob(file_glob):
        if not file_path.is_file():
            continue
        try:
            lines = file_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line_number, line in enumerate(lines, start=1):
            if query in line:
                relative = file_path.relative_to(WORKSPACE_ROOT)
                rows.append(f"{relative}:{line_number}:{line}")

    return truncate("\n".join(rows)) if rows else "No matches found."


@tool
def run_terminal_command(command: str, timeout_seconds: int = 30) -> str:
    """Run a PowerShell command from the workspace and return stdout/stderr."""
    normalized = command.lower()
    if any(blocked in normalized for blocked in BLOCKED_COMMAND_PARTS):
        return "Blocked command because it looks destructive. Ask the user before running it."

    timeout = min(max(timeout_seconds, 1), 120)
    result = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", command],
        cwd=WORKSPACE_ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    output = "\n".join(
        part
        for part in (
            f"exit_code={result.returncode}",
            result.stdout.strip(),
            result.stderr.strip(),
        )
        if part
    )
    return truncate(output)


CODING_TOOLS = [
    list_files,
    read_file,
    write_file,
    replace_in_file,
    search_text,
    run_terminal_command,
]
