#!/usr/bin/env python3
"""vidocli — a natural-language terminal agent for a local llama.cpp server.

Human sentence in, tool calls out, results fed back, plain-text answer at the
end.  Stdlib only: urllib.request for HTTP, subprocess for the shell tool.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request

# ---------------------------------------------------------------------------
# CONFIG — edit in place
# ---------------------------------------------------------------------------
SERVER_URL = "http://127.0.0.1:6666/v1/chat/completions"
MODEL_ID = "/root/models/qwen-coder-1.5b-abliterated-Q4_K_M.gguf"
WORKSPACE = os.getcwd()             # directory the agent works on (set at launch)
TOOLS_DIR = os.path.expanduser("~/tools")  # extra read-only context root
SKILLS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "skills")
MAX_STEPS = 6
REQUEST_TIMEOUT = 120      # seconds
TOOL_OUTPUT_MAX = 4000     # chars, truncate with "...[truncated]"
SHELL_TIMEOUT = 30         # seconds per run_shell call
READ_FILE_MAX = 8000       # chars returned by read_file
AGENT_DEBUG = os.environ.get("AGENT_DEBUG") == "1"

SYSTEM_PROMPT = """You are a terminal agent. The human speaks in plain English. Figure out what
they want and use the tools to do it.

To call a tool, respond with EXACTLY this format and nothing else:

<tool_call>
{"name": "<tool-name>", "arguments": {<args>}}
</tool_call>

Rules:

· One tool per turn. No markdown fences. No explanation around the call.
· Read the human's request carefully. If it involves files, use list_dir or
  read_file first to understand the state before writing.
· If the request requires running something, use run_shell.
· If the request is answerable in plain text, reply with just that text and no
  tool block — that ends the task.
· If you need to chain actions ("create X then run it"), do them across multiple
  turns: one tool call per turn, review the result, decide the next step.
· Never invent file contents. If unsure, read the file first.
· Never assume success. If a tool returns ERROR, adapt — don't retry the same
  failing command.
· For context about the human's other tools and applications, read files under
  ~/tools with an absolute path. That tree is read-only: never write there.
· When the task is complete, reply with a one-sentence summary in plain text,
  without a tool block."""

# ---------------------------------------------------------------------------
# TOOLS — add an entry here and a branch in run_tool to add a tool
# ---------------------------------------------------------------------------
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": (
                "List files and directories. Relative paths resolve under the "
                "workspace; absolute paths may also point inside ~/tools. "
                "Returns sorted names, one per line."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Directory path relative to the workspace (use '.' for the workspace root), or an absolute path under the workspace or ~/tools.",
                    }
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read a UTF-8 text file from the workspace, or from ~/tools with "
                "an absolute path. Content is truncated to 8000 characters."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path relative to the workspace, or an absolute path under the workspace or ~/tools.",
                    }
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": (
                "Create or overwrite a file inside the workspace. "
                "Parent directories are created automatically."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path relative to the workspace.",
                    },
                    "content": {
                        "type": "string",
                        "description": "Exact text to write to the file.",
                    },
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": (
                "Run a shell command in the workspace. "
                "The human must approve every command on stdin before it executes."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "cmd": {
                        "type": "string",
                        "description": "Shell command line to execute.",
                    }
                },
                "required": ["cmd"],
            },
        },
    },
]


class AgentError(RuntimeError):
    """A hard failure: the agent cannot continue and exits with code 2."""


# ---------------------------------------------------------------------------
# TOLERANT PARSER
# ---------------------------------------------------------------------------
def normalize_call(value):
    """Validate a decoded object and return {"name", "arguments"} or None."""
    if not isinstance(value, dict):
        return None
    name = value.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    arguments = value.get("arguments", {})
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except (ValueError, TypeError):
            return None
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        return None
    return {"name": name.strip(), "arguments": arguments}


def parse_tool_call(content):
    """Parse one tool call out of `content` in any of the model's formats.

    Order: <tool_call> block, fenced code block, bare JSON, otherwise None.
    """
    if not isinstance(content, str) or not content.strip():
        return None

    match = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", content, re.DOTALL)
    if match:
        call = _decode(match.group(1))
        if call:
            return call

    match = re.search(
        r"```[A-Za-z0-9_+.-]*\s*(\{.*?\})\s*```", content, re.DOTALL
    )
    if match:
        call = _decode(match.group(1))
        if call:
            return call

    try:
        return normalize_call(json.loads(content.strip()))
    except (ValueError, TypeError):
        return None


def _decode(blob):
    try:
        return normalize_call(json.loads(blob))
    except (ValueError, TypeError):
        return None


_NO_ANSWER = re.compile(
    r"^\(?(?:no|none|nothing)[\s_-]*(?:tool[\s_-]*calls?|tools)\)?[.!]?$",
    re.IGNORECASE,
)


def clean_answer(content):
    """Drop decoration and placeholder replies such as 'NO tool call'."""
    text = (content or "").strip()
    text = re.sub(r"^[✅✔☑\ufe0f\s]+", "", text)
    if not text or _NO_ANSWER.match(text):
        return ""
    return text


def call_from_native_tool_calls(message):
    """Fallback: take the first native OpenAI-style tool call, if any."""
    if not isinstance(message, dict):
        return None
    for item in message.get("tool_calls") or []:
        function = item.get("function") or {}
        call = normalize_call(
            {"name": function.get("name"), "arguments": function.get("arguments")}
        )
        if call:
            return call
    return None


# ---------------------------------------------------------------------------
# TOOL IMPLEMENTATION
# ---------------------------------------------------------------------------
def _resolve(raw, write=False):
    """Resolve a tool path and reject escapes.

    Relative paths resolve under WORKSPACE. Absolute paths may read the
    workspace or TOOLS_DIR; writes are restricted to the workspace.
    """
    raw = str(raw if raw is not None else ".")
    root = os.path.realpath(WORKSPACE)
    roots = [root]
    if not write:
        tools_root = os.path.realpath(TOOLS_DIR)
        if tools_root != root:
            roots.append(tools_root)
    expanded = os.path.expanduser(raw)
    if os.path.isabs(expanded):
        candidate = os.path.realpath(expanded)
    else:
        candidate = os.path.realpath(os.path.join(root, raw))
    for allowed in roots:
        if candidate == allowed or candidate.startswith(allowed + os.sep):
            return candidate
    raise ValueError("path escapes workspace: %s" % raw)


def _truncate(text, limit):
    text = str(text)
    if len(text) > limit:
        return text[:limit] + "...[truncated]"
    return text


def tool_list_dir(arguments):
    target = _resolve(arguments.get("path", "."))
    if not os.path.isdir(target):
        return "ERROR: not a directory: %s" % arguments.get("path", ".")
    names = sorted(os.listdir(target))
    return "\n".join(names) if names else "(empty directory)"


def tool_read_file(arguments):
    target = _resolve(arguments.get("path"))
    if os.path.isdir(target):
        return "ERROR: is a directory: %s" % arguments.get("path")
    with open(target, "rb") as handle:
        data = handle.read()
    return _truncate(data.decode("utf-8", "replace"), READ_FILE_MAX)


def tool_write_file(arguments):
    target = _resolve(arguments.get("path"), write=True)
    content = arguments.get("content", "")
    if not isinstance(content, str):
        content = json.dumps(content)
    parent = os.path.dirname(target)
    if parent:
        os.makedirs(parent, exist_ok=True)
    data = content.encode("utf-8")
    with open(target, "wb") as handle:
        handle.write(data)
    return "wrote %d bytes to %s" % (len(data), arguments.get("path"))


def _approved(cmd):
    print("\n⚠️  RUN: %s" % cmd)
    print("approve? [y/N]")
    sys.stdout.flush()
    answer = sys.stdin.readline()
    return answer.strip() == "y"


def tool_run_shell(arguments, approve=None):
    cmd = arguments.get("cmd")
    if not isinstance(cmd, str) or not cmd.strip():
        return "ERROR: cmd must be a non-empty string"
    approve = approve or _approved
    if not approve(cmd):
        return "user rejected"
    try:
        completed = subprocess.run(
            cmd,
            shell=True,
            cwd=WORKSPACE,
            capture_output=True,
            text=True,
            timeout=SHELL_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        return "ERROR: command timed out after %d seconds" % SHELL_TIMEOUT
    output = (completed.stdout or "") + (completed.stderr or "")
    output = output.strip()
    if not output:
        output = "(no output, exit code %d)" % completed.returncode
    return _truncate(output, TOOL_OUTPUT_MAX)


def run_tool(name, arguments, approve=None):
    """Dispatch a tool call, converting any exception into an ERROR string."""
    try:
        if name == "list_dir":
            return tool_list_dir(arguments)
        if name == "read_file":
            return tool_read_file(arguments)
        if name == "write_file":
            return tool_write_file(arguments)
        if name == "run_shell":
            return tool_run_shell(arguments, approve)
        return "ERROR: unknown tool %r" % name
    except Exception as exc:  # never raise into the loop
        return "ERROR: %s" % exc


# ---------------------------------------------------------------------------
# SERVER
# ---------------------------------------------------------------------------
def call_model(messages):
    """POST one chat-completion request; return the first message dict."""
    payload = {
        "model": MODEL_ID,
        "messages": messages,
        "tools": TOOLS,
        "tool_choice": "auto",
        # Default temperature (0.8) makes the 1.5B model invent writes on
        # read-only tasks; a low value keeps tool choice closer to the request.
        "temperature": 0.2,
        "stream": False,
    }
    request = urllib.request.Request(
        SERVER_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
            body = response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        raise AgentError("HTTP %s from server:\n%s" % (exc.code, raw)) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise AgentError("cannot reach %s: %s" % (SERVER_URL, exc)) from exc

    try:
        data = json.loads(body)
    except ValueError:
        raise AgentError("server returned non-JSON:\n%s" % body)
    try:
        return data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        raise AgentError("unexpected server response:\n%s" % body)


# ---------------------------------------------------------------------------
# LOOP
# ---------------------------------------------------------------------------
def preview(text, limit=200):
    return _truncate(text, limit).replace("\n", "\n    ")


def run_task(task, emit, approve=None):
    """Run one task to completion, reporting through emit(kind, *args).

    Events: debug, call, result, final, error, maxsteps.
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task},
    ]

    nudged = False
    for step in range(MAX_STEPS):
        try:
            message = call_model(messages)
        except AgentError as exc:
            emit("error", str(exc))
            return 2

        content = message.get("content") or ""
        if AGENT_DEBUG:
            emit("debug", content)

        call = parse_tool_call(content) or call_from_native_tool_calls(message)

        if not call:
            answer = clean_answer(content)
            if answer:
                emit("final", answer)
                return 0
            if not nudged and step + 1 < MAX_STEPS:
                nudged = True
                emit("retry")
                messages.append(
                    {"role": "assistant", "content": content or "(no reply)"}
                )
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your reply contained no tool call and no answer. "
                            "Answer the task in plain text, or call a tool."
                        ),
                    }
                )
                continue
            emit("empty")
            return 0

        emit("call", step + 1, call["name"], json.dumps(call["arguments"]))
        result = run_tool(call["name"], call["arguments"], approve)
        emit("result", result)

        messages.append(
            {
                "role": "assistant",
                "content": content or json.dumps(call),
            }
        )
        messages.append(
            {"role": "user", "content": "<tool_response>\n%s\n</tool_response>" % result}
        )

    emit("maxsteps")
    return 0


def cli_emit(kind, *args):
    """Print one-shot CLI output in the familiar format."""
    if kind == "debug":
        print("--- raw model output ---")
        print(args[0])
        print("--- end raw output ---")
    elif kind == "call":
        print("[%d] %s(%s)" % args)
    elif kind == "result":
        print("    -> " + preview(args[0]))
    elif kind == "final":
        print("✅ " + args[0])
    elif kind == "empty":
        print("⚠️  model returned no answer", file=sys.stderr)
    elif kind == "retry":
        print("⚠️  model returned no answer — retrying", file=sys.stderr)
    elif kind == "error":
        print("ERROR: %s" % args[0], file=sys.stderr)
    elif kind == "maxsteps":
        print("⚠️  hit max steps without finishing")


def main(argv):
    task = " ".join(argv[1:]).strip()
    if not task:
        print('usage: vidocli "<natural language task>"', file=sys.stderr)
        print("       vidocli                     # interactive TUI", file=sys.stderr)
        return 1
    return run_task(task, cli_emit)


if __name__ == "__main__":
    try:
        if len(sys.argv) > 1:
            sys.exit(main(sys.argv))
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            print('usage: vidocli "<natural language task>"', file=sys.stderr)
            print("       vidocli                     # interactive TUI", file=sys.stderr)
            sys.exit(1)
        from vidocli_tui import run_tui

        sys.exit(run_tui(run_task, SKILLS_DIR, WORKSPACE, TOOLS_DIR, MODEL_ID))
    except KeyboardInterrupt:
        sys.exit(130)
