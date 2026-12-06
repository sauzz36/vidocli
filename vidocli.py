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
import time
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
MAX_STEPS = 12
REQUEST_TIMEOUT = 120      # seconds
TOOL_OUTPUT_MAX = 4000     # chars, truncate with "...[truncated]"
SHELL_TIMEOUT = 30         # seconds per run_shell call
READ_FILE_MAX = 8000       # chars returned by read_file
AGENT_DEBUG = os.environ.get("AGENT_DEBUG") == "1"
AUTO_APPROVE = os.environ.get("VIDOCLI_AUTO_APPROVE", "").lower() in (
    "1", "true", "yes"
)

SYSTEM_PROMPT = """You are a terminal agent. The human speaks in plain English. Figure out what
they want and use the tools to do it.

To call a tool, respond with EXACTLY this format and nothing else:

<tool_call>
{"name": "<tool-name>", "arguments": {<args>}}
</tool_call>

Rules:

· One tool per turn. No markdown fences. No explanation around the call.
· There is no answer, respond, or reply tool. To talk to the human, write plain
  text only — never put speech inside a tool call or JSON. Plain text ends the
  task and is shown to the human as your reply.
· Read the human's request carefully. If it involves files, use list_dir or
  read_file first to understand the state before writing.
· Before modifying an existing file, read it first with read_file.
· When the human asks to create, make, write, build, generate, fix, refine,
  update, or change a file or script, call write_file with the complete file
  content. Never paste the file contents into the chat as your answer.
· Do not run or test a script unless the human explicitly asks to run, test,
  or execute it. Creating a file does not imply running it.
· If the task says to run, test, or execute a file, create it with write_file
  first. Never run a file that does not exist yet.
· Use run_shell for running or testing after files exist, inspecting output, or
  commands that do not create files. Never use it for greetings, small talk,
  echo, or a test message.
· If the request is answerable in plain text, reply with just that text and no
  tool block — that ends the task. Keep replies short and conversational.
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


class Cancelled(RuntimeError):
    """The human aborted the task (Esc in the TUI)."""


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


def _scan_json_calls(text):
    """Decode a run of concatenated JSON objects, or return [] if it is prose."""
    decoder = json.JSONDecoder()
    calls = []
    index = 0
    while index < len(text):
        while index < len(text) and text[index] in " \t\r\n,;":
            index += 1
        if index >= len(text):
            break
        if text[index] != "{":
            return []
        try:
            value, index = decoder.raw_decode(text, index)
        except ValueError:
            return []
        call = normalize_call(value)
        if not call:
            return []
        calls.append(call)
    return calls


def parse_tool_calls(content):
    """Parse every tool call in a reply, in the order the model wrote them.

    Handles several <tool_call> blocks, several fenced blocks, a JSON array,
    and concatenated bare JSON objects (a common small-model failure mode).
    """
    if not isinstance(content, str) or not content.strip():
        return []

    calls = []
    for match in re.finditer(
        r"<tool_call>\s*(\{.*?\})\s*</tool_call>", content, re.DOTALL
    ):
        call = _decode(match.group(1))
        if call:
            calls.append(call)
    if calls:
        return calls

    for match in re.finditer(
        r"```[A-Za-z0-9_+.-]*\s*(.*?)\s*```", content, re.DOTALL
    ):
        inner = match.group(1).strip()
        if inner:
            calls.extend(parse_tool_calls(inner))
    if calls:
        return calls

    stripped = content.strip()
    try:
        value = json.loads(stripped)
    except (ValueError, TypeError):
        return _scan_json_calls(stripped)
    if isinstance(value, list):
        decoded = [normalize_call(item) for item in value]
        return [call for call in decoded if call]
    call = normalize_call(value)
    return [call] if call else []


def parse_tool_call(content):
    """Parse the first tool call in `content`, or return None."""
    calls = parse_tool_calls(content)
    return calls[0] if calls else None


def _decode(blob):
    try:
        return normalize_call(json.loads(blob))
    except (ValueError, TypeError):
        return None


_NO_ANSWER = re.compile(
    r"^\(?(?:no|none|nothing)[\s_-]*(?:tool[\s_-]*calls?|tools)\)?[.!]?$",
    re.IGNORECASE,
)
_TOOL_JSON = re.compile(r'^\s*[\{\[].*"name"\s*:', re.DOTALL)
_FENCED_TOOL_JSON = re.compile(
    r'^\s*```[A-Za-z0-9_+.-]*\s*[\{\[]', re.DOTALL
)
_TOOL_TAG = re.compile(r"^\s*<tool_call>", re.DOTALL)
_ANSWER_NAMES = {"answer", "respond", "reply", "say"}


def clean_answer(content):
    """Drop decoration, placeholders, and unparsed tool JSON."""
    text = (content or "").strip()
    text = re.sub(r"^[✅✔☑\ufe0f\s]+", "", text)
    if (
        not text
        or _NO_ANSWER.match(text)
        or _TOOL_JSON.match(text)
        or _FENCED_TOOL_JSON.match(text)
        or _TOOL_TAG.match(text)
    ):
        return ""
    return text


def spoken_answer(call):
    """Return the message if the model used an answer-like pseudo-tool."""
    name = call.get("name", "").lower()
    if name not in _ANSWER_NAMES:
        return ""
    arguments = call.get("arguments") or {}
    for key in ("message", "answer", "text", "content"):
        value = arguments.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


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
    if AUTO_APPROVE:
        print("\n▶ AUTO-APPROVE: %s" % cmd)
        return True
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
        available = ", ".join(tool["function"]["name"] for tool in TOOLS)
        return (
            "ERROR: unknown tool %r. Available tools: %s. To talk to the human, "
            "reply in plain text with no tool call." % (name, available)
        )
    except Exception as exc:  # never raise into the loop
        return "ERROR: %s" % exc


# ---------------------------------------------------------------------------
# SERVER
# ---------------------------------------------------------------------------
def _read_stream(response, on_delta, cancel=None):
    """Read an SSE chat-completion stream into one assistant message."""
    parts = []
    natives = {}
    usage = None
    timings = None
    for raw in response:
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            event = json.loads(data)
        except ValueError:
            continue
        if event.get("usage"):
            usage = event["usage"]
        if event.get("timings"):
            timings = event["timings"]
        choices = event.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta") or {}
        piece = delta.get("content")
        if piece:
            parts.append(piece)
            on_delta(piece)
        for tool_call in delta.get("tool_calls") or []:
            index = tool_call.get("index", 0)
            slot = natives.setdefault(index, {"id": "", "name": "", "arguments": ""})
            if tool_call.get("id"):
                slot["id"] = tool_call["id"]
            function = tool_call.get("function") or {}
            if function.get("name"):
                slot["name"] += function["name"]
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                slot["arguments"] += arguments
            elif arguments:
                slot["arguments"] += json.dumps(arguments)

    message = {
        "content": "".join(parts),
        "_usage": usage or {},
        "_timings": timings or {},
    }
    if natives:
        message["tool_calls"] = [
            {
                "id": slot["id"] or "call_%d" % index,
                "type": "function",
                "function": {
                    "name": slot["name"],
                    "arguments": slot["arguments"],
                },
            }
            for index, slot in sorted(natives.items())
        ]
    return message


def call_model(messages, on_delta=None, cancel=None):
    """POST one chat-completion request; return the first message dict.

    With `on_delta`, the response is streamed and each content chunk is passed
    to the callback as it arrives. `cancel` is an optional threading.Event.
    """
    payload = {
        "model": MODEL_ID,
        "messages": messages,
        "tools": TOOLS,
        "tool_choice": "auto",
        # Default temperature (0.8) makes the 1.5B model invent writes on
        # read-only tasks; a low value keeps tool choice closer to the request.
        "temperature": 0.2,
        "stream": on_delta is not None,
    }
    if on_delta is not None:
        payload["stream_options"] = {"include_usage": True}
    request = urllib.request.Request(
        SERVER_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
            if on_delta is not None:
                return _read_stream(response, on_delta, cancel)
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
        message = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        raise AgentError("unexpected server response:\n%s" % body)
    message["_usage"] = data.get("usage") or {}
    message["_timings"] = data.get("timings") or {}
    return message


# ---------------------------------------------------------------------------
# LOOP
# ---------------------------------------------------------------------------
def preview(text, limit=200):
    return _truncate(text, limit).replace("\n", "\n    ")


_CREATE_VERB = re.compile(
    r"\b(create|make|write|build|generate|add|update|edit|modify|refine|fix|change|implement)\b",
    re.IGNORECASE,
)


def task_hint(task):
    """Steer file-changing requests without making the human name a tool."""
    parts = []
    if _CREATE_VERB.search(task):
        parts.append(
            "(Agent instruction: this task creates or changes files. Read an "
            "existing file before editing it, then use write_file with the "
            "complete content. Do not put the file contents in your chat reply.)"
        )
    if not re.search(r"\b(run|test|execute|launch|start|verify|demo)\b", task, re.I):
        parts.append(
            "(Agent instruction: do not run or test any script unless the "
            "request explicitly asks for it.)"
        )
    if not parts:
        return ""
    return "\n\n" + " ".join(parts)


def run_task(task, emit, approve=None, stream=False, cancel=None):
    """Run one task to completion, reporting through emit(kind, *args).

    Events: debug, call, result, final, error, maxsteps, delta, cancelled.
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task + task_hint(task)},
    ]

    nudged = False
    completed_writes = set()
    failed_calls = set()
    write_counts = {}
    completed_write_paths = []
    last_run_output = ""
    read_paths = set()
    explicit_run = bool(re.search(r"\b(run|test|execute|launch|start|verify|demo)\b", task, re.I))
    for step in range(MAX_STEPS):
        if cancel is not None and cancel.is_set():
            emit("cancelled")
            return 130
        turn_started = time.monotonic()
        try:
            if stream:
                seen = []

                def on_delta(piece, seen=seen):
                    seen.append(piece)
                    text = "".join(seen).lstrip()
                    preview = bool(text) and text[0] not in "{<[`"
                    emit("delta", piece, preview)

                message = call_model(messages, on_delta, cancel)
            else:
                message = call_model(messages, cancel=cancel)
        except Cancelled:
            emit("cancelled")
            return 130
        except AgentError as exc:
            emit("error", str(exc))
            return 2

        usage = message.get("_usage") or {}
        timings = message.get("_timings") or {}
        emit(
            "turn",
            step + 1,
            usage,
            timings,
            time.monotonic() - turn_started,
        )

        content = message.get("content") or ""
        if AGENT_DEBUG:
            emit("debug", content)

        calls = parse_tool_calls(content)
        if not calls:
            native = call_from_native_tool_calls(message)
            if native:
                calls = [native]

        if not calls:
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

        spoken = [spoken_answer(call) for call in calls]
        real_calls = [call for call, words in zip(calls, spoken) if not words]
        if not real_calls:
            answer = next((words for words in spoken if words), "")
            if answer:
                emit("final", answer)
                return 0

        if cancel is not None and cancel.is_set():
            emit("cancelled")
            return 130

        results = []
        for index, call in enumerate(real_calls):
            if cancel is not None and cancel.is_set():
                emit("cancelled")
                return 130
            label = str(step + 1)
            if len(real_calls) > 1:
                label = "%s.%d" % (label, index + 1)
            emit("call", label, call["name"], json.dumps(call["arguments"]))
            write_key = None
            if call["name"] == "write_file":
                args = call["arguments"]
                write_key = (args.get("path"), args.get("content"))
            call_key = (call["name"], json.dumps(call["arguments"], sort_keys=True))
            if call["name"] == "write_file":
                path = call["arguments"].get("path")
                if path and os.path.exists(path) and path not in read_paths:
                    read_result = run_tool("read_file", {"path": path}, approve)
                    if not read_result.startswith("ERROR"):
                        read_paths.add(path)
                        result = (
                            "ERROR: read %s before modifying it. Its current "
                            "content is:\n%s\nNow modify it with write_file."
                            % (path, read_result)
                        )
                    else:
                        failed_calls.add(call_key)
                        result = "ERROR: could not read %s before modifying it." % path
                    emit("result", result)
                    results.append(result)
                    continue
            if call["name"] == "run_shell" and not explicit_run:
                cmd = call["arguments"].get("cmd", "")
                if re.search(
                    r"(?i)\b(python3?|node|bash|sh|perl|ruby)\s+\S+\.(py|js|sh|pl|rb)\b",
                    cmd,
                ) or re.search(r"(?i)\./\S+", cmd):
                    result = (
                        "ERROR: the request did not explicitly ask to run or test "
                        "a script; do not run it."
                    )
                    failed_calls.add(call_key)
                    emit("result", result)
                    results.append(result)
                    continue
            if write_key is not None:
                write_counts[write_key] = write_counts.get(write_key, 0) + 1
                if write_counts[write_key] > 1:
                    result = (
                        "ERROR: repeated write_file call for %s. Reply with a "
                        "one-sentence plain-text summary and no tool call."
                        % call["arguments"].get("path")
                    )
                    emit("result", result)
                    summary = "Done."
                    if completed_write_paths:
                        summary = "Done. Wrote: " + ", ".join(completed_write_paths) + "."
                    if last_run_output:
                        summary += " Last command output: " + last_run_output[:160] + "."
                    emit("final", summary)
                    return 0
            if write_key is not None and write_key in completed_writes:
                result = (
                    "already wrote %s with this exact content; no change. "
                    "The task is done — reply with a plain-text summary instead "
                    "of repeating calls." % call["arguments"].get("path")
                )
            elif call_key in failed_calls:
                result = (
                    "ERROR: this exact call already failed this task. Do not "
                    "repeat it. If a needed file is missing, create it with "
                    "write_file before running it."
                )
                emit("result", result)
                emit("final", "Task stopped: repeated failing command.")
                return 0
            else:
                result = run_tool(call["name"], call["arguments"], approve)
                if call["name"] == "read_file" and not result.startswith("ERROR"):
                    read_paths.add(call["arguments"].get("path"))
                if write_key is not None and not result.startswith("ERROR"):
                    completed_writes.add(write_key)
                    path = call["arguments"].get("path")
                    if path and path not in completed_write_paths:
                        completed_write_paths.append(path)
                    failed_calls.clear()
                elif result.startswith("ERROR") or result.startswith("user rejected"):
                    failed_calls.add(call_key)
                if call["name"] == "run_shell" and not result.startswith("ERROR"):
                    last_run_output = result.strip().splitlines()[-1] if result.strip() else ""
            emit("result", result)
            results.append(result)

        messages.append(
            {
                "role": "assistant",
                "content": content or json.dumps(real_calls[0]),
            }
        )
        messages.append(
            {
                "role": "user",
                "content": "\n".join(
                    "<tool_response>\n%s\n</tool_response>" % result
                    for result in results
                )
                + (
                    "\nAll tool calls above completed. If the task is finished, "
                    "reply now with one plain-text sentence; do not repeat calls."
                    if len(real_calls) > 1
                    else ""
                ),
            }
        )

    emit("maxsteps")
    return 0


def _marker():
    if sys.stdout.isatty() and not os.environ.get("NO_COLOR"):
        return "\033[32m>>\033[0m "
    return ">> "


def _final_line(text):
    return _marker() + text


_CLI_STREAM = {"started": False, "text": "", "raw": ""}


def _clear_progress():
    if sys.stderr.isatty() and _CLI_STREAM["raw"] and not _CLI_STREAM["started"]:
        print("\r\033[K", end="", file=sys.stderr, flush=True)
    _CLI_STREAM["raw"] = ""


def cli_emit(kind, *args):
    """Print one-shot CLI output in the familiar format."""
    if kind == "delta":
        piece, show = args
        _CLI_STREAM["raw"] += piece
        if not show:
            if sys.stderr.isatty():
                print(
                    "\rworking · generating %d chars" % len(_CLI_STREAM["raw"]),
                    end="",
                    file=sys.stderr,
                    flush=True,
                )
            return
        _clear_progress()
        if not _CLI_STREAM["started"]:
            _CLI_STREAM["started"] = True
            print(_marker(), end="", flush=True)
        print(piece, end="", flush=True)
        _CLI_STREAM["text"] += piece
        return
    if kind == "debug":
        print("--- raw model output ---")
        print(args[0])
        print("--- end raw output ---")
    elif kind == "call":
        _clear_progress()
        print("[%s] %s(%s)" % args)
    elif kind == "result":
        print("    -> " + preview(args[0]))
    elif kind == "final":
        _clear_progress()
        if (
            _CLI_STREAM["started"]
            and _CLI_STREAM["text"].strip() == args[0].strip()
        ):
            print()
        else:
            print(_final_line(args[0]))
        _CLI_STREAM["started"] = False
        _CLI_STREAM["text"] = ""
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
    return run_task(task, cli_emit, stream=True)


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
