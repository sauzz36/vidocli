# vidocli

```text
██╗   ██╗  ██████╗██╗     ██╗
██║   ██║ ██╔════╝██║     ██║
██║   ██║ ██║     ██║     ██║
╚██╗ ██╔╝ ██║     ██║     ██║
 ╚████╔╝  ╚██████╗███████╗██║
  ╚═══╝    ╚═════╝╚══════╝╚═╝
```

![Python 3](https://img.shields.io/badge/python-3-blue) ![Node 18+](https://img.shields.io/badge/node-18%2B-green) ![Dependencies: none](https://img.shields.io/badge/dependencies-none-lightgrey)

> natural-language terminal agent for llama.cpp

`vidocli` is a natural-language terminal agent for a local llama.cpp server. You
give it a plain-English sentence ("clean up any .pyc files in this folder",
"what's in this folder", "make a script that prints the date and run it"); it
sends the sentence plus the tool schemas to the model, catches the tool call the
model emits (in whatever format it emits it), runs the tool, feeds the result
back, and repeats until the model answers in plain text. There is no regex
intent matching and no hardcoded command table — the LLM does the mapping, so
the same tools work for "nuke my temp files" and "wipe /tmp" alike.

The Python client has two modes: run `vidocli` bare for a full-screen TUI, or
pass a task for a one-shot run. The Node client is one-shot only: it has the
same parser and tools, but no TUI and no `~/tools` context reads.

| File | Runtime | Dependencies |
| --- | --- | --- |
| `vidocli` | POSIX shell | launcher — starts `vidocli.py` |
| `vidocli.py` | Python 3 | none (stdlib `urllib.request`) |
| `vidocli_tui.py` | Python 3 | none (stdlib `curses`) |
| `skills/*.md` | — | skills offered by the `/` menu |
| `vidocli.mjs` | Node 18+ | none (built-in `node:http`) |
| `test_parser.py` | Python 3 | none (`unittest`) |

## Install a global command (no dependencies)

The application lives in `/root/tools/vidocli` and runs as-is; there is nothing
to `pip install` or `npm install`. The `vidocli` launcher resolves its own real
path, so it starts `vidocli.py` correctly no matter which directory you call it
from. Put it on `PATH` once with a symlink:

```sh
# system-wide (what this machine uses)
ln -sf /root/tools/vidocli/vidocli /usr/local/bin/vidocli

# or, for the current user only
mkdir -p ~/.local/bin
ln -sf /root/tools/vidocli/vidocli ~/.local/bin/vidocli
```

`/usr/local/bin` and `~/.local/bin` are normally already on `PATH`. If yours is
not, add it to `~/.bashrc` or `~/.zshrc`:

```sh
export PATH="$HOME/.local/bin:$PATH"
```

Verify the install, then call it from any directory:

```sh
command -v vidocli        # /usr/local/bin/vidocli or ~/.local/bin/vidocli
cd /tmp
vidocli "what files are in this folder"
```

If you move the application directory, re-point the symlink at the launcher's
new location. `./vidocli.py` and `node vidocli.mjs` also work directly, without
the global command.

The server must already be running:

```sh
LD_LIBRARY_PATH=/opt/llama-b13026 /opt/llama-b13026/llama-server \
  -m /root/models/qwen-coder-1.5b-abliterated-Q4_K_M.gguf \
  -c 3500 -t 4 --host 127.0.0.1 --port 6666 --jinja
```

Configuration is at the top of both clients: `SERVER_URL`, `MODEL_ID`,
`WORKSPACE`, `MAX_STEPS`, `REQUEST_TIMEOUT`, `TOOL_OUTPUT_MAX`,
`SHELL_TIMEOUT`, plus the Python-only `TOOLS_DIR` and `SKILLS_DIR`.
`WORKSPACE` is the directory you launch from (`os.getcwd()` /
`process.cwd()`), so `cd` into the folder you want the agent to work on.
Relative tool paths resolve there; absolute paths may also read `~/tools`
(`TOOLS_DIR`) for context, but writes and shell commands stay in the workspace.
`SKILLS_DIR` defaults to `skills/` next to the client.

The Node client uses `node:http` instead of `fetch` on purpose: Node's built-in
`fetch` (undici) rejects port `6666` as a forbidden port, so `fetch` would fail
with `TypeError: fetch failed` before the request is sent.

## Interactive TUI

Run `vidocli` with no arguments in a terminal (stdin and stdout must be a TTY):

```sh
cd ~/project
vidocli
```

The top pane is scrollback, the `›` line is the input, and the status line
shows the workspace, model, idle/working state, queue depth and active skill.
Plain-text replies stream into the pane as they generate. While a tool call is
generating, the raw JSON stays hidden and the status line shows
`working · gen N chars` so long generations still show progress. After each
model turn a stats line is added to the scrollback and the latest is repeated
in the right side of the status line, e.g. `turn 3 · 847p · 18g · 5.9t/s · 2.8s`
(`p` = prompt tokens, `g` = generated tokens). Esc cancels the running task and
drops queued prompts.

| Key | Action |
| --- | --- |
| Enter | send the prompt, or apply the highlighted skill |
| `/` | open the skills menu |
| ↑ / ↓ | history in the input; move in the skills menu |
| ← / → | move the cursor in the input |
| Home / End | jump to start / end |
| Backspace / Del | edit |
| Esc | close the menu, or cancel the running task and drop queued prompts |
| Ctrl-C | quit |

**Prompt queue.** Prompts are queued. Press Enter on another prompt while the
agent is working and it runs next; the status line shows `queued N` and
`working`, and the worker keeps going until the queue is empty. While prompts
wait, the hint line shows a compact numbered list (first three, then `+N more`).
Esc cancels the in-flight task and drops everything still waiting in the queue.
`/clear` drops only the waiting prompts and leaves the active task running.

**Skills.** Every `skills/*.md` file appears in the `/` menu, navigated with
↑/↓ and applied with Enter. The skill's body is attached to the next prompt
only, and the status line shows `skill <name>` until you send it. Skills are
plain markdown; the first non-empty line becomes the menu description. Add a
file to `skills/` and it is available on the next start.

**Tools context.** While the agent works in your project, it can read files and
applications under `~/tools` with absolute paths for context. That tree is
read-only; `write_file` and `run_shell` stay inside the current workspace.

A `run_shell` call raises `RUN: <cmd>  [y]es / [n]o` on the bottom line; only
`y` executes it. Set `VIDOCLI_AUTO_APPROVE=1` to skip the prompt for trusted
sessions (see Safety). The Node client does not include the TUI; it stays
one-shot.

## One-shot usage

Pass a task instead of starting the TUI:

```sh
cd ~/project
vidocli "what files are in this folder"                          # [safe]
vidocli "find the biggest file in this directory"                # [safe]
vidocli "write a readme that says 'hello world' in 3 languages"  # [safe: writes only]
vidocli "make a python script that prints the date and run it"   # [supervised: runs shell]
vidocli "clean up any .pyc files in this folder"                 # [supervised: runs shell]
vidocli "nuke my temp files"                                     # [supervised: runs shell]

node vidocli.mjs "list the python files here and tell me what they do"      # [safe]
node vidocli.mjs "make hello.py that prints hi, then run it"                # [supervised]
```

The task is the remaining argv joined with spaces. Exit codes: `0` success
(the model answered, or `MAX_STEPS` was reached), `1` usage error (including
bare `vidocli` without a TTY), `2` hard failure (unreachable server, timeout,
non-JSON response, bad model ID).

Every step is printed so you can follow along:

```
[1] list_dir({"path": "."})
    -> README.md
       a.py
>> I found README.md and a.py in the current directory.
```

Set `AGENT_DEBUG=1` to dump the model's raw `content` before parsing:

```sh
AGENT_DEBUG=1 vidocli "what files are here"
```

## Tolerant parser

The 1.5B model often ignores the `<tool_call>` template and wraps the call in a
markdown fence instead. `parse_tool_call` accepts all of these, in this order:

1. **Explicit tag**

   ```
   <tool_call>{"name": "list_dir", "arguments": {"path": "."}}</tool_call>
   ```

2. **Fenced code block** — any language tag or none

   ````
   ```json
   {"name": "list_dir", "arguments": {"path": "."}}
   ```
   ````

3. **Bare JSON** — the whole reply is
   `{"name": "list_dir", "arguments": {"path": "."}}`

4. **Native `message.tool_calls`** — if the server already parsed the call into
   OpenAI tool-call objects, the first one is used.

Consecutive calls in one reply are accepted too: several `<tool_call>` blocks,
a JSON array, or concatenated bare JSON objects. They run in order and all of
their results are fed back together.

A reply made only of tool JSON that cannot be parsed is never shown as the
final answer; the agent nudges the model to retry instead. A call to a
non-existent `answer`/`respond`/`reply` tool is treated as speech and printed
as plain text. Arguments may be an object or a JSON-encoded string; whitespace
and newlines around the JSON do not matter.

Run the unit tests:

```sh
python3 test_parser.py    # 14 cases: tag, fence, bare, batch, plain text, native
```

## Adding a tool

Two edits in `vidocli.py` (and the same two in `vidocli.mjs`):

1. Add a schema to the `TOOLS` list:

   ```python
   {
       "type": "function",
       "function": {
           "name": "count_lines",
           "description": "Count the lines in a text file.",
           "parameters": {
               "type": "object",
               "properties": {"path": {"type": "string"}},
               "required": ["path"],
           },
       },
   }
   ```

2. Add a branch in `run_tool`:

   ```python
   if name == "count_lines":
       path = _resolve(arguments["path"])
       with open(path, "r", errors="replace") as handle:
           return "%d lines" % sum(1 for _ in handle)
   ```

Raise an exception for bad input; `run_tool` converts it to an `ERROR: ...`
string that the model can react to. Keep new paths inside the workspace by
going through `_resolve` / `resolvePath` (the realpath check).

## Safety

- `run_shell` always shows the command before running it: `⚠️  RUN: <cmd>` /
  `approve? [y/N]` on stdin in one-shot mode, or `RUN: <cmd>  [y]es / [n]o` on
  the TUI's bottom line. Only `y` executes. Anything else returns
  `user rejected` as the tool result, and the model can adapt.
- `VIDOCLI_AUTO_APPROVE=1` (also `true`/`yes`) skips the shell prompt and runs
  every command. It is meant for container/scratch work, not a normal shell.
- `write_file` and `list_dir`/`read_file` do not prompt: files are recoverable,
  shell commands are not (by design).
- Tool paths are realpath-checked: relative paths and writes stay under
  `WORKSPACE`, reads may use `~/tools`, and `..`/symlink escapes return
  `ERROR: path escapes workspace: ...`.
- `run_shell` has a 30s timeout and its output is truncated to
  `TOOL_OUTPUT_MAX` characters.

## Known limits

- The 1.5B model makes roughly one wrong tool call per three-step task. The
  parser tolerates format errors, not bad intent.
- `MAX_STEPS = 12` caps runaway loops; when hit, the agent prints
  `⚠️  hit max steps without finishing` and exits `0`.
- At ~7 t/s generation, a three-step task takes roughly 30–60s.
- Placeholder replies such as `NO tool call` (and empty replies) are not echoed.
  The agent retries once with a nudge, then reports `model returned no answer`
  if the model still has nothing to say.
- The TUI is Python-only and needs a real terminal; `vidocli.mjs` remains
  one-shot, and piped stdin falls back to the usage error.
- If a task stalls, rerun with `AGENT_DEBUG=1` to see the raw model output and
  extend the parser or tighten the system prompt.
- No parallel tool calls, no conversation persistence across
  runs, no retry logic — all intentional.

## Swapping models

Edit `MODEL_ID` at the top of both clients and restart `llama-server` with the
new `-m` path (keep `--jinja` so the chat template and tool schemas work).
