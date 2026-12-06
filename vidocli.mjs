#!/usr/bin/env node
// vidocli — natural-language terminal agent for a local llama.cpp server.
// Node 18+ ESM, stdlib only.  Uses node:http rather than fetch because
// undici's fetch rejects port 6666 as a "bad port".

import { exec } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import readline from "node:readline";
import { pathToFileURL } from "node:url";

// ---------------------------------------------------------------------------
// CONFIG — edit in place
// ---------------------------------------------------------------------------
const SERVER_URL = "http://127.0.0.1:6666/v1/chat/completions";
const MODEL_ID = "/root/models/qwen-coder-1.5b-abliterated-Q4_K_M.gguf";
const WORKSPACE = process.cwd(); // directory the agent works on (set at launch)
const MAX_STEPS = 12;
const REQUEST_TIMEOUT = 120; // seconds
const TOOL_OUTPUT_MAX = 4000; // chars, truncate with "...[truncated]"
const SHELL_TIMEOUT = 30; // seconds per run_shell call
const READ_FILE_MAX = 8000; // chars returned by read_file
const AGENT_DEBUG = process.env.AGENT_DEBUG === "1";
const AUTO_APPROVE = /^(1|true|yes)$/i.test(
  process.env.VIDOCLI_AUTO_APPROVE || ""
);

const SYSTEM_PROMPT = `You are a terminal agent. The human speaks in plain English. Figure out what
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
· When the task is complete, reply with a one-sentence summary in plain text,
  without a tool block.`;

// ---------------------------------------------------------------------------
// TOOLS — add an entry here and a branch in runTool to add a tool
// ---------------------------------------------------------------------------
const TOOLS = [
  {
    type: "function",
    function: {
      name: "list_dir",
      description:
        "List files and directories inside the workspace. Returns sorted names, one per line.",
      parameters: {
        type: "object",
        properties: {
          path: {
            type: "string",
            description:
              "Directory path relative to the workspace (use '.' for the workspace root).",
          },
        },
        required: ["path"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "read_file",
      description:
        "Read a UTF-8 text file from the workspace. Content is truncated to 8000 characters.",
      parameters: {
        type: "object",
        properties: {
          path: {
            type: "string",
            description: "File path relative to the workspace.",
          },
        },
        required: ["path"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "write_file",
      description:
        "Create or overwrite a file in the workspace. Parent directories are created automatically.",
      parameters: {
        type: "object",
        properties: {
          path: {
            type: "string",
            description: "File path relative to the workspace.",
          },
          content: {
            type: "string",
            description: "Exact text to write to the file.",
          },
        },
        required: ["path", "content"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "run_shell",
      description:
        "Run a shell command in the workspace. The human must approve every command on stdin before it executes.",
      parameters: {
        type: "object",
        properties: {
          cmd: {
            type: "string",
            description: "Shell command line to execute.",
          },
        },
        required: ["cmd"],
      },
    },
  },
];

class AgentError extends Error {}

// ---------------------------------------------------------------------------
// TOLERANT PARSER
// ---------------------------------------------------------------------------
function normalizeCall(value) {
  if (!value || typeof value !== "object" || Array.isArray(value)) return null;
  const name = value.name;
  if (typeof name !== "string" || !name.trim()) return null;
  let args = value.arguments ?? {};
  if (typeof args === "string") {
    try {
      args = JSON.parse(args);
    } catch {
      return null;
    }
  }
  if (args === null) args = {};
  if (typeof args !== "object" || Array.isArray(args)) return null;
  return { name: name.trim(), arguments: args };
}

function decode(blob) {
  try {
    return normalizeCall(JSON.parse(blob));
  } catch {
    return null;
  }
}

function scanJsonCalls(text) {
  const calls = [];
  let index = 0;
  while (index < text.length) {
    while (index < text.length && " \t\r\n,;".includes(text[index])) index += 1;
    if (index >= text.length) break;
    if (text[index] !== "{") return [];
    const start = index;
    let depth = 0;
    let inString = false;
    let escaped = false;
    for (; index < text.length; index += 1) {
      const ch = text[index];
      if (inString) {
        if (escaped) escaped = false;
        else if (ch === "\\") escaped = true;
        else if (ch === '"') inString = false;
      } else if (ch === '"') {
        inString = true;
      } else if (ch === "{") {
        depth += 1;
      } else if (ch === "}") {
        depth -= 1;
        if (depth === 0) {
          index += 1;
          break;
        }
      }
    }
    if (depth !== 0) return [];
    const call = decode(text.slice(start, index));
    if (!call) return [];
    calls.push(call);
  }
  return calls;
}

export function parseToolCalls(content) {
  if (typeof content !== "string" || !content.trim()) return [];

  const tagged = [...content.matchAll(/<tool_call>\s*(\{[\s\S]*?\})\s*<\/tool_call>/g)];
  const fromTags = tagged.map((match) => decode(match[1])).filter(Boolean);
  if (fromTags.length) return fromTags;

  const fenced = [...content.matchAll(/```[A-Za-z0-9_+.-]*\s*([\s\S]*?)\s*```/g)];
  const fromFences = fenced.flatMap((match) => {
    const inner = match[1].trim();
    return inner ? parseToolCalls(inner) : [];
  });
  if (fromFences.length) return fromFences;

  const stripped = content.trim();
  let value;
  try {
    value = JSON.parse(stripped);
  } catch {
    return scanJsonCalls(stripped);
  }
  if (Array.isArray(value)) {
    return value.map(normalizeCall).filter(Boolean);
  }
  const call = normalizeCall(value);
  return call ? [call] : [];
}

export function parseToolCall(content) {
  const calls = parseToolCalls(content);
  return calls.length ? calls[0] : null;
}

export function callFromNativeToolCalls(message) {
  if (!message || typeof message !== "object") return null;
  for (const item of message.tool_calls || []) {
    const fn = (item && item.function) || {};
    const call = normalizeCall({ name: fn.name, arguments: fn.arguments });
    if (call) return call;
  }
  return null;
}

// ---------------------------------------------------------------------------
// TOOL IMPLEMENTATION
// ---------------------------------------------------------------------------
function realpathLoose(target) {
  const tail = [];
  let current = target;
  while (!fs.existsSync(current)) {
    const parent = path.dirname(current);
    if (parent === current) break;
    tail.unshift(path.basename(current));
    current = parent;
  }
  return path.join(fs.realpathSync(current), ...tail);
}

function resolvePath(raw) {
  const root = fs.realpathSync(WORKSPACE);
  const target = realpathLoose(path.resolve(root, String(raw ?? ".")));
  if (target !== root && !target.startsWith(root + path.sep)) {
    throw new Error(`path escapes workspace: ${raw}`);
  }
  return target;
}

function truncate(text, limit) {
  const value = String(text);
  return value.length > limit ? value.slice(0, limit) + "...[truncated]" : value;
}

function toolListDir(args) {
  const target = resolvePath(args.path ?? ".");
  if (!fs.statSync(target).isDirectory()) {
    return `ERROR: not a directory: ${args.path ?? "."}`;
  }
  const names = fs.readdirSync(target).sort();
  return names.length ? names.join("\n") : "(empty directory)";
}

function toolReadFile(args) {
  const target = resolvePath(args.path);
  if (fs.statSync(target).isDirectory()) {
    return `ERROR: is a directory: ${args.path}`;
  }
  return truncate(fs.readFileSync(target, "utf8"), READ_FILE_MAX);
}

function toolWriteFile(args) {
  const target = resolvePath(args.path);
  let content = args.content ?? "";
  if (typeof content !== "string") content = JSON.stringify(content);
  fs.mkdirSync(path.dirname(target), { recursive: true });
  fs.writeFileSync(target, content, "utf8");
  return `wrote ${Buffer.byteLength(content, "utf8")} bytes to ${args.path}`;
}

function approve(cmd) {
  if (AUTO_APPROVE) {
    console.log(`\n▶ AUTO-APPROVE: ${cmd}`);
    return Promise.resolve(true);
  }
  return new Promise((resolve) => {
    const rl = readline.createInterface({
      input: process.stdin,
      output: process.stdout,
    });
    let settled = false;
    const done = (value) => {
      if (settled) return;
      settled = true;
      rl.close();
      resolve(value);
    };
    rl.question(`\n⚠️  RUN: ${cmd}\napprove? [y/N]\n`, (answer) => {
      done(answer.trim() === "y");
    });
    rl.on("close", () => done(false));
  });
}

function runShellCommand(cmd) {
  return new Promise((resolve) => {
    exec(
      cmd,
      {
        cwd: WORKSPACE,
        timeout: SHELL_TIMEOUT * 1000,
        maxBuffer: 10 * 1024 * 1024,
      },
      (error, stdout, stderr) => {
        if (error && error.killed) {
          resolve(`ERROR: command timed out after ${SHELL_TIMEOUT} seconds`);
          return;
        }
        let output = `${stdout || ""}${stderr || ""}`.trim();
        if (!output) {
          const code = error ? error.code : 0;
          output = `(no output, exit code ${code})`;
        }
        resolve(truncate(output, TOOL_OUTPUT_MAX));
      }
    );
  });
}

async function toolRunShell(args) {
  const cmd = args.cmd;
  if (typeof cmd !== "string" || !cmd.trim()) {
    return "ERROR: cmd must be a non-empty string";
  }
  if (!(await approve(cmd))) return "user rejected";
  return runShellCommand(cmd);
}

async function runTool(name, args) {
  try {
    switch (name) {
      case "list_dir":
        return toolListDir(args);
      case "read_file":
        return toolReadFile(args);
      case "write_file":
        return toolWriteFile(args);
      case "run_shell":
        return await toolRunShell(args);
      default:
        return (
          `ERROR: unknown tool '${name}'. Available tools: ${TOOLS.map((tool) => tool.function.name).join(", ")}. ` +
          "To talk to the human, reply in plain text with no tool call."
        );
    }
  } catch (error) {
    return `ERROR: ${error && error.message ? error.message : error}`;
  }
}

// ---------------------------------------------------------------------------
// SERVER
// ---------------------------------------------------------------------------
function callModel(messages, onDelta = null) {
  const payload = JSON.stringify({
    model: MODEL_ID,
    messages,
    tools: TOOLS,
    tool_choice: "auto",
    // Default temperature (0.8) makes the 1.5B model invent writes on
    // read-only tasks; a low value keeps tool choice closer to the request.
    temperature: 0.2,
    stream: Boolean(onDelta),
  });
  const url = new URL(SERVER_URL);

  return new Promise((resolve, reject) => {
    let timedOut = false;
    const request = http.request(
      {
        hostname: url.hostname,
        port: url.port,
        path: url.pathname + url.search,
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Content-Length": Buffer.byteLength(payload),
        },
      },
      (response) => {
        if (onDelta) {
          let buffer = "";
          let raw = "";
          const parts = [];
          const natives = {};
          response.setEncoding("utf8");
          const handleLine = (line) => {
            line = line.trim();
            if (!line.startsWith("data:")) return;
            const data = line.slice(5).trim();
            if (data === "[DONE]") return;
            let event;
            try {
              event = JSON.parse(data);
            } catch {
              return;
            }
            const choice = event.choices && event.choices[0];
            const delta = (choice && choice.delta) || {};
            if (delta.content) {
              parts.push(delta.content);
              onDelta(delta.content);
            }
            for (const toolCall of delta.tool_calls || []) {
              const index = toolCall.index || 0;
              if (!natives[index]) {
                natives[index] = { id: "", name: "", arguments: "" };
              }
              const slot = natives[index];
              if (toolCall.id) slot.id = toolCall.id;
              const fn = toolCall.function || {};
              if (fn.name) slot.name += fn.name;
              if (typeof fn.arguments === "string") slot.arguments += fn.arguments;
              else if (fn.arguments) slot.arguments += JSON.stringify(fn.arguments);
            }
          };
          response.on("data", (chunk) => {
            raw += chunk;
            buffer += chunk;
            let newline;
            while ((newline = buffer.indexOf("\n")) >= 0) {
              handleLine(buffer.slice(0, newline));
              buffer = buffer.slice(newline + 1);
            }
          });
          response.on("end", () => {
            const status = response.statusCode || 0;
            if (status < 200 || status >= 300) {
              reject(new AgentError(`HTTP ${status} from server:\n${raw}`));
              return;
            }
            const message = { content: parts.join("") };
            const keys = Object.keys(natives).sort((a, b) => a - b);
            if (keys.length) {
              message.tool_calls = keys.map((key) => ({
                id: natives[key].id || `call_${key}`,
                type: "function",
                function: {
                  name: natives[key].name,
                  arguments: natives[key].arguments,
                },
              }));
            }
            resolve(message);
          });
          return;
        }

        let body = "";
        response.setEncoding("utf8");
        response.on("data", (chunk) => {
          body += chunk;
        });
        response.on("end", () => {
          const status = response.statusCode || 0;
          if (status < 200 || status >= 300) {
            reject(new AgentError(`HTTP ${status} from server:\n${body}`));
            return;
          }
          let data;
          try {
            data = JSON.parse(body);
          } catch {
            reject(new AgentError(`server returned non-JSON:\n${body}`));
            return;
          }
          const message =
            data && data.choices && data.choices[0] && data.choices[0].message;
          if (!message) {
            reject(new AgentError(`unexpected server response:\n${body}`));
            return;
          }
          resolve(message);
        });
      }
    );

    request.setTimeout(REQUEST_TIMEOUT * 1000, () => {
      timedOut = true;
      request.destroy();
    });
    request.on("error", (error) => {
      if (timedOut) {
        reject(
          new AgentError(
            `request to ${SERVER_URL} timed out after ${REQUEST_TIMEOUT}s`
          )
        );
      } else {
        reject(new AgentError(`cannot reach ${SERVER_URL}: ${error.message}`));
      }
    });
    request.end(payload);
  });
}

// ---------------------------------------------------------------------------
// LOOP
// ---------------------------------------------------------------------------
const NO_ANSWER =
  /^\(?(?:no|none|nothing)[\s_-]*(?:tool[\s_-]*calls?|tools)\)?[.!]?$/i;

const TOOL_JSON = /^\s*[\{\[][\s\S]*"name"\s*:/;
const FENCED_TOOL_JSON = /^\s*```[A-Za-z0-9_+.-]*\s*[\{\[]/;
const TOOL_TAG = /^\s*<tool_call>/;
const ANSWER_NAMES = new Set(["answer", "respond", "reply", "say"]);

export function cleanAnswer(content) {
  let text = String(content || "").trim();
  text = text.replace(/^[✅✔☑\ufe0f\s]+/, "");
  if (!text || NO_ANSWER.test(text) || TOOL_JSON.test(text)) return "";
  if (FENCED_TOOL_JSON.test(text) || TOOL_TAG.test(text)) return "";
  return text;
}

function spokenAnswer(call) {
  if (!ANSWER_NAMES.has(String(call.name).toLowerCase())) return "";
  const args = call.arguments || {};
  for (const key of ["message", "answer", "text", "content"]) {
    if (typeof args[key] === "string" && args[key].trim()) return args[key].trim();
  }
  return "";
}

function marker() {
  return process.stdout.isTTY && !process.env.NO_COLOR
    ? "\x1b[32m>>\x1b[0m "
    : ">> ";
}

function finalLine(text) {
  return marker() + text;
}

function preview(text, limit = 200) {
  return truncate(text, limit).replace(/\n/g, "\n    ");
}

const CREATE_VERB = /\b(create|make|write|build|generate|add|update|edit|modify|refine|fix|change|implement)\b/i;
function taskHint(task) {
  const parts = [];
  if (CREATE_VERB.test(task)) {
    parts.push(
      "(Agent instruction: this task creates or changes files. Read an " +
        "existing file before editing it, then use write_file with the complete " +
        "content. Do not put the file contents in your chat reply.)"
    );
  }
  if (!/\b(run|test|execute|launch|start|verify|demo)\b/i.test(task)) {
    parts.push(
      "(Agent instruction: do not run or test any script unless the request " +
        "explicitly asks for it.)"
    );
  }
  if (!parts.length) return "";
  return "\n\n" + parts.join(" ");
}

async function main(argv) {
  const task = argv.slice(2).join(" ").trim();
  if (!task) {
    console.error('usage: vidocli "<natural language task>"  (or: node vidocli.mjs "...")');
    return 1;
  }

  const messages = [
    { role: "system", content: SYSTEM_PROMPT },
    { role: "user", content: task + taskHint(task) },
  ];

  let nudged = false;
  const completedWrites = new Set();
  const failedCalls = new Set();
  const writeCounts = new Map();
  const completedWritePaths = [];
  let lastRunOutput = "";
  const readPaths = new Set();
  const explicitRun = /\b(run|test|execute|launch|start|verify|demo)\b/i.test(task);
  let streamStarted = false;
  let streamedText = "";
  const printAnswer = (text) => {
    if (streamStarted && streamedText.trim() === text.trim()) {
      process.stdout.write("\n");
    } else {
      console.log(finalLine(text));
    }
    streamStarted = false;
    streamedText = "";
  };
  for (let step = 0; step < MAX_STEPS; step += 1) {
    let message;
    const seen = [];
    let progressShown = false;
    try {
      message = await callModel(messages, (piece) => {
        seen.push(piece);
        const text = seen.join("").trimStart();
        const preview = text.length > 0 && !"{<[`".includes(text[0]);
        if (!preview) {
          if (process.stderr.isTTY) {
            progressShown = true;
            process.stderr.write(
              `\rworking · generating ${seen.join("").length} chars`
            );
          }
          return;
        }
        if (!streamStarted) {
          streamStarted = true;
          streamedText = "";
          process.stdout.write(marker());
        }
        process.stdout.write(piece);
        streamedText += piece;
      });
    } catch (error) {
      if (error instanceof AgentError) {
        console.error(`ERROR: ${error.message}`);
        return 2;
      }
      throw error;
    }

    if (progressShown && process.stderr.isTTY) {
      process.stderr.write("\r\x1b[K");
      progressShown = false;
    }

    const content = message.content || "";
    if (AGENT_DEBUG) {
      console.log(`--- raw model output, step ${step + 1} ---`);
      console.log(content);
      console.log("--- end raw output ---");
    }

    const calls = parseToolCalls(content);
    if (!calls.length) {
      const native = callFromNativeToolCalls(message);
      if (native) calls.push(native);
    }

    if (!calls.length) {
      const answer = cleanAnswer(content);
      if (answer) {
        printAnswer(answer);
        return 0;
      }
      if (!nudged && step + 1 < MAX_STEPS) {
        nudged = true;
        console.error("⚠️  model returned no answer — retrying");
        messages.push({ role: "assistant", content: content || "(no reply)" });
        messages.push({
          role: "user",
          content:
            "Your reply contained no tool call and no answer. Answer the task in plain text, or call a tool.",
        });
        continue;
      }
      console.error("⚠️  model returned no answer");
      return 0;
    }

    const spoken = calls.map(spokenAnswer);
    const realCalls = calls.filter((call, index) => !spoken[index]);
    if (!realCalls.length) {
      const answer = spoken.find(Boolean);
      if (answer) {
        printAnswer(answer);
        return 0;
      }
    }

    const results = [];
    for (let index = 0; index < realCalls.length; index += 1) {
      const call = realCalls[index];
      const label = realCalls.length > 1 ? `${step + 1}.${index + 1}` : `${step + 1}`;
      console.log(`[${label}] ${call.name}(${JSON.stringify(call.arguments)})`);
      const writeKey =
        call.name === "write_file"
          ? JSON.stringify([call.arguments.path, call.arguments.content])
          : null;
      let result;
      const callKey = JSON.stringify([call.name, call.arguments]);
      if (call.name === "write_file") {
        const target = call.arguments.path;
        let exists = false;
        try {
          exists = fs.existsSync(target);
        } catch {
          exists = false;
        }
        if (exists && !readPaths.has(target)) {
          const readResult = await runTool("read_file", { path: target });
          if (!readResult.startsWith("ERROR")) {
            readPaths.add(target);
            result = `ERROR: read ${target} before modifying it. Its current content is:\n${readResult}\nNow modify it with write_file.`;
          } else {
            failedCalls.add(callKey);
            result = `ERROR: could not read ${target} before modifying it.`;
          }
          console.log(`[${label}] -> ${result}`);
          results.push(result);
          continue;
        }
      }
      if (call.name === "run_shell" && !explicitRun) {
        const cmd = call.arguments.cmd || "";
        if (
          /\b(python3?|node|bash|sh|perl|ruby)\s+\S+\.(py|js|sh|pl|rb)\b/i.test(
            cmd
          ) || /\.\/\S+/i.test(cmd)
        ) {
          result =
            "ERROR: the request did not explicitly ask to run or test a script; do not run it.";
          failedCalls.add(callKey);
          console.log(`[${label}] -> ${result}`);
          results.push(result);
          continue;
        }
      }
      if (writeKey !== null) {
        const count = (writeCounts.get(writeKey) || 0) + 1;
        writeCounts.set(writeKey, count);
        if (count > 1) {
          result =
            `ERROR: repeated write_file call for ${call.arguments.path}. Reply with a ` +
            "one-sentence plain-text summary and no tool call.";
          console.log(`[${label}] -> ${result}`);
          results.push(result);
          let summary = "Done.";
          if (completedWritePaths.length) {
            summary = "Done. Wrote: " + completedWritePaths.join(", ") + ".";
          }
          if (lastRunOutput) {
            summary += " Last command output: " + lastRunOutput.slice(0, 160) + ".";
          }
          printAnswer(summary);
          return 0;
        }
      }
      if (writeKey !== null && completedWrites.has(writeKey)) {
        result =
          `already wrote ${call.arguments.path} with this exact content; no change. ` +
          "The task is done — reply with a plain-text summary instead of repeating calls.";
      } else if (failedCalls.has(callKey)) {
        result =
          "ERROR: this exact call already failed this task. Do not repeat it. " +
          "If a needed file is missing, create it with write_file before running it.";
        console.log("    -> " + preview(result));
        results.push(result);
        printAnswer("Task stopped: repeated failing command.");
        return 0;
      } else {
        result = await runTool(call.name, call.arguments);
        if (call.name === "read_file" && !result.startsWith("ERROR")) {
          readPaths.add(call.arguments.path);
        }
        if (writeKey !== null && !result.startsWith("ERROR")) {
          completedWrites.add(writeKey);
          if (!completedWritePaths.includes(call.arguments.path)) {
            completedWritePaths.push(call.arguments.path);
          }
          failedCalls.clear();
        } else if (
          result.startsWith("ERROR") ||
          result.startsWith("user rejected")
        ) {
          failedCalls.add(callKey);
        }
      }
      if (call.name === "run_shell" && !result.startsWith("ERROR")) {
        const lines = result.trim().split(/\n/);
        lastRunOutput = lines.length ? lines[lines.length - 1] : "";
      }
      console.log("    -> " + preview(result));
      results.push(result);
    }

    messages.push({
      role: "assistant",
      content: content || JSON.stringify(realCalls[0]),
    });
    messages.push({
      role: "user",
      content:
        results
          .map((result) => `<tool_response>\n${result}\n</tool_response>`)
          .join("\n") +
        (realCalls.length > 1
          ? "\nAll tool calls above completed. If the task is finished, reply now with one plain-text sentence; do not repeat calls."
          : ""),
    });
  }

  console.log("⚠️  hit max steps without finishing");
  return 0;
}

const invokedDirectly =
  process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href;

if (invokedDirectly) {
  main(process.argv)
    .then((code) => {
      process.exitCode = code;
    })
    .catch((error) => {
      console.error(`ERROR: ${error && error.message ? error.message : error}`);
      process.exitCode = 2;
    });
}
