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
const MAX_STEPS = 6;
const REQUEST_TIMEOUT = 120; // seconds
const TOOL_OUTPUT_MAX = 4000; // chars, truncate with "...[truncated]"
const SHELL_TIMEOUT = 30; // seconds per run_shell call
const READ_FILE_MAX = 8000; // chars returned by read_file
const AGENT_DEBUG = process.env.AGENT_DEBUG === "1";

const SYSTEM_PROMPT = `You are a terminal agent. The human speaks in plain English. Figure out what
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

export function parseToolCall(content) {
  if (typeof content !== "string" || !content.trim()) return null;

  let match = content.match(/<tool_call>\s*(\{[\s\S]*?\})\s*<\/tool_call>/);
  if (match) {
    const call = decode(match[1]);
    if (call) return call;
  }

  match = content.match(/```[A-Za-z0-9_+.-]*\s*(\{[\s\S]*?\})\s*```/);
  if (match) {
    const call = decode(match[1]);
    if (call) return call;
  }

  try {
    return normalizeCall(JSON.parse(content.trim()));
  } catch {
    return null;
  }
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
        return `ERROR: unknown tool '${name}'`;
    }
  } catch (error) {
    return `ERROR: ${error && error.message ? error.message : error}`;
  }
}

// ---------------------------------------------------------------------------
// SERVER
// ---------------------------------------------------------------------------
function callModel(messages) {
  const payload = JSON.stringify({
    model: MODEL_ID,
    messages,
    tools: TOOLS,
    tool_choice: "auto",
    // Default temperature (0.8) makes the 1.5B model invent writes on
    // read-only tasks; a low value keeps tool choice closer to the request.
    temperature: 0.2,
    stream: false,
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

export function cleanAnswer(content) {
  let text = String(content || "").trim();
  text = text.replace(/^[✅✔☑\ufe0f\s]+/, "");
  if (!text || NO_ANSWER.test(text)) return "";
  return text;
}

function preview(text, limit = 200) {
  return truncate(text, limit).replace(/\n/g, "\n    ");
}

async function main(argv) {
  const task = argv.slice(2).join(" ").trim();
  if (!task) {
    console.error('usage: vidocli "<natural language task>"  (or: node vidocli.mjs "...")');
    return 1;
  }

  const messages = [
    { role: "system", content: SYSTEM_PROMPT },
    { role: "user", content: task },
  ];

  let nudged = false;
  for (let step = 0; step < MAX_STEPS; step += 1) {
    let message;
    try {
      message = await callModel(messages);
    } catch (error) {
      if (error instanceof AgentError) {
        console.error(`ERROR: ${error.message}`);
        return 2;
      }
      throw error;
    }

    const content = message.content || "";
    if (AGENT_DEBUG) {
      console.log(`--- raw model output, step ${step + 1} ---`);
      console.log(content);
      console.log("--- end raw output ---");
    }

    const call =
      parseToolCall(content) || callFromNativeToolCalls(message);

    if (!call) {
      const answer = cleanAnswer(content);
      if (answer) {
        console.log("✅ " + answer);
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

    console.log(
      `[${step + 1}] ${call.name}(${JSON.stringify(call.arguments)})`
    );
    const result = await runTool(call.name, call.arguments);
    console.log("    -> " + preview(result));

    messages.push({
      role: "assistant",
      content: content || JSON.stringify(call),
    });
    messages.push({
      role: "user",
      content: `<tool_response>\n${result}\n</tool_response>`,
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
