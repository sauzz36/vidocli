"""vidocli_tui — full-screen terminal UI for the vidocli agent.

Stdlib only (curses).  The UI owns the screen and keyboard; a worker thread
runs queued prompts through vidocli.run_task, so typing/queueing continues
while the model is working.
"""

from __future__ import annotations

import curses
import os
import queue
import threading

COMMANDS = {
    "/help": "show keys and commands",
    "/skills": "open the skills menu",
    "/clear": "clear the scrollback",
    "/quit": "exit vidocli",
}

MENU_HINT = "↑↓ choose · Enter apply · Esc cancel"
INPUT_HINT = "Enter send · / skills · ↑↓ history · ←→ edit · Ctrl-C quit"


def load_skills(directory):
    """Read SKILLS_DIR/*.md into [{"name", "desc", "body"}, ...]."""
    try:
        names = sorted(os.listdir(directory))
    except OSError:
        return []
    skills = []
    for name in names:
        if not name.endswith(".md"):
            continue
        path = os.path.join(directory, name)
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as handle:
                body = handle.read()
        except OSError:
            continue
        desc = ""
        for line in body.splitlines():
            line = line.strip()
            if line:
                desc = line.lstrip("#").strip()
                break
        skills.append(
            {"name": name[:-3], "desc": desc[:70], "body": body.strip()}
        )
    return skills


def wrap(text, width):
    """Wrap one logical line to `width` columns."""
    width = max(1, width)
    out = []
    for raw in str(text).expandtabs(4).split("\n"):
        if not raw:
            out.append("")
            continue
        while len(raw) > width:
            cut = raw.rfind(" ", 0, width + 1)
            if cut <= 0:
                cut = width
            out.append(raw[:cut])
            raw = raw[cut:].lstrip(" ")
        out.append(raw)
    return out


class Tui:
    def __init__(self, screen, run_task, skills_dir, workspace, tools_dir, model_id):
        self.scr = screen
        self.run_task = run_task
        self.skills_dir = skills_dir
        self.workspace = workspace
        self.tools_dir = tools_dir
        self.model_name = os.path.basename(model_id)
        self.skills = load_skills(skills_dir)

        self.lines = []
        self.input = ""
        self.cursor = 0
        self.view_start = 0
        self.history = []
        self.hist_pos = None
        self.draft = ""

        self.menu = False
        self.menu_filter = ""
        self.menu_sel = 0
        self.menu_offset = 0

        self.skill = None
        self.queued = 0
        self.running = 0
        self.approval = None  # (cmd, threading.Event, {"ok": bool})
        self.status = ""
        self.alive = True

        self.prompts = queue.Queue()
        self.events = queue.Queue()
        self.worker = threading.Thread(target=self._work, daemon=True)
        self.worker.start()

    # ------------------------------------------------------------------ loop
    def run(self):
        curses.cbreak()
        curses.noecho()
        self.scr.keypad(True)
        try:
            curses.curs_set(1)
        except curses.error:
            pass
        self.scr.timeout(80)
        self._welcome()

        while self.alive:
            self._drain()
            self._draw()
            try:
                ch = self.scr.get_wch()
            except curses.error:
                continue
            except KeyboardInterrupt:
                break
            self.status = ""
            self._handle_key(ch)

        self._shutdown()
        return 0

    def _shutdown(self):
        if self.approval is not None:
            _, event, box = self.approval
            box["ok"] = False
            event.set()
            self.approval = None
        self.prompts.put(None)

    def _welcome(self):
        self.lines = [
            "vidocli — natural-language terminal agent",
            "workspace: " + self.workspace,
            "read-only context: " + self.tools_dir,
            "skills: " + self.skills_dir,
            "",
            INPUT_HINT,
            "",
        ]

    # ---------------------------------------------------------------- worker
    def _work(self):
        while True:
            prompt = self.prompts.get()
            if prompt is None:
                return
            self.events.put(("start",))
            try:
                rc = self.run_task(
                    prompt,
                    lambda kind, *args: self.events.put((kind,) + args),
                    self._approve,
                )
            except Exception as exc:  # keep the UI alive on client bugs
                self.events.put(("error", str(exc)))
                rc = 2
            self.events.put(("done", rc))

    def _approve(self, cmd):
        event = threading.Event()
        box = {"ok": False}
        self.events.put(("approve", cmd, event, box))
        event.wait()
        return bool(box.get("ok"))

    # ---------------------------------------------------------------- events
    def _drain(self):
        while True:
            try:
                event = self.events.get_nowait()
            except queue.Empty:
                return
            kind = event[0]
            if kind == "call":
                _, step, name, arguments = event
                self.lines.append("[%d] %s(%s)" % (step, name, arguments))
            elif kind == "result":
                self._block("    -> ", event[1])
            elif kind == "final":
                self._block("✅ ", event[1] or "(no answer)")
            elif kind == "error":
                self._block("ERROR: ", event[1])
            elif kind == "maxsteps":
                self.lines.append("⚠️  hit max steps without finishing")
            elif kind == "debug":
                self.lines.append("--- raw model output ---")
                self.lines.extend(str(event[1]).splitlines())
                self.lines.append("--- end raw output ---")
            elif kind == "start":
                self.queued = max(0, self.queued - 1)
                self.running += 1
            elif kind == "done":
                self.running = max(0, self.running - 1)
            elif kind == "approve":
                self.approval = (event[1], event[2], event[3])
            if len(self.lines) > 1000:
                del self.lines[: len(self.lines) - 1000]

    def _block(self, prefix, text):
        lines = str(text).splitlines() or [""]
        self.lines.append(prefix + lines[0])
        for line in lines[1:]:
            self.lines.append("    " + line)

    # ------------------------------------------------------------------ draw
    def _put(self, row, col, text, attr=0):
        try:
            self.scr.addnstr(row, col, text, max(0, self.scr.getmaxyx()[1] - col - 1), attr)
        except curses.error:
            pass

    def _draw(self):
        scr = self.scr
        scr.erase()
        height, width = scr.getmaxyx()
        if height < 6 or width < 20:
            self._put(0, 0, "terminal too small", curses.A_REVERSE)
            scr.refresh()
            return

        status = " vidocli  %s  |  %s  |  %s" % (
            self.workspace,
            self.model_name,
            "working" if self.running else "idle",
        )
        if self.queued:
            status += "  |  queued %d" % self.queued
        if self.skill:
            status += "  |  skill %s" % self.skill["name"]
        self._put(0, 0, status.ljust(width - 1)[: width - 1], curses.A_REVERSE)

        area = height - 3
        wrapped = []
        for line in self.lines:
            wrapped.extend(wrap(line, width - 2))
        for row, line in enumerate(wrapped[-area:] if area > 0 else []):
            self._put(1 + row, 1, line)

        self._draw_input(height, width)
        self._draw_hint(height, width)
        if self.menu:
            self._draw_menu(height, width)

        scr.refresh()

    def _draw_input(self, height, width):
        avail = max(1, width - 3)
        if self.cursor < self.view_start:
            self.view_start = self.cursor
        if self.cursor - self.view_start >= avail:
            self.view_start = self.cursor - avail + 1
        max_start = max(0, len(self.input) - avail + 1)
        self.view_start = min(self.view_start, max_start)

        self._put(height - 2, 0, "› ", curses.A_BOLD)
        shown = self.input[self.view_start : self.view_start + avail]
        self._put(height - 2, 2, shown)
        try:
            self.scr.move(
                height - 2,
                min(width - 2, 2 + self.cursor - self.view_start),
            )
        except curses.error:
            pass

    def _draw_hint(self, height, width):
        if self.approval is not None:
            text = "RUN: %s   [y]es / [n]o" % self.approval[0]
            self._put(height - 1, 1, text[: width - 2], curses.A_BOLD)
        elif self.menu:
            self._put(height - 1, 1, MENU_HINT[: width - 2], curses.A_DIM)
        else:
            text = self.status or INPUT_HINT
            self._put(height - 1, 1, text[: width - 2], curses.A_DIM)

    def _menu_items(self):
        needle = self.menu_filter.lower().strip()
        if not needle:
            return self.skills
        return [s for s in self.skills if s["name"].lower().startswith(needle)]

    def _draw_menu(self, height, width):
        items = self._menu_items()
        top_limit = 8
        visible = min(len(items), top_limit)
        if visible == 0:
            self._put(
                height - 3,
                2,
                "no matching skills in %s" % self.skills_dir,
                curses.A_DIM,
            )
            return
        if self.menu_sel < self.menu_offset:
            self.menu_offset = self.menu_sel
        if self.menu_sel >= self.menu_offset + visible:
            self.menu_offset = self.menu_sel - visible + 1
        top = height - 3 - visible
        for row in range(visible):
            index = self.menu_offset + row
            item = items[index]
            text = (" %-18s %s" % (item["name"], item["desc"]))[: width - 4]
            attr = curses.A_REVERSE if index == self.menu_sel else curses.A_DIM
            self._put(top + row, 2, text.ljust(width - 4), attr)

    # -------------------------------------------------------------- keyboard
    def _handle_key(self, ch):
        if self.approval is not None:
            self._approval_key(ch)
            return
        if isinstance(ch, int):
            self._special_key(ch)
            return
        self._char_key(ch)

    def _special_key(self, ch):
        if ch == curses.KEY_RESIZE:
            return
        if ch in (curses.KEY_ENTER,):
            self._enter()
        elif ch == curses.KEY_UP:
            if self.menu:
                self._move_menu(-1)
            else:
                self._history(-1)
        elif ch == curses.KEY_DOWN:
            if self.menu:
                self._move_menu(1)
            else:
                self._history(1)
        elif ch == curses.KEY_LEFT:
            self.cursor = max(0, self.cursor - 1)
        elif ch == curses.KEY_RIGHT:
            self.cursor = min(len(self.input), self.cursor + 1)
        elif ch == curses.KEY_HOME:
            self.cursor = 0
        elif ch == curses.KEY_END:
            self.cursor = len(self.input)
        elif ch in (curses.KEY_BACKSPACE, 127, 8):
            self._backspace()
        elif ch == curses.KEY_DC:
            self.input = self.input[: self.cursor] + self.input[self.cursor + 1 :]

    def _char_key(self, ch):
        if ch in ("\n", "\r"):
            self._enter()
        elif ch == "\x1b":
            if self.menu:
                self._close_menu()
            elif self.approval is not None:
                pass
        elif ch in ("\x03", "\x04"):
            if ch == "\x04" and self.input:
                return
            self.alive = False
        elif ch in ("\x7f", "\x08"):
            self._backspace()
        elif ch.isprintable():
            self._insert(ch)

    def _insert(self, ch):
        if not self.menu and ch == "/" and not self.input:
            self.menu = True
            self.menu_filter = ""
            self.menu_sel = 0
            self.menu_offset = 0
            self.input = "/"
            self.cursor = 1
            self.hist_pos = None
            return
        self.input = self.input[: self.cursor] + ch + self.input[self.cursor :]
        self.cursor += 1
        self.hist_pos = None
        if self.menu:
            self.menu_filter = self.input[1:]
            self.menu_sel = 0
            self.menu_offset = 0

    def _backspace(self):
        if self.menu:
            self.menu_filter = self.menu_filter[:-1]
        if self.cursor > 0:
            self.input = self.input[: self.cursor - 1] + self.input[self.cursor :]
            self.cursor -= 1
        self.hist_pos = None
        if self.menu and not self.input:
            self.menu = False

    def _move_menu(self, delta):
        items = self._menu_items()
        if not items:
            return
        self.menu_sel = (self.menu_sel + delta) % len(items)

    def _history(self, delta):
        if not self.history:
            return
        if self.hist_pos is None:
            self.draft = self.input
            self.hist_pos = len(self.history)
        self.hist_pos = max(0, min(len(self.history), self.hist_pos + delta))
        if self.hist_pos == len(self.history):
            self.input = self.draft
        else:
            self.input = self.history[self.hist_pos]
        self.cursor = len(self.input)

    # ------------------------------------------------------------------ mode
    def _close_menu(self):
        self.menu = False
        self.menu_filter = ""
        self.input = ""
        self.cursor = 0

    def _enter(self):
        text = self.input.strip()
        if not text:
            return
        if self.menu:
            items = self._menu_items()
            name = text.split()[0]
            if name in COMMANDS:
                self._command(name)
            elif items and self.menu_sel < len(items):
                self.skill = items[self.menu_sel]
                self.status = "skill %s applies to the next prompt" % self.skill["name"]
                self._close_menu()
            else:
                self.status = "no matching skill"
            return
        if text.startswith("/"):
            self._command(text.split()[0])
            return
        self._enqueue(text)

    def _command(self, name):
        self._close_menu()
        if name == "/quit":
            self.alive = False
        elif name == "/clear":
            self.lines = []
            self.status = "scrollback cleared"
        elif name == "/skills":
            self.menu = True
            self.menu_filter = ""
            self.menu_sel = 0
            self.menu_offset = 0
            self.input = "/"
            self.cursor = 1
        elif name == "/help":
            self._block("", "Enter send · / opens skills · ↑↓ history · ←→ edit")
            self._block("", "Ctrl-C quit · /clear · /skills · /help · /quit")
        else:
            self.status = "unknown command: %s" % name

    def _enqueue(self, text):
        label = text
        prompt = text
        if self.skill:
            prompt = "[skill: %s]\n%s\n\nTask: %s" % (
                self.skill["name"],
                self.skill["body"],
                text,
            )
            label = "%s  [skill: %s]" % (text, self.skill["name"])
            self.skill = None
        self.lines.append("› " + label)
        self.history.append(text)
        self.hist_pos = None
        self.queued += 1
        self.prompts.put(prompt)
        self.input = ""
        self.cursor = 0
        self.view_start = 0

    # -------------------------------------------------------------- approval
    def _approval_key(self, ch):
        if isinstance(ch, int):
            return
        cmd, event, box = self.approval
        if ch in ("y", "Y"):
            box["ok"] = True
        elif ch in ("n", "N", "\x1b", "\x03", "\n", "\r"):
            box["ok"] = False
        else:
            return
        event.set()
        self.approval = None
        self.lines.append(("[y] " if box["ok"] else "[n] ") + "run: " + cmd)


def run_tui(run_task, skills_dir, workspace, tools_dir, model_id):
    os.environ.setdefault("ESCDELAY", "25")
    return curses.wrapper(
        lambda screen: Tui(
            screen, run_task, skills_dir, workspace, tools_dir, model_id
        ).run()
    )
