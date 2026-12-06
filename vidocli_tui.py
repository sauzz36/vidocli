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
    "/clear": "drop queued prompts",
    "/quit": "exit vidocli",
}

MENU_HINT = "↑↓ choose · Enter apply · Esc cancel"
INPUT_HINT = "Enter send · / skills · ↑↓ history · ←→ edit · Ctrl-C quit"

BANNER = [
    "██╗   ██╗  ██████╗██╗     ██╗",
    "██║   ██║ ██╔════╝██║     ██║",
    "██║   ██║ ██║     ██║     ██║",
    "╚██╗ ██╔╝ ██║     ██║     ██║",
    " ╚████╔╝  ╚██████╗███████╗██║",
    "  ╚═══╝    ╚═════╝╚══════╝╚═╝",
]

# Blue (top) to orange (bottom), one color per banner row.
GRADIENT_START = (40, 110, 255)
GRADIENT_END = (255, 130, 10)
TAGLINE = "natural-language terminal agent for llama.cpp"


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


def xterm_color(red, green, blue):
    """Map an RGB triplet to the nearest xterm-256 color cube index."""

    def level(value):
        if value < 48:
            return 0
        if value < 115:
            return 1
        return min(5, (value - 35) // 40)

    return 16 + 36 * level(red) + 6 * level(green) + level(blue)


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
        self.cancel_event = None
        self.status = ""
        self.draft = ""
        self.draft_visible = False
        self.draft_chars = 0
        self.turn_stats = ""
        self.alive = True
        self.use_color = False
        self.green_attr = curses.A_BOLD
        self.gradient_steps = 2
        self.background = -1
        self.pair_cache = {}
        self.next_pair = 2  # pair 1 is reserved for the green response marker

        self.prompts = queue.Queue()
        self.queue_preview = []
        self.events = queue.Queue()
        self.worker = threading.Thread(target=self._work, daemon=True)
        self.worker.start()

    # ------------------------------------------------------------------ loop
    def run(self):
        curses.cbreak()
        curses.noecho()
        self._init_colors()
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
        if self.cancel_event is not None:
            self.cancel_event.set()
        if self.approval is not None:
            _, event, box = self.approval
            box["ok"] = False
            event.set()
            self.approval = None
        self.prompts.put(None)

    def _init_colors(self):
        if not curses.has_colors():
            return
        try:
            curses.start_color()
        except curses.error:
            return
        try:
            curses.use_default_colors()
            self.background = -1
        except curses.error:
            self.background = 0
        self.use_color = True
        try:
            curses.init_pair(1, curses.COLOR_GREEN, self.background)
            self.green_attr = curses.color_pair(1) | curses.A_BOLD
        except curses.error:
            pass
        # One pair per gradient step; keep well inside COLOR_PAIRS.
        self.gradient_steps = max(2, min(240, curses.COLOR_PAIRS - 2))

    def _cell_attr(self, fraction):
        """Return a cached color pair for one cell's gradient position."""
        if not self.use_color:
            return curses.A_BOLD
        fraction = max(0.0, min(1.0, fraction))
        step = int(round(fraction * (self.gradient_steps - 1)))
        cached = self.pair_cache.get(step)
        if cached is not None:
            return cached
        if self.next_pair >= curses.COLOR_PAIRS or self.next_pair >= 256:
            return curses.A_BOLD
        position = step / max(1, self.gradient_steps - 1)
        red, green, blue = (
            int(GRADIENT_START[channel]
                + (GRADIENT_END[channel] - GRADIENT_START[channel]) * position)
            for channel in range(3)
        )
        if curses.COLORS >= 256:
            color = xterm_color(red, green, blue)
        else:
            palette = [
                curses.COLOR_BLUE,
                curses.COLOR_CYAN,
                curses.COLOR_YELLOW,
                curses.COLOR_RED,
            ]
            color = palette[min(len(palette) - 1, int(position * len(palette)))]
        try:
            curses.init_pair(self.next_pair, color, self.background)
        except curses.error:
            return curses.A_BOLD
        attr = curses.color_pair(self.next_pair) | curses.A_BOLD
        self.pair_cache[step] = attr
        self.next_pair += 1
        return attr

    def _banner_lines(self, width):
        return BANNER if width >= 30 else ["vidocli"]

    def _welcome(self):
        self.lines = [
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
            item = self.prompts.get()
            if item is None:
                return
            prompt, cancel = item
            self.cancel_event = cancel
            self.events.put(("start",))
            try:
                rc = self.run_task(
                    prompt,
                    lambda kind, *args: self.events.put((kind,) + args),
                    self._approve,
                    stream=True,
                    cancel=cancel,
                )
            except Exception as exc:  # keep the UI alive on client bugs
                self.events.put(("error", str(exc)))
                rc = 2
            self.events.put(("done", rc))
            self.cancel_event = None

    def _approve(self, cmd):
        if os.environ.get("VIDOCLI_AUTO_APPROVE", "").lower() in ("1", "true", "yes"):
            self.events.put(("info", "▶ auto-approved: " + cmd))
            return True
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
                self._clear_draft()
                self.lines.append("[%s] %s(%s)" % (step, name, arguments))
            elif kind == "delta":
                self.draft += event[1]
                self.draft_chars = len(self.draft)
                if event[2]:
                    self.draft_visible = True
            elif kind == "turn":
                _, step, usage, timings, elapsed = event
                self.turn_stats = self._turn_stats(step, usage, timings, elapsed)
                self.lines.append("    · " + self.turn_stats)
            elif kind == "result":
                self._block("    -> ", event[1])
            elif kind == "final":
                self._clear_draft()
                if event[1]:
                    self._block(">> ", event[1])
            elif kind == "retry":
                self.status = "model gave no answer — retrying"
            elif kind == "empty":
                self._block("⚠️  ", "model returned no answer")
            elif kind == "cancelled":
                self._clear_draft()
                self.lines.append("⚠️  cancelled")
            elif kind == "error":
                self._block("ERROR: ", event[1])
            elif kind == "maxsteps":
                self.lines.append("⚠️  hit max steps without finishing")
            elif kind == "debug":
                self.lines.append("--- raw model output ---")
                self.lines.extend(str(event[1]).splitlines())
                self.lines.append("--- end raw output ---")
            elif kind == "info":
                self.lines.append(str(event[1]))
            elif kind == "start":
                self.queued = max(0, self.queued - 1)
                if self.queue_preview:
                    self.queue_preview.pop(0)
                self.running += 1
                self._clear_draft()
                self.turn_stats = ""
            elif kind == "done":
                self.running = max(0, self.running - 1)
                self._clear_draft()
            elif kind == "approve":
                self.approval = (event[1], event[2], event[3])
            if len(self.lines) > 1000:
                del self.lines[: len(self.lines) - 1000]

    def _turn_stats(self, step, usage, timings, elapsed):
        prompt_tokens = usage.get("prompt_tokens") or 0
        generated = usage.get("completion_tokens") or 0
        speed = timings.get("predicted_per_second")
        if not speed and generated and elapsed:
            speed = generated / elapsed
        parts = ["turn %d" % step]
        if prompt_tokens:
            parts.append("%dp" % prompt_tokens)
        if generated:
            parts.append("%dg" % generated)
        if speed:
            parts.append("%.1ft/s" % speed)
        parts.append("%.1fs" % elapsed)
        return " · ".join(parts)

    def _clear_draft(self):
        self.draft = ""
        self.draft_visible = False
        self.draft_chars = 0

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

        state = "working" if self.running else "idle"
        if self.running and self.draft_chars and not self.draft_visible:
            state += " · gen %d chars" % self.draft_chars
        status = " vidocli  %s  |  %s  |  %s" % (
            self.workspace,
            state,
            self.model_name,
        )
        if self.queued:
            status += "  |  queued %d" % self.queued
        if self.skill:
            status += "  |  skill %s" % self.skill["name"]
        if self.turn_stats and len(self.turn_stats) + 12 < width:
            left_width = width - 2 - len(self.turn_stats)
            self._put(
                0,
                0,
                status[:left_width].ljust(left_width),
                curses.A_REVERSE,
            )
            self._put(
                0,
                left_width + 1,
                self.turn_stats,
                curses.A_REVERSE,
            )
        else:
            self._put(0, 0, status.ljust(width - 1)[: width - 1], curses.A_REVERSE)

        banner = self._banner_lines(width)
        banner_width = max(len(line) for line in banner)
        left = max(0, (width - banner_width) // 2)
        row = 1
        for index, line in enumerate(banner):
            for column, char in enumerate(line):
                if char == " ":
                    continue
                fraction = 0.7 * (column / max(1, banner_width - 1)) + 0.3 * (
                    index / max(1, len(banner) - 1)
                )
                self._put(row, left + column, char, self._cell_attr(fraction))
            row += 1
        if width >= len(TAGLINE) + 2:
            self._put(row, (width - len(TAGLINE)) // 2, TAGLINE, curses.A_DIM)
            row += 1
        row += 1

        area = height - 2 - row
        wrapped = []
        for line in self.lines:
            wrapped.extend(wrap(line, width - 2))
        display = list(wrapped)
        if self.draft_visible and self.draft:
            display.extend(wrap(self.draft.rstrip(), width - 2))
        visible = display[-area:] if area > 0 else []
        base = len(display) - len(visible)
        for offset, line in enumerate(visible):
            if base + offset >= len(wrapped):
                self._put(row + offset, 1, line, curses.A_DIM)
            elif line.startswith(">> "):
                self._put(row + offset, 1, ">>", self.green_attr)
                self._put(row + offset, 4, line[3:])
            else:
                self._put(row + offset, 1, line)

        self._draw_input(height, width)
        self._draw_hint(height, width)
        if self.menu:
            self._draw_menu(height, width)
        self._place_cursor(height, width)

        scr.refresh()

    def _draw_input(self, height, width):
        # Leave one spare cell so the cursor can sit after the last character.
        avail = max(1, width - 4)
        if self.cursor < self.view_start:
            self.view_start = self.cursor
        if self.cursor - self.view_start > avail:
            self.view_start = self.cursor - avail
        max_start = max(0, len(self.input) - avail)
        self.view_start = min(self.view_start, max_start)

        self._put(height - 2, 0, "› ", curses.A_BOLD)
        shown = self.input[self.view_start : self.view_start + avail]
        self._put(height - 2, 2, shown)

    def _place_cursor(self, height, width):
        """Put the cursor at the insertion point after all drawing."""
        column = 2 + self.cursor - self.view_start
        try:
            self.scr.move(height - 2, max(0, min(width - 1, column)))
        except curses.error:
            pass

    def _queued_hint(self):
        parts = []
        for index, label in enumerate(self.queue_preview[:3]):
            clean = " ".join(label.split())
            if len(clean) > 32:
                clean = clean[:31] + "…"
            parts.append("%d.%s" % (index + 1, clean))
        text = "queued %d: %s" % (len(self.queue_preview), " · ".join(parts))
        if len(self.queue_preview) > 3:
            text += " · +%d more" % (len(self.queue_preview) - 3)
        return text

    def _draw_hint(self, height, width):
        if self.approval is not None:
            text = "RUN: %s   [y]es / [n]o" % self.approval[0]
            self._put(height - 1, 1, text[: width - 2], curses.A_BOLD)
        elif self.menu:
            self._put(height - 1, 1, MENU_HINT[: width - 2], curses.A_DIM)
        elif self.queue_preview:
            self._put(height - 1, 1, self._queued_hint()[: width - 2], curses.A_DIM)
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
            elif self.running:
                if self.cancel_event is not None:
                    self.cancel_event.set()
                dropped = self._drop_queued()
                self.status = "cancelling…"
                if dropped:
                    self.status += " · dropped %d queued" % dropped
        elif ch in ("\x03", "\x04"):
            if ch == "\x04" and self.input:
                return
            self.alive = False
        elif ch in ("\x7f", "\x08"):
            self._backspace()
        elif ch.isprintable():
            self._insert(ch)

    def _drop_queued(self):
        dropped = 0
        while True:
            try:
                item = self.prompts.get_nowait()
            except queue.Empty:
                break
            if item is None:
                self.prompts.put(None)
                break
            dropped += 1
            self.lines.append("⚠️  dropped queued: " + item[0].splitlines()[0])
        if dropped:
            del self.queue_preview[max(0, len(self.queue_preview) - dropped):]
        self.queued = max(0, self.queued - dropped)
        return dropped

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
            dropped = self._drop_queued()
            if dropped:
                self.status = "dropped %d queued prompt(s)" % dropped
            else:
                self.status = "no queued prompts"
        elif name == "/skills":
            self.menu = True
            self.menu_filter = ""
            self.menu_sel = 0
            self.menu_offset = 0
            self.input = "/"
            self.cursor = 1
        elif name == "/help":
            self._block("", "Enter send · / opens skills · ↑↓ history · ←→ edit")
            self._block("", "Ctrl-C quit · /clear queue · /skills · /help · /quit")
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
        self.queue_preview.append(label)
        self.prompts.put((prompt, threading.Event()))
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
