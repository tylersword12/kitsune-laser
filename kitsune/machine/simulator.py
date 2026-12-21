"""
A tiny fake GRBL 1.1 that speaks the serial protocol well enough to develop and
test the app without a laser attached. Select port "SIMULATOR" in the app.

It parses G0/G1/$J moves, tracks position, applies a fake per-line delay so jobs
take time, and answers '?' with realistic status reports.
"""
from __future__ import annotations

import re
import threading
import time
from collections import deque

WORD_RE = re.compile(r"([A-Z])([-+]?\d*\.?\d+)")


class SimulatedGrbl:
    def __init__(self, line_delay: float = 0.002):
        self.line_delay = line_delay
        self._out = deque()
        self._lock = threading.Lock()
        self._rx = b""
        self.pos = [0.0, 0.0, 0.0]
        self.wco = [0.0, 0.0, 0.0]
        self.state = "Idle"
        self.feed = 0.0
        self.s = 0.0
        self.absolute = True
        self.hold = False
        self.alarm = False
        self.received: list[str] = []      # every line, for tests
        self._planner = deque()
        self.settings = {0: "10", 1: "25", 2: "0", 3: "0", 4: "0", 5: "0", 6: "0", 10: "1", 11: "0.010",
                         12: "0.002", 13: "0", 20: "0", 21: "0", 22: "1", 23: "0", 24: "25.000", 25: "500.000",
                         26: "250", 27: "1.000", 30: "1000", 31: "0", 32: "1", 100: "80.000", 101: "80.000",
                         102: "250.000", 110: "6000.000", 111: "6000.000", 112: "500.000", 120: "1000.000",
                         121: "1000.000", 122: "10.000", 130: "400.000", 131: "400.000", 132: "200.000"}
        self._closed = False
        self._push("Grbl 1.1h ['$' for help] (simulator)")
        threading.Thread(target=self._exec_loop, daemon=True).start()

    # pyserial-like API ---------------------------------------------------
    def write(self, data: bytes):
        for b in data:
            c = bytes([b])
            if c == b"?":
                self._push(self._status())
            elif c == b"!":
                self.hold = True
                self.state = "Hold:0"
            elif c == b"~":
                self.hold = False
            elif c == b"\x18":
                with self._lock:
                    self._planner.clear()
                self.hold = False
                self.state = "Idle"
                self._push("Grbl 1.1h ['$' for help] (simulator)")
            elif c == b"\x85":
                with self._lock:
                    self._planner.clear()
            elif c == b"\n":
                line = self._rx.decode(errors="replace").strip()
                self._rx = b""
                if line:
                    with self._lock:
                        self._planner.append(line)
            elif c != b"\r":
                self._rx += c
        return len(data)

    def read(self, n: int = 1) -> bytes:
        deadline = time.time() + 0.05
        while time.time() < deadline:
            with self._lock:
                if self._out:
                    data = b""
                    while self._out and len(data) < n:
                        data += self._out.popleft()
                    return data
            time.sleep(0.002)
        return b""

    def close(self):
        self._closed = True

    def reset_input_buffer(self):
        with self._lock:
            self._out.clear()

    # internals -----------------------------------------------------------
    def _push(self, text: str):
        with self._lock:
            self._out.append((text + "\r\n").encode())

    def _status(self) -> str:
        p = self.pos
        return (f"<{self.state}|MPos:{p[0]:.3f},{p[1]:.3f},{p[2]:.3f}"
                f"|FS:{self.feed:.0f},{self.s:.0f}|WCO:{self.wco[0]:.3f},{self.wco[1]:.3f},{self.wco[2]:.3f}>")

    def _exec_loop(self):
        while not self._closed:
            if self.hold:
                time.sleep(0.01)
                continue
            with self._lock:
                line = self._planner.popleft() if self._planner else None
            if line is None:
                if not self.state.startswith("Hold") and not self.state.startswith("Alarm"):
                    self.state = "Idle"
                time.sleep(0.005)
                continue
            self.received.append(line)
            reply = self._execute(line)
            time.sleep(self.line_delay)
            self._push(reply)

    def _execute(self, line: str) -> str:
        up = line.upper()
        if up.startswith("$J="):
            up = up[3:]
            self.state = "Jog"
            words = dict(WORD_RE.findall(up.replace(" ", "")))
            rel = "G91" in up
            for i, ax in enumerate("XYZ"):
                if ax in words:
                    v = float(words[ax])
                    self.pos[i] = self.pos[i] + v if rel else v + self.wco[i]
            return "ok"
        if up == "$H":
            self.state = "Home"
            time.sleep(0.3)
            self.pos = [0.0, 0.0, 0.0]
            self.state = "Idle"
            return "ok"
        if up.startswith("$"):
            if up == "$$":
                for k in sorted(self.settings):
                    self._push(f"${k}={self.settings[k]}")
            elif up == "$I":
                self._push("[VER:1.1h.20190825:SIMULATOR]")
                self._push("[OPT:VZL,15,128]")
            elif "=" in up and up[1:].split("=")[0].isdigit():
                k, v = up[1:].split("=", 1)
                self.settings[int(k)] = v
            return "ok"
        if up.startswith("G10"):
            words = dict(WORD_RE.findall(up.replace(" ", "")))
            if words.get("L") == "20":
                for i, ax in enumerate("XYZ"):
                    if ax in words:
                        self.wco[i] = self.pos[i] - float(words[ax])
            elif words.get("L") == "2":
                for i, ax in enumerate("XYZ"):
                    if ax in words:
                        self.wco[i] = float(words[ax])
            return "ok"
        if "BADCMD" in up:
            return "error:20"
        words = WORD_RE.findall(up.replace(" ", ""))
        for letter, val in words:
            v = float(val)
            if letter == "G":
                if v == 90: self.absolute = True
                elif v == 91: self.absolute = False
                elif v in (0, 1): self.state = "Run"
            elif letter in "XYZ":
                i = "XYZ".index(letter)
                self.pos[i] = (v + self.wco[i]) if self.absolute else self.pos[i] + v
            elif letter == "F":
                self.feed = v
            elif letter == "S":
                self.s = v
        return "ok"
