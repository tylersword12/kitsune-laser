"""
GRBL 1.1 serial controller.

Features
- Character-counting streaming (fills GRBL's 128-byte RX buffer for smooth motion)
- Status polling ('?') with parsed machine state / position / feed / spindle
- Realtime commands: feed hold, cycle start, soft reset, jog cancel
- Jogging ($J=), homing ($H), unlock ($X), move-to, set work origin
- Qt-agnostic: emits events through plain callbacks so the GUI (or tests) can subscribe.

All callbacks are invoked from the reader thread. The GUI wraps them in Qt signals
so they are marshalled back onto the UI thread.
"""
from __future__ import annotations

import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

try:
    import serial  # pyserial
    import serial.tools.list_ports
except ImportError:  # pragma: no cover - allows the simulator to work without pyserial
    serial = None

RX_BUFFER_SIZE = 127  # GRBL has 128 bytes; keep one spare

# Realtime command bytes (GRBL 1.1)
RT_STATUS = b"?"
RT_FEED_HOLD = b"!"
RT_CYCLE_START = b"~"
RT_SOFT_RESET = b"\x18"
RT_JOG_CANCEL = b"\x85"

GRBL_ERRORS = {
    1: "G-code word missing letter", 2: "Bad number format", 3: "Invalid $ statement",
    4: "Negative value", 5: "Homing not enabled", 8: "Not idle (command needs Idle state)",
    9: "Locked out during alarm or jog", 10: "Soft limits need homing enabled",
    15: "Jog target exceeds machine travel", 20: "Unsupported G-code command",
    22: "Feed rate not set", 24: "Two commands need the same axis", 33: "Invalid motion target",
}
GRBL_ALARMS = {
    1: "Hard limit triggered — re-home the machine", 2: "Soft limit: target outside travel",
    3: "Reset while in motion — position may be lost, re-home", 4: "Probe fail",
    6: "Homing fail: reset during cycle", 8: "Homing fail: could not clear limit switch",
    9: "Homing fail: limit switch not found",
}

STATUS_RE = re.compile(r"^<([^|>]+)\|(.*)>$")
SETTING_RE = re.compile(r"^\$(\d+)=([-+]?[\d.]+)")


def list_ports() -> list[str]:
    ports = []
    if serial is not None:
        ports = [p.device for p in serial.tools.list_ports.comports()]
    return ports + ["SIMULATOR"]


@dataclass
class MachineStatus:
    state: str = "Disconnected"
    mpos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    wpos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    wco: tuple[float, float, float] = (0.0, 0.0, 0.0)
    feed: float = 0.0
    spindle: float = 0.0
    overrides: tuple[int, int, int] = (100, 100, 100)
    raw: str = ""


@dataclass
class JobProgress:
    total: int = 0
    acked: int = 0
    errors: list[str] = field(default_factory=list)
    started_at: float = 0.0
    running: bool = False

    @property
    def fraction(self) -> float:
        return self.acked / self.total if self.total else 0.0

    @property
    def elapsed(self) -> float:
        return time.time() - self.started_at if self.started_at else 0.0


class LineSource:
    """Job lines from a list or lazily from a file on disk (huge rasters never sit in RAM)."""

    def __init__(self, lines=None, path: str | None = None):
        self._buf: deque[str] = deque()
        self._file = None
        self._iter = None
        if path is not None:
            self._file = open(path, "r")
            self._iter = iter(self._file)
        elif lines is not None:
            self._iter = iter(lines)
        self._fill()

    @staticmethod
    def clean(line: str) -> str:
        return line.split(";")[0].strip()

    def _fill(self):
        while self._iter is not None and len(self._buf) < 256:
            try:
                raw = next(self._iter)
            except StopIteration:
                self._close()
                break
            c = self.clean(raw)
            if c:
                self._buf.append(c)

    def _close(self):
        self._iter = None
        if self._file:
            self._file.close()
            self._file = None

    def __bool__(self):
        if not self._buf:
            self._fill()
        return bool(self._buf)

    def peek(self) -> str:
        return self._buf[0]

    def popleft(self) -> str:
        line = self._buf.popleft()
        if len(self._buf) < 64:
            self._fill()
        return line

    def clear(self):
        self._buf.clear()
        self._close()


def count_job_lines(path: str) -> int:
    n = 0
    with open(path) as f:
        for line in f:
            if LineSource.clean(line):
                n += 1
    return n


class GrblController:
    def __init__(self, status_interval: float = 0.2):
        self.status_interval = status_interval
        self.port = None
        self.status = MachineStatus()
        self.progress = JobProgress()
        self.version = ""

        # callbacks
        self.on_line: Optional[Callable[[str, str], None]] = None   # (direction '<'/'>', text)
        self.on_status: Optional[Callable[[MachineStatus], None]] = None
        self.on_progress: Optional[Callable[[JobProgress], None]] = None
        self.on_job_done: Optional[Callable[[JobProgress], None]] = None
        self.on_alarm: Optional[Callable[[str], None]] = None
        self.on_connection: Optional[Callable[[bool], None]] = None

        self._lock = threading.RLock()
        self._inflight: deque[int] = deque()          # byte lengths of lines awaiting 'ok'
        self._inflight_is_job: deque[bool] = deque()
        self._queue = LineSource([])                  # job lines not yet sent
        self.grbl_settings: dict[int, str] = {}       # filled by '$$' replies
        self.build_info: list[str] = []               # filled by '$I' replies
        self._pending_cmds: deque[str] = deque()      # interactive commands, sent ahead of job lines
        self._stop = threading.Event()
        self._paused = False
        self._threads: list[threading.Thread] = []

    # ------------------------------------------------------------------ connection
    @property
    def connected(self) -> bool:
        return self.port is not None

    def connect(self, port_name: str, baud: int = 115200) -> None:
        if self.connected:
            self.disconnect()
        if port_name == "SIMULATOR":
            from .simulator import SimulatedGrbl
            self.port = SimulatedGrbl()
        else:
            if serial is None:
                raise RuntimeError("pyserial is not installed")
            self.port = serial.Serial(port_name, baud, timeout=0.05, write_timeout=1)
            # Opening the port toggles DTR which resets most Arduino-style boards; give it time.
            time.sleep(1.5)
            self.port.reset_input_buffer()
        self._stop.clear()
        self._inflight.clear()
        self._inflight_is_job.clear()
        self._queue = LineSource([])
        self._pending_cmds.clear()
        self._threads = [
            threading.Thread(target=self._reader_loop, daemon=True, name="grbl-reader"),
            threading.Thread(target=self._writer_loop, daemon=True, name="grbl-writer"),
            threading.Thread(target=self._status_loop, daemon=True, name="grbl-status"),
        ]
        for t in self._threads:
            t.start()
        self._write_raw(b"\r\n\r\n")   # wake up
        self._emit(self.on_connection, True)

    def disconnect(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=1)
        if self.port is not None:
            try:
                self.port.close()
            except Exception:
                pass
        self.port = None
        self.status = MachineStatus()
        self.progress.running = False
        self._emit(self.on_status, self.status)
        self._emit(self.on_connection, False)

    # ------------------------------------------------------------------ commands
    def send(self, line: str) -> None:
        """Queue an interactive command (goes ahead of any streaming job lines)."""
        line = line.strip()
        if not line:
            return
        if line in ("?", "!", "~"):
            self._write_raw(line.encode())
            return
        with self._lock:
            self._pending_cmds.append(line)

    def realtime(self, byte: bytes) -> None:
        self._write_raw(byte)

    def home(self):
        self.send("$H")

    def unlock(self):
        self.send("$X")

    def jog(self, dx: float = 0, dy: float = 0, feed: float = 3000, dz: float = 0) -> None:
        parts = []
        if dx: parts.append(f"X{dx:.3f}")
        if dy: parts.append(f"Y{dy:.3f}")
        if dz: parts.append(f"Z{dz:.3f}")
        if parts:
            self.send(f"$J=G91 G21 {' '.join(parts)} F{feed:.0f}")

    def jog_to(self, x: float, y: float, feed: float = 3000) -> None:
        self.send(f"$J=G90 G21 X{x:.3f} Y{y:.3f} F{feed:.0f}")

    def cancel_jog(self):
        self.realtime(RT_JOG_CANCEL)

    def set_origin_here(self):
        self.send("G10 L20 P1 X0 Y0")

    def clear_origin(self):
        self.send("G10 L2 P1 X0 Y0")

    def fire(self, power_s: float) -> None:
        """Low-power test fire (M3 constant power). Call laser_off() to stop."""
        self.send(f"M3 S{power_s:.0f}")
        self.send("G1 F1000")   # GRBL laser mode only fires during motion in M4; M3 lights while idle on most builds

    def laser_off(self):
        self.send("M5 S0")

    # ------------------------------------------------------------------ jobs
    def run_job(self, lines: Iterable[str]) -> None:
        cleaned = [LineSource.clean(l) for l in lines]
        cleaned = [l for l in cleaned if l]
        with self._lock:
            self._queue = LineSource(cleaned)
            self.progress = JobProgress(total=len(cleaned), started_at=time.time(), running=True)
            self._paused = False
        self._emit(self.on_progress, self.progress)

    def run_job_file(self, path: str) -> None:
        """Stream a G-code file from disk without loading it into memory."""
        total = count_job_lines(path)
        with self._lock:
            self._queue = LineSource(path=path)
            self.progress = JobProgress(total=total, started_at=time.time(), running=True)
            self._paused = False
        self._emit(self.on_progress, self.progress)

    def request_settings(self):
        """Ask for $$ and $I. Results land in self.grbl_settings / self.build_info."""
        self.grbl_settings.clear()
        self.build_info.clear()
        self.send("$$")
        self.send("$I")

    def pause(self):
        self._paused = True
        self.realtime(RT_FEED_HOLD)

    def resume(self):
        self._paused = False
        self.realtime(RT_CYCLE_START)

    def stop(self):
        """Abort: drop queued lines, soft-reset (stops motion and laser immediately)."""
        with self._lock:
            self._queue.clear()
            self._pending_cmds.clear()
            self.progress.running = False
        self.realtime(RT_FEED_HOLD)
        time.sleep(0.15)
        self.realtime(RT_SOFT_RESET)
        with self._lock:
            self._inflight.clear()
            self._inflight_is_job.clear()
        self._emit(self.on_job_done, self.progress)

    # ------------------------------------------------------------------ internals
    def _emit(self, cb, *args):
        if cb:
            try:
                cb(*args)
            except Exception as exc:  # never let UI bugs kill the serial threads
                print("callback error:", exc)

    def _write_raw(self, data: bytes):
        if self.port is None:
            return
        try:
            self.port.write(data)
        except Exception as exc:
            self._emit(self.on_line, "!", f"write failed: {exc}")

    def _writer_loop(self):
        while not self._stop.is_set():
            sent_any = False
            with self._lock:
                line, is_job = None, False
                if self._pending_cmds:
                    line = self._pending_cmds[0]
                elif self.progress.running and not self._paused and self._queue:
                    line, is_job = self._queue.peek(), True
                if line is not None:
                    n = len(line) + 1
                    if sum(self._inflight) + n <= RX_BUFFER_SIZE:
                        (self._pending_cmds if not is_job else self._queue).popleft()
                        self._inflight.append(n)
                        self._inflight_is_job.append(is_job)
                        self._write_raw((line + "\n").encode())
                        sent_any = True
            if sent_any:
                if not is_job:
                    self._emit(self.on_line, ">", line)
            else:
                time.sleep(0.002)

    def _status_loop(self):
        while not self._stop.is_set():
            self._write_raw(RT_STATUS)
            time.sleep(self.status_interval)

    def _reader_loop(self):
        buf = b""
        while not self._stop.is_set():
            try:
                chunk = self.port.read(256) if self.port else b""
            except Exception as exc:
                self._emit(self.on_line, "!", f"read failed: {exc}")
                break
            if not chunk:
                continue
            buf += chunk
            while b"\n" in buf:
                raw, buf = buf.split(b"\n", 1)
                text = raw.decode(errors="replace").strip()
                if text:
                    self._handle_line(text)

    def _ack(self, error: Optional[str] = None):
        with self._lock:
            if not self._inflight:
                return
            self._inflight.popleft()
            was_job = self._inflight_is_job.popleft()
            if was_job:
                self.progress.acked += 1
                if error:
                    self.progress.errors.append(error)
                done = self.progress.running and self.progress.acked >= self.progress.total
                if done:
                    self.progress.running = False
        if was_job:
            if error:
                # Safety: halt on any error inside a job rather than burning a malformed path.
                self.pause()
                self._emit(self.on_alarm, f"Job paused on {error}. Press Stop to abort or Resume to continue.")
            self._emit(self.on_progress, self.progress)
            if done:
                self._emit(self.on_job_done, self.progress)

    def _handle_line(self, text: str):
        if text.startswith("<"):
            self._parse_status(text)
            return
        if text == "ok":
            self._ack()
            return
        self._emit(self.on_line, "<", text)
        m = SETTING_RE.match(text)
        if m:
            self.grbl_settings[int(m.group(1))] = m.group(2)
        elif text.startswith("[VER:") or text.startswith("[OPT:") or text.startswith("[MSG:"):
            self.build_info.append(text)
        if text.startswith("error:"):
            code = int(text.split(":")[1]) if text.split(":")[1].isdigit() else -1
            self._ack(f"{text} ({GRBL_ERRORS.get(code, 'unknown')})")
        elif text.startswith("ALARM:"):
            code = int(text.split(":")[1]) if text.split(":")[1].isdigit() else -1
            msg = f"{text} — {GRBL_ALARMS.get(code, 'see GRBL docs')}"
            with self._lock:
                self._queue.clear()
                self.progress.running = False
                self._inflight.clear()
                self._inflight_is_job.clear()
            self._emit(self.on_alarm, msg)
        elif text.startswith("Grbl"):
            self.version = text
            with self._lock:   # a reset clears GRBL's buffer
                self._inflight.clear()
                self._inflight_is_job.clear()

    def _parse_status(self, text: str):
        m = STATUS_RE.match(text)
        if not m:
            return
        st = self.status
        st.raw = text
        st.state = m.group(1).split(":")[0]
        for field_ in m.group(2).split("|"):
            if ":" not in field_:
                continue
            key, val = field_.split(":", 1)
            nums = [float(v) for v in val.split(",") if v.replace(".", "", 1).replace("-", "", 1).isdigit()]
            if key == "MPos" and len(nums) >= 2:
                st.mpos = tuple((nums + [0.0])[:3])
                st.wpos = tuple(a - b for a, b in zip(st.mpos, st.wco))
            elif key == "WPos" and len(nums) >= 2:
                st.wpos = tuple((nums + [0.0])[:3])
                st.mpos = tuple(a + b for a, b in zip(st.wpos, st.wco))
            elif key == "WCO" and len(nums) >= 2:
                st.wco = tuple((nums + [0.0])[:3])
            elif key == "FS" and nums:
                st.feed = nums[0]
                st.spindle = nums[1] if len(nums) > 1 else 0.0
            elif key == "Ov" and len(nums) == 3:
                st.overrides = tuple(int(n) for n in nums)
        self._emit(self.on_status, st)
