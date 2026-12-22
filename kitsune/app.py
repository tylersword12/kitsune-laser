"""Entry point: python -m kitsune [project.kit] | --selftest"""
import os
import sys
import traceback
from pathlib import Path

from . import __version__

LOG_DIR = Path(os.path.expanduser("~")) / ".kitsune"


def _install_crash_handler():
    """The packaged .exe has no console, so unexpected errors go to ~/.kitsune/crash.log and a dialog."""
    def hook(exc_type, exc, tb):
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            with open(LOG_DIR / "crash.log", "a", encoding="utf-8") as f:
                f.write(f"\n--- Kitsune Laser {__version__} ---\n{text}")
        except OSError:
            pass
        try:
            from PySide6.QtWidgets import QApplication, QMessageBox
            if QApplication.instance():
                QMessageBox.critical(None, "Kitsune Laser — unexpected error",
                                     f"{exc}\n\nDetails were saved to {LOG_DIR / 'crash.log'}")
        except Exception:
            pass
        sys.__excepthook__(exc_type, exc, tb)
    sys.excepthook = hook


def selftest() -> int:
    """Headless check used by the release build: starts the UI, loads the machine library,
    generates G-code and runs a short job on the built-in simulator. Exit code 0 = OK."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import time
    import numpy as np
    from PySide6.QtWidgets import QApplication
    from .core import machines
    from .core.gcode import CutSettings, LayerJob, MachineProfile, generate
    from .ui import theme
    from .ui.main_window import MainWindow
    from .camera.vision import CharucoSpec

    lines = []
    try:
        app = QApplication.instance() or QApplication(sys.argv[:1])
        theme.apply(app)
        lib = machines.load_library()
        assert len(lib["machines"]) >= 30, "machine library missing"
        lines.append(f"machine library: {len(lib['machines'])} machines")
        sq = np.array([[0, 0], [20, 0], [20, 20], [0, 20], [0, 0]], float)
        g = generate([LayerJob(CutSettings(mode="fill", interval=0.5), [sq])], MachineProfile())
        assert len(g) > 20
        lines.append(f"gcode: {len(g)} lines")
        assert CharucoSpec().image(50).size > 0
        lines.append("opencv aruco: ok")
        w = MainWindow()
        w.show()
        app.processEvents()
        w.machine_panel.port.setCurrentText("SIMULATOR")
        w._toggle_connect()
        t0 = time.time()
        while w.ctl.status.state != "Idle" and time.time() - t0 < 5:
            app.processEvents(); time.sleep(0.02)
        assert w.ctl.status.state == "Idle", "simulator did not respond"
        w.ctl.run_job(g)
        while w.ctl.progress.running and time.time() - t0 < 30:
            app.processEvents(); time.sleep(0.02)
        assert w.ctl.progress.acked == w.ctl.progress.total, "job did not finish"
        lines.append(f"simulator job: {w.ctl.progress.acked} lines acked")
        w.ctl.disconnect()
        w.close()
        lines.append("SELFTEST OK")
        code = 0
    except Exception:
        lines.append(traceback.format_exc())
        lines.append("SELFTEST FAILED")
        code = 1
    out = "\n".join(lines)
    print(out)
    try:
        Path("selftest.log").write_text(out, encoding="utf-8")
    except OSError:
        pass
    return code


def main():
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    _install_crash_handler()
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication
    from .ui import theme
    from .ui.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("Kitsune Laser")
    app.setApplicationVersion(__version__)
    icon = Path(__file__).resolve().parent / "data" / "icon.png"
    if icon.exists():
        app.setWindowIcon(QIcon(str(icon)))
    theme.apply(app)
    w = MainWindow()
    w.show()
    args = [a for a in sys.argv[1:] if a.endswith(".kit")]
    if args:
        w.open_path(args[0])
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
