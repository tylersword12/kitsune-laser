# PyInstaller spec for the single-file Windows build:  pyinstaller packaging/kitsune.spec
import os
import sys
from PyInstaller.utils.hooks import collect_data_files

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
NAME = os.environ.get("KITSUNE_EXE_NAME", "KitsuneLaser")

datas = [(os.path.join(ROOT, "kitsune", "data"), os.path.join("kitsune", "data"))]
datas += collect_data_files("ezdxf")
datas += collect_data_files("svgelements")

a = Analysis(
    [os.path.join(ROOT, "packaging", "kitsune_entry.py")],
    pathex=[ROOT],
    datas=datas,
    hiddenimports=["ezdxf", "ezdxf.path", "svgelements", "pyclipper", "serial.tools.list_ports"],
    excludes=["tkinter", "matplotlib", "scipy", "pandas", "IPython", "pytest",
              "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.Qt3DCore",
              "PySide6.QtQuick", "PySide6.QtQml", "PySide6.QtMultimedia", "PySide6.QtPdf"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, a.binaries, a.datas, [],
    name=NAME,
    console=False,                       # GUI app: no console window
    icon=os.path.join(ROOT, "packaging", "icon.ico") if sys.platform == "win32" else None,
    upx=False,
    runtime_tmpdir=None,
)
