"""Browser-style dark theme: near-black surfaces, colour accents for actions and states."""
from PySide6.QtGui import QColor, QPalette

BG = "#0b0b0d"        # window
SURFACE = "#141417"   # panels / docks
RAISED = "#1c1d21"    # inputs, buttons
BORDER = "#2b2c31"
TEXT = "#e6e6e8"
MUTED = "#9a9ca3"
ACCENT = "#3b82f6"    # blue – primary / selection
ACCENT_HOVER = "#5b9bff"
GREEN = "#22c55e"
AMBER = "#f59e0b"
RED = "#ef4444"
PURPLE = "#a855f7"
CYAN = "#22d3ee"

# canvas
CANVAS_OUTSIDE = QColor("#050506")
CANVAS_BED = QColor("#141518")
GRID_MINOR = QColor(255, 255, 255, 16)
GRID_MAJOR = QColor(255, 255, 255, 42)
BED_BORDER = QColor("#3a3b41")

STATE_COLORS = {"Idle": GREEN, "Run": ACCENT, "Jog": ACCENT, "Home": ACCENT, "Hold": AMBER,
                "Door": AMBER, "Alarm": RED, "Check": PURPLE, "Disconnected": MUTED}

QSS = f"""
* {{ color: {TEXT}; font-size: 13px; }}
QMainWindow, QDialog {{ background: {BG}; }}
QWidget {{ background: {SURFACE}; }}
QMainWindow::separator {{ background: {BG}; width: 4px; height: 4px; }}
QDockWidget {{ titlebar-close-icon: none; }}
QDockWidget::title {{ background: {BG}; padding: 6px 8px; color: {MUTED}; font-weight: 600;
    text-transform: uppercase; letter-spacing: 1px; }}
QMenuBar {{ background: {BG}; border-bottom: 1px solid {BORDER}; }}
QMenuBar::item {{ background: transparent; padding: 5px 10px; border-radius: 6px; }}
QMenuBar::item:selected {{ background: {RAISED}; }}
QMenu {{ background: {RAISED}; border: 1px solid {BORDER}; border-radius: 8px; padding: 4px; }}
QMenu::item {{ padding: 6px 22px 6px 14px; border-radius: 6px; background: transparent; }}
QMenu::item:selected {{ background: {ACCENT}; color: white; }}
QMenu::separator {{ height: 1px; background: {BORDER}; margin: 4px 6px; }}
QToolBar {{ background: {BG}; border: none; border-bottom: 1px solid {BORDER}; spacing: 4px; padding: 4px; }}
QToolBar QToolButton {{ background: transparent; border-radius: 6px; padding: 5px 9px; }}
QToolBar QToolButton:hover {{ background: {RAISED}; }}
QToolBar QToolButton:checked {{ background: {ACCENT}; color: white; }}
QStatusBar {{ background: {BG}; color: {MUTED}; border-top: 1px solid {BORDER}; }}
QStatusBar QLabel {{ background: transparent; color: {MUTED}; }}
QGroupBox {{ border: 1px solid {BORDER}; border-radius: 10px; margin-top: 14px; padding: 8px 6px 6px 6px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; color: {MUTED}; background: {SURFACE}; }}
QLabel {{ background: transparent; }}
QPushButton {{ background: {RAISED}; border: 1px solid {BORDER}; border-radius: 8px; padding: 6px 12px; }}
QPushButton:hover {{ border-color: {ACCENT}; }}
QPushButton:pressed {{ background: {ACCENT}; color: white; }}
QPushButton:disabled {{ color: #55575e; border-color: {SURFACE}; }}
QPushButton[accent="primary"] {{ background: {ACCENT}; border-color: {ACCENT}; color: white; font-weight: 600; }}
QPushButton[accent="primary"]:hover {{ background: {ACCENT_HOVER}; }}
QPushButton[accent="go"] {{ background: #12301f; border-color: {GREEN}; color: {GREEN}; font-weight: 600; }}
QPushButton[accent="warn"] {{ background: #33260a; border-color: {AMBER}; color: {AMBER}; font-weight: 600; }}
QPushButton[accent="danger"] {{ background: #3a1212; border-color: {RED}; color: {RED}; font-weight: 700; }}
QToolButton {{ background: {RAISED}; border: 1px solid {BORDER}; border-radius: 6px; padding: 3px; }}
QToolButton:hover {{ border-color: {ACCENT}; }}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit {{
    background: {RAISED}; border: 1px solid {BORDER}; border-radius: 6px; padding: 4px 6px;
    selection-background-color: {ACCENT}; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus {{ border-color: {ACCENT}; }}
QComboBox::drop-down {{ border: none; width: 18px; }}
QComboBox QAbstractItemView {{ background: {RAISED}; border: 1px solid {BORDER}; selection-background-color: {ACCENT}; }}
QSpinBox::up-button, QDoubleSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::down-button {{
    background: transparent; border: none; width: 14px; }}
QCheckBox, QRadioButton {{ background: transparent; spacing: 6px; }}
QCheckBox::indicator, QRadioButton::indicator {{ width: 15px; height: 15px; border: 1px solid #4a4c53;
    border-radius: 4px; background: {RAISED}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}
QRadioButton::indicator {{ border-radius: 8px; }}
QRadioButton::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}
QSlider::groove:horizontal {{ height: 4px; background: {BORDER}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: white; width: 14px; margin: -6px 0; border-radius: 7px; }}
QProgressBar {{ background: {RAISED}; border: 1px solid {BORDER}; border-radius: 6px; text-align: center; height: 16px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 5px; }}
QTableWidget, QTableView, QListWidget, QTreeWidget {{ background: {RAISED}; alternate-background-color: #202126;
    gridline-color: {BORDER}; border: 1px solid {BORDER}; border-radius: 8px; selection-background-color: #1e3a66; }}
QHeaderView::section {{ background: {BG}; color: {MUTED}; border: none; border-bottom: 1px solid {BORDER}; padding: 5px; }}
QTabBar::tab {{ background: {BG}; color: {MUTED}; padding: 6px 12px; border-top-left-radius: 6px; border-top-right-radius: 6px; }}
QTabBar::tab:selected {{ background: {SURFACE}; color: {TEXT}; border-bottom: 2px solid {ACCENT}; }}
QTabWidget::pane {{ border: 1px solid {BORDER}; border-radius: 8px; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar::handle:vertical {{ background: #33353b; border-radius: 5px; min-height: 30px; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 0; }}
QScrollBar::handle:horizontal {{ background: #33353b; border-radius: 5px; min-width: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QToolTip {{ background: {RAISED}; color: {TEXT}; border: 1px solid {BORDER}; border-radius: 6px; padding: 4px; }}
QGraphicsView {{ border: none; background: #050506; }}
QPlainTextEdit#console {{ font-family: "Cascadia Mono", "Menlo", "Consolas", monospace; background: #08080a; }}
"""


def apply(app):
    app.setStyle("Fusion")
    pal = QPalette()
    for role, col in [(QPalette.Window, BG), (QPalette.WindowText, TEXT), (QPalette.Base, RAISED),
                      (QPalette.AlternateBase, "#202126"), (QPalette.Text, TEXT), (QPalette.Button, RAISED),
                      (QPalette.ButtonText, TEXT), (QPalette.Highlight, ACCENT), (QPalette.HighlightedText, "#ffffff"),
                      (QPalette.ToolTipBase, RAISED), (QPalette.ToolTipText, TEXT), (QPalette.PlaceholderText, MUTED),
                      (QPalette.Link, ACCENT)]:
        pal.setColor(role, QColor(col))
    pal.setColor(QPalette.Disabled, QPalette.Text, QColor("#55575e"))
    pal.setColor(QPalette.Disabled, QPalette.ButtonText, QColor("#55575e"))
    app.setPalette(pal)
    app.setStyleSheet(QSS)


def display_color(layer_color: str) -> QColor:
    """Layer C00 is black; on a dark canvas draw very dark layer colours light instead."""
    c = QColor(layer_color)
    return QColor("#e8e8ea") if c.lightness() < 50 else c


def accent(button, kind: str):
    button.setProperty("accent", kind)
    button.style().unpolish(button)
    button.style().polish(button)
