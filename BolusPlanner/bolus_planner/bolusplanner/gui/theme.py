"""Dark brown theme (Qt stylesheet + matplotlib style)."""
from __future__ import annotations

BG0 = "#120c08"      # deepest (viewports)
BG1 = "#1b120d"      # window
BG2 = "#261913"      # panels
BG3 = "#33231a"      # raised controls
LINE = "#51392b"
ACCENT = "#b0703c"   # primary red
ACCENT_HI = "#d99a5b"
ACCENT_LO = "#6b4426"
TEXT = "#f1e6da"
MUTED = "#a99280"
OK = "#58c27d"
WARN = "#f0b44c"
BAD = "#ff5c66"

QSS = f"""
* {{ font-family: "Inter", "Segoe UI", "Helvetica Neue", "DejaVu Sans", sans-serif; font-size: 12px; color: {TEXT}; }}
QMainWindow, QDialog, QWidget {{ background: {BG1}; }}
QToolTip {{ background: {BG3}; color: {TEXT}; border: 1px solid {ACCENT_LO}; padding: 4px; }}
QDockWidget {{ titlebar-close-icon: none; }}
QDockWidget::title {{ background: {BG2}; padding: 7px 10px; border-bottom: 1px solid {LINE};
    font-weight: 600; letter-spacing: 1px; text-transform: uppercase; color: {MUTED}; }}
QGroupBox {{ background: {BG2}; border: 1px solid {LINE}; border-radius: 8px; margin-top: 16px; padding: 12px 10px 8px 10px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 12px; padding: 0 6px; color: {ACCENT_HI}; font-weight: 700; letter-spacing: 1px; }}
QLabel {{ background: transparent; }}
QLabel#h1 {{ font-size: 16px; font-weight: 700; color: {TEXT}; }}
QLabel#muted {{ color: {MUTED}; }}
QLabel#badge_ok {{ color: {OK}; font-weight: 700; }}
QLabel#badge_warn {{ color: {WARN}; font-weight: 700; }}
QLabel#badge_bad {{ color: {BAD}; font-weight: 700; }}
QPushButton {{ background: {BG3}; border: 1px solid {LINE}; border-radius: 6px; padding: 7px 12px; }}
QPushButton:hover {{ border-color: {ACCENT}; background: #43301f; }}
QPushButton:pressed {{ background: {ACCENT_LO}; }}
QPushButton:disabled {{ color: #75604f; background: #1f150f; border-color: #33231a; }}
QPushButton#primary {{ background: {ACCENT}; border: 1px solid {ACCENT_HI}; font-weight: 700; color: white; }}
QPushButton#primary:hover {{ background: {ACCENT_HI}; }}
QPushButton#primary:disabled {{ background: #4d3420; color: #b09a85; border-color: #4d3420; }}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit {{
    background: {BG0}; border: 1px solid {LINE}; border-radius: 5px; padding: 4px 6px; selection-background-color: {ACCENT}; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border-color: {ACCENT}; }}
QComboBox::drop-down {{ border: none; width: 18px; }}
QComboBox QAbstractItemView {{ background: {BG2}; border: 1px solid {LINE}; selection-background-color: {ACCENT}; }}
QCheckBox {{ spacing: 8px; background: transparent; }}
QCheckBox::indicator {{ width: 15px; height: 15px; border: 1px solid {MUTED}; border-radius: 3px; background: {BG0}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT_HI}; }}
QTabWidget::pane {{ border: 1px solid {LINE}; border-radius: 6px; background: {BG2}; top: -1px; }}
QTabBar::tab {{ background: {BG1}; border: 1px solid {LINE}; padding: 7px 14px; margin-right: 2px; border-top-left-radius: 6px; border-top-right-radius: 6px; color: {MUTED}; }}
QTabBar::tab:selected {{ background: {BG2}; color: {TEXT}; border-bottom-color: {BG2}; border-top: 2px solid {ACCENT}; }}
QTableWidget, QTableView {{ background: {BG0}; gridline-color: {LINE}; border: 1px solid {LINE}; border-radius: 6px; alternate-background-color: #1e1510; selection-background-color: {ACCENT_LO}; }}
QHeaderView::section {{ background: {BG3}; border: none; border-right: 1px solid {LINE}; padding: 5px; color: {MUTED}; font-weight: 600; }}
QProgressBar {{ background: {BG0}; border: 1px solid {LINE}; border-radius: 6px; text-align: center; height: 16px; }}
QProgressBar::chunk {{ background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 {ACCENT_LO}, stop:1 {ACCENT_HI}); border-radius: 5px; }}
QScrollBar:vertical {{ background: {BG1}; width: 10px; }}
QScrollBar::handle:vertical {{ background: {ACCENT_LO}; border-radius: 5px; min-height: 24px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar:horizontal {{ background: {BG1}; height: 10px; }}
QScrollBar::handle:horizontal {{ background: {ACCENT_LO}; border-radius: 5px; min-width: 24px; }}
QMenuBar {{ background: {BG0}; border-bottom: 1px solid {LINE}; }}
QMenuBar::item:selected, QMenu::item:selected {{ background: {ACCENT_LO}; }}
QMenu {{ background: {BG2}; border: 1px solid {LINE}; }}
QStatusBar {{ background: {BG0}; border-top: 1px solid {LINE}; color: {MUTED}; }}
QSplitter::handle {{ background: {LINE}; }}
QToolBar {{ background: {BG0}; border-bottom: 1px solid {LINE}; spacing: 6px; padding: 4px; }}
QFrame#header {{ background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 {BG0}, stop:1 #2a1a10); border-bottom: 1px solid {LINE}; }}
QLabel#logo {{ font-size: 19px; font-weight: 800; letter-spacing: 3px; color: {TEXT}; }}
QLabel#chip {{ padding: 3px 12px; border-radius: 11px; border: 1px solid {LINE}; color: {MUTED}; background: {BG1}; font-weight: 600; }}
QLabel#chip[on="true"] {{ color: #1b120d; background: {ACCENT_HI}; border-color: {ACCENT_HI}; }}
QTabWidget#steps::pane {{ border: none; background: transparent; }}
QTabWidget#steps > QTabBar::tab {{ min-width: 78px; padding: 10px 6px; margin: 2px 3px 6px 0; border: 1px solid {LINE};
    border-radius: 12px; background: {BG0}; color: {MUTED}; font-weight: 700; }}
QTabWidget#steps > QTabBar::tab:selected {{ background: qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 {ACCENT_LO}, stop:1 {BG3}); color: {TEXT}; border-bottom: 3px solid {ACCENT_HI}; }}
QTabWidget#steps > QTabBar::tab:hover {{ color: {TEXT}; }}
QGroupBox {{ border-radius: 14px; }}
QPushButton {{ border-radius: 10px; }}
QPushButton#primary {{ background: qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 {ACCENT_HI}, stop:1 {ACCENT}); color: #1b120d; border: none; }}
QPushButton#primary:hover {{ background: {ACCENT_HI}; }}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{ border-radius: 8px; padding: 5px 8px; }}
QProgressBar::chunk {{ border-radius: 7px; }}

"""

MPL_RC = {
    "figure.facecolor": BG2, "axes.facecolor": BG0, "axes.edgecolor": LINE, "axes.labelcolor": TEXT,
    "text.color": TEXT, "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": "#42302a",
    "axes.titlecolor": TEXT, "axes.titleweight": "bold", "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.facecolor": BG3, "legend.edgecolor": LINE,
    "legend.fontsize": 8, "axes.grid": True, "grid.linewidth": 0.5, "savefig.facecolor": BG2,
    "font.size": 9,
}


def red_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("bolusbrown", [BG0, "#4a2c17", ACCENT, "#e0a566", "#fff0d6"])


def apply(app):
    import matplotlib as mpl
    mpl.rcParams.update(MPL_RC)
    app.setStyleSheet(QSS)
