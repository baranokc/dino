"""Dark blue / cyan Qt stylesheet."""

import sys

from .. import config as c

if sys.platform == "darwin":
    FONT_UI, FONT_MONO = '"Helvetica Neue"', "Menlo"
elif sys.platform == "win32":
    FONT_UI, FONT_MONO = '"Segoe UI"', "Consolas"
else:
    FONT_UI, FONT_MONO = '"DejaVu Sans", Arial', '"DejaVu Sans Mono", monospace'

STYLESHEET = f"""
* {{
    font-family: {FONT_UI};
    font-size: 13px;
    color: {c.COLOR_TEXT};
}}
QMainWindow {{ background: {c.COLOR_BG}; }}
QLabel {{ background: transparent; }}

/* ---------- header ---------- */
QLabel#logo {{
    font-size: 28px; font-weight: 800; letter-spacing: 8px; color: {c.COLOR_CYAN};
}}
QLabel#tagline {{ color: {c.COLOR_MUTED}; font-size: 12px; letter-spacing: 1px; }}
QLabel#statusPill {{
    font-family: {FONT_MONO}; font-size: 12px; color: {c.COLOR_CYAN};
    background: rgba(0, 229, 255, 0.08); border: 1px solid rgba(0, 229, 255, 0.35);
    border-radius: 11px; padding: 3px 12px;
}}

/* ---------- tabs ---------- */
QTabWidget::pane {{ border: none; top: 4px; }}
QTabBar::tab {{
    background: transparent; color: {c.COLOR_MUTED};
    padding: 7px 20px; margin-right: 8px; font-size: 12px; font-weight: 700; letter-spacing: 2px;
    border: 1px solid transparent; border-radius: 15px;
}}
QTabBar::tab:selected {{
    color: {c.COLOR_CYAN}; background: rgba(0, 229, 255, 0.10); border: 1px solid rgba(0, 229, 255, 0.45);
}}
QTabBar::tab:hover:!selected {{ color: {c.COLOR_TEXT}; border: 1px solid {c.COLOR_BORDER}; }}
QTabBar::tab:disabled {{ color: #34506E; }}

/* ---------- cards ---------- */
QFrame#card {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                stop:0 rgba(17, 40, 70, 0.92), stop:1 rgba(8, 20, 38, 0.92));
    border: 1px solid rgba(45, 140, 255, 0.24); border-radius: 14px;
}}
QLabel#chip {{
    font-family: {FONT_MONO}; font-size: 11px; color: {c.COLOR_MUTED};
    background: rgba(45, 140, 255, 0.10); border: 1px solid rgba(45, 140, 255, 0.25);
    border-radius: 9px; padding: 2px 9px;
}}
QPushButton#link {{
    background: transparent; border: none; padding: 2px 4px; color: {c.COLOR_CYAN}; font-weight: 600;
}}
QPushButton#link:hover {{ color: white; }}
QLabel#cardTitle {{
    color: {c.COLOR_MUTED}; font-size: 11px; font-weight: 700; letter-spacing: 2px;
}}
QLabel#bigValue {{ font-size: 22px; font-weight: 700; color: {c.COLOR_TEXT}; }}
QLabel#mono {{ font-family: {FONT_MONO}; font-size: 12px; color: {c.COLOR_MUTED}; }}
QLabel#sentence {{ font-size: 22px; font-weight: 700; color: {c.COLOR_TEXT}; }}
QLabel#sentence[empty="true"] {{ font-size: 14px; font-weight: 400; color: {c.COLOR_MUTED}; }}
QLabel#hint {{ color: {c.COLOR_MUTED}; font-size: 12px; }}
QLabel#tileTitle {{
    font-family: {FONT_MONO}; font-size: 11px; color: {c.COLOR_CYAN}; padding: 2px 2px 4px 2px;
}}

/* ---------- buttons ---------- */
QPushButton {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #143154, stop:1 #0E2442);
    border: 1px solid {c.COLOR_BORDER}; border-radius: 9px; padding: 9px 14px; font-weight: 600;
}}
QPushButton:hover {{ border-color: {c.COLOR_CYAN}; color: {c.COLOR_CYAN}; }}
QPushButton:pressed {{ background: #0D3350; }}
QPushButton:disabled {{ color: #34506E; border-color: #142B45; }}
QPushButton#primary {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {c.COLOR_BLUE}, stop:1 {c.COLOR_CYAN});
    border: none; color: #021220;
}}
QPushButton#primary:hover {{ color: #000; }}
QPushButton#segment {{ border-radius: 8px; padding: 7px 10px; }}
QPushButton#segment:checked {{
    background: rgba(0, 229, 255, 0.14); border-color: {c.COLOR_CYAN}; color: {c.COLOR_CYAN};
}}

/* ---------- combo box ---------- */
QComboBox {{
    background: {c.COLOR_PANEL_2}; border: 1px solid {c.COLOR_BORDER};
    border-radius: 8px; padding: 8px 12px;
}}
QComboBox:hover {{ border-color: {c.COLOR_CYAN}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{
    background: {c.COLOR_PANEL_2}; border: 1px solid {c.COLOR_CYAN};
    selection-background-color: rgba(0, 229, 255, 0.18); selection-color: {c.COLOR_CYAN};
}}

/* ---------- sliders / checkboxes ---------- */
QSlider::groove:horizontal {{ height: 4px; background: {c.COLOR_BORDER}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {c.COLOR_BLUE}, stop:1 {c.COLOR_CYAN});
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: {c.COLOR_CYAN}; width: 14px; height: 14px; margin: -5px 0; border-radius: 7px;
}}
QCheckBox {{ spacing: 8px; }}
QCheckBox::indicator {{
    width: 16px; height: 16px; border-radius: 4px;
    border: 1px solid {c.COLOR_BORDER}; background: {c.COLOR_PANEL_2};
}}
QCheckBox::indicator:checked {{ background: {c.COLOR_CYAN}; border-color: {c.COLOR_CYAN}; }}

QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 8px; }}
QScrollBar::handle:vertical {{ background: {c.COLOR_BORDER}; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}

/* ---------- dictionary and recording ---------- */
QDialog {{ background: {c.COLOR_BG}; }}
QLabel#dialogWord {{ font-size: 26px; font-weight: 800; color: {c.COLOR_CYAN}; }}
QLabel#howText {{ font-size: 14px; color: {c.COLOR_TEXT}; }}
QLabel#dinoLine {{ font-size: 15px; color: {c.COLOR_TEXT}; }}
QLineEdit, QPlainTextEdit {{
    background: {c.COLOR_PANEL_2}; border: 1px solid {c.COLOR_BORDER}; border-radius: 8px;
    padding: 8px 10px; selection-background-color: rgba(0, 229, 255, 0.30);
}}
QLineEdit:focus, QPlainTextEdit:focus {{ border-color: {c.COLOR_CYAN}; }}
QListWidget#signGrid {{ background: transparent; border: none; outline: none; }}
QListWidget#signGrid::item {{
    background: rgba(16, 38, 64, 0.85); border: 1px solid rgba(45, 140, 255, 0.24);
    border-radius: 12px; color: {c.COLOR_TEXT}; padding: 6px;
}}
QListWidget#signGrid::item:hover {{ border-color: rgba(0, 229, 255, 0.55); }}
QListWidget#signGrid::item:selected {{
    background: rgba(0, 229, 255, 0.12); border: 1px solid {c.COLOR_CYAN}; color: {c.COLOR_CYAN};
}}
QListWidget#sampleStrip {{
    background: {c.COLOR_PANEL}; border: 1px solid {c.COLOR_BORDER}; border-radius: 10px; outline: none;
}}
QListWidget#sampleStrip::item {{ color: {c.COLOR_MUTED}; border-radius: 8px; padding: 1px; font-size: 10px; }}
QListWidget#sampleStrip::item:selected {{
    background: rgba(0, 229, 255, 0.14); border: 1px solid {c.COLOR_CYAN}; color: {c.COLOR_CYAN};
}}
QListWidget#wordList {{
    background: {c.COLOR_PANEL}; border: 1px solid {c.COLOR_BORDER}; border-radius: 10px;
    outline: none; padding: 4px;
}}
QListWidget#wordList::item {{ padding: 8px 10px; border-radius: 7px; }}
QListWidget#wordList::item:selected {{ background: rgba(0, 229, 255, 0.14); color: {c.COLOR_CYAN}; }}
QMessageBox {{ background: {c.COLOR_PANEL}; }}

QStatusBar {{ background: transparent; color: {c.COLOR_MUTED}; font-family: {FONT_MONO}; font-size: 11px; }}
QToolTip {{ background: {c.COLOR_PANEL_2}; color: {c.COLOR_TEXT}; border: 1px solid {c.COLOR_CYAN}; }}
"""
