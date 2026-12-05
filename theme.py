"""
Dual-Theme System (Industrial Darkroom / Swiss Lab Light) for Metallography Stitcher.
High-contrast tactile buttons, neutral warm-graphite ramps, live Windows titlebar sync.
"""
import sys
import ctypes

FONT_UI = '"Microsoft YaHei UI", "Segoe UI", sans-serif'
FONT_MONO = '"JetBrains Mono", "Cascadia Mono", "Consolas", monospace'

DARK = {
    "name": "dark",
    "is_dark": True,
    "BG_DEEPEST": "#0B0B0C",        # Darkroom optical canvas
    "BG_SIDEBAR": "#121214",        # Sidebar & toolbars
    "BG_SURFACE": "#18181C",        # Quiet cards / drop zone
    "BG_RAISED": "#25252B",         # Elevated tactile secondary button
    "BG_RAISED_HOVER": "#303038",
    "BG_RAISED_PRESS": "#3A3A44",
    "BG_ACTIVE_ROW": "#201E1B",     # Selected specimen row
    "BG_CONTROL": "#32323A",        # Segmented active pill
    "BG_INPUT": "#0D0D0F",

    "BORDER_HAIRLINE": "#242429",
    "BORDER_BUTTON": "#3A3A44",     # Clear button outline
    "BORDER_STRONG": "#4C4C58",

    "TEXT_PRIMARY": "#F0ECE4",      # Warm ivory
    "TEXT_SECONDARY": "#B0ACA4",
    "TEXT_MUTED": "#76736D",

    "ACCENT_AMBER": "#D98A3C",      # Brushed optical amber/copper (high visibility)
    "ACCENT_AMBER_HOVER": "#E59A4D",
    "ACCENT_AMBER_PRESS": "#C2772D",
    "BTN_PRIMARY_TEXT": "#111113",  # Crisp dark text on amber (>7.5:1 contrast)

    "SEMANTIC_OK": "#5CA882",
    "SEMANTIC_ERR": "#D96B64",
    "DANGER_BG": "#341C1B",
    "DANGER_HOVER": "#442322",
    "DANGER_BORDER": "#A64A45",
    "DANGER_TEXT": "#F5C6C3",

    "GRID_RGBA": (240, 236, 228, 10),
    "TICK_MINOR_RGBA": (240, 236, 228, 24),
    "TICK_MAJOR_RGBA": (240, 236, 228, 52),
    "FRAME_RGBA": (240, 236, 228, 32),
    "BADGE_BG_RGBA": (18, 18, 20, 228),
}

LIGHT = {
    "name": "light",
    "is_dark": False,
    "BG_DEEPEST": "#E4E1DA",        # Matte museum mat-board optical canvas
    "BG_SIDEBAR": "#F3F1EC",        # Warm lab paper-gray chrome
    "BG_SURFACE": "#FAF9F6",        # Quiet drop zone / elevated panel
    "BG_RAISED": "#FFFFFF",         # Crisp white tactile secondary button
    "BG_RAISED_HOVER": "#F5F3EE",
    "BG_RAISED_PRESS": "#EAE6DD",
    "BG_ACTIVE_ROW": "#EAE5DC",     # Selected specimen row
    "BG_CONTROL": "#FFFFFF",        # Segmented active pill
    "BG_INPUT": "#FFFFFF",

    "BORDER_HAIRLINE": "#DDD8CE",
    "BORDER_BUTTON": "#C7C1B5",     # Crisp button outline on light
    "BORDER_STRONG": "#ABA496",

    "TEXT_PRIMARY": "#1B1A18",      # Deep charcoal ink
    "TEXT_SECONDARY": "#524E47",
    "TEXT_MUTED": "#7E786E",

    "ACCENT_AMBER": "#B8661B",      # Deep copper-amber (high visibility, >4.8:1 with white)
    "ACCENT_AMBER_HOVER": "#A35814",
    "ACCENT_AMBER_PRESS": "#8F4B0F",
    "BTN_PRIMARY_TEXT": "#FFFFFF",

    "SEMANTIC_OK": "#2E7D57",
    "SEMANTIC_ERR": "#C4453E",
    "DANGER_BG": "#FDF0EF",
    "DANGER_HOVER": "#F9DFDD",
    "DANGER_BORDER": "#D46A64",
    "DANGER_TEXT": "#A82C25",

    "GRID_RGBA": (27, 26, 24, 14),
    "TICK_MINOR_RGBA": (27, 26, 24, 34),
    "TICK_MAJOR_RGBA": (27, 26, 24, 72),
    "FRAME_RGBA": (27, 26, 24, 48),
    "BADGE_BG_RGBA": (250, 249, 246, 235),
}

current = LIGHT


def set_theme(mode):
    global current
    current = LIGHT if mode == "light" else DARK
    return current


def enable_windows_titlebar_theme(win_id, dark=True):
    """Sync native Windows 10/11 title bar between dark and light."""
    if sys.platform != "win32":
        return
    try:
        hwnd = int(win_id)
        dwmapi = ctypes.windll.dwmapi
        value = ctypes.c_int(1 if dark else 0)
        for attr in (20, 19):
            res = dwmapi.DwmSetWindowAttribute(
                ctypes.c_void_p(hwnd),
                ctypes.c_int(attr),
                ctypes.byref(value),
                ctypes.sizeof(value),
            )
            if res == 0:
                break
    except Exception:
        pass


def build_stylesheet(t=None):
    t = t or current
    return f"""
    QMainWindow, QWidget {{
        background-color: {t["BG_SIDEBAR"]};
        color: {t["TEXT_PRIMARY"]};
        font-family: {FONT_UI};
        font-size: 13px;
    }}

    QFrame#Sidebar {{
        background-color: {t["BG_SIDEBAR"]};
        border-right: 1px solid {t["BORDER_HAIRLINE"]};
    }}
    QFrame#TopBar {{
        background-color: {t["BG_SIDEBAR"]};
        border-bottom: 1px solid {t["BORDER_HAIRLINE"]};
    }}
    QFrame#BottomBar {{
        background-color: {t["BG_SIDEBAR"]};
        border-top: 1px solid {t["BORDER_HAIRLINE"]};
    }}
    QFrame#SectionDivider {{
        background-color: {t["BORDER_HAIRLINE"]};
        max-height: 1px;
        min-height: 1px;
    }}
    QFrame#VerticalDivider {{
        background-color: {t["BORDER_HAIRLINE"]};
        max-width: 1px;
        min-width: 1px;
    }}

    QScrollArea {{
        background: transparent;
        border: none;
    }}
    QScrollArea > QWidget > QWidget {{
        background: transparent;
    }}
    QScrollBar:vertical {{
        background: transparent;
        width: 6px;
        margin: 0px;
    }}
    QScrollBar::handle:vertical {{
        background: {t["BORDER_BUTTON"]};
        border-radius: 3px;
        min-height: 24px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: {t["BORDER_STRONG"]};
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
        background: none;
        height: 0px;
    }}

    QLabel#BrandTitle {{
        font-size: 15px;
        font-weight: 600;
        color: {t["TEXT_PRIMARY"]};
    }}
    QLabel#SectionLabel {{
        font-size: 12px;
        font-weight: 500;
        color: {t["TEXT_MUTED"]};
    }}
    QLabel#MonoMeta {{
        font-family: {FONT_MONO};
        font-size: 12px;
        color: {t["TEXT_SECONDARY"]};
    }}
    QLabel#ViewportTitle {{
        font-size: 14px;
        font-weight: 600;
        color: {t["TEXT_PRIMARY"]};
    }}

    /* Quiet Ghost Button */
    QPushButton#GhostBtn {{
        background: transparent;
        border: none;
        color: {t["TEXT_SECONDARY"]};
        font-size: 12px;
        padding: 2px 6px;
        border-radius: 4px;
    }}
    QPushButton#GhostBtn:hover {{
        color: {t["TEXT_PRIMARY"]};
        background-color: {t["BG_RAISED"]};
    }}
    QPushButton#GhostBtn:disabled {{
        color: {t["TEXT_MUTED"]};
    }}

    /* Tactile High-Visibility Secondary Button */
    QPushButton#SecondaryBtn {{
        background-color: {t["BG_RAISED"]};
        border: 1px solid {t["BORDER_BUTTON"]};
        border-radius: 6px;
        color: {t["TEXT_PRIMARY"]};
        padding: 0px 12px;
        min-height: 32px;
        font-size: 12px;
        font-weight: 500;
    }}
    QPushButton#SecondaryBtn:hover {{
        background-color: {t["BG_RAISED_HOVER"]};
        border-color: {t["BORDER_STRONG"]};
    }}
    QPushButton#SecondaryBtn:pressed {{
        background-color: {t["BG_RAISED_PRESS"]};
    }}
    QPushButton#SecondaryBtn:disabled {{
        color: {t["TEXT_MUTED"]};
        background-color: {t["BG_SURFACE"]};
        border-color: {t["BORDER_HAIRLINE"]};
    }}

    /* Stop / Danger Secondary Button (clearly stands out when active) */
    QPushButton#DangerBtn {{
        background-color: {t["DANGER_BG"]};
        border: 1px solid {t["DANGER_BORDER"]};
        border-radius: 8px;
        color: {t["DANGER_TEXT"]};
        font-size: 12px;
        font-weight: 600;
        min-height: 36px;
        padding: 0px 12px;
    }}
    QPushButton#DangerBtn:hover {{
        background-color: {t["DANGER_HOVER"]};
    }}
    QPushButton#DangerBtn:disabled {{
        color: {t["TEXT_MUTED"]};
        background-color: {t["BG_SURFACE"]};
        border-color: {t["BORDER_HAIRLINE"]};
        font-weight: 400;
    }}

    /* Toolbar Compact Buttons */
    QPushButton#ToolBtn, QPushButton#Zoom100Btn {{
        background: transparent;
        border: none;
        border-radius: 4px;
        color: {t["TEXT_PRIMARY"]};
        padding: 0px 8px;
        min-height: 28px;
        font-size: 12px;
    }}
    QPushButton#Zoom100Btn {{
        font-family: {FONT_MONO};
        font-size: 11px;
    }}
    QPushButton#ToolBtn:hover, QPushButton#Zoom100Btn:hover {{
        background-color: {t["BG_RAISED"]};
    }}
    QPushButton#ToolBtn:pressed, QPushButton#Zoom100Btn:pressed {{
        background-color: {t["BG_RAISED_PRESS"]};
    }}
    QPushButton#ToolBtn[active="true"] {{
        background-color: {t["BG_CONTROL"]};
        border: 1px solid {t["BORDER_BUTTON"]};
        color: {t["TEXT_PRIMARY"]};
        font-weight: 500;
    }}
    QPushButton#ToolBtn:disabled, QPushButton#Zoom100Btn:disabled {{
        color: {t["TEXT_MUTED"]};
    }}

    /* Primary High-Contrast Optical Amber CTA Button */
    QPushButton#PrimaryBtn {{
        background-color: {t["ACCENT_AMBER"]};
        color: {t["BTN_PRIMARY_TEXT"]};
        border: none;
        border-radius: 8px;
        font-size: 13px;
        font-weight: 600;
        min-height: 36px;
        padding: 0px 16px;
    }}
    QPushButton#PrimaryBtn:hover {{
        background-color: {t["ACCENT_AMBER_HOVER"]};
    }}
    QPushButton#PrimaryBtn:pressed {{
        background-color: {t["ACCENT_AMBER_PRESS"]};
    }}
    QPushButton#PrimaryBtn:disabled {{
        background-color: {t["BG_RAISED"]};
        color: {t["TEXT_MUTED"]};
        border: 1px solid {t["BORDER_HAIRLINE"]};
    }}

    /* Theme Toggle Icon Button */
    QPushButton#ThemeBtn {{
        background-color: {t["BG_RAISED"]};
        border: 1px solid {t["BORDER_BUTTON"]};
        border-radius: 6px;
        min-width: 30px;
        max-width: 30px;
        min-height: 30px;
        max-height: 30px;
    }}
    QPushButton#ThemeBtn:hover {{
        background-color: {t["BG_RAISED_HOVER"]};
        border-color: {t["BORDER_STRONG"]};
    }}

    QLineEdit {{
        background-color: {t["BG_INPUT"]};
        border: 1px solid {t["BORDER_BUTTON"]};
        border-radius: 6px;
        color: {t["TEXT_PRIMARY"]};
        font-family: {FONT_MONO};
        font-size: 11px;
        padding: 0px 8px;
        min-height: 30px;
    }}
    QLineEdit:focus {{
        border-color: {t["ACCENT_AMBER"]};
    }}

    QProgressBar#SlimProgress {{
        background-color: {t["BG_DEEPEST"]};
        border: none;
        border-radius: 2px;
        max-height: 3px;
        min-height: 3px;
    }}
    QProgressBar#SlimProgress::chunk {{
        background-color: {t["ACCENT_AMBER"]};
        border-radius: 2px;
    }}

    QMenu {{
        background-color: {t["BG_RAISED"]};
        border: 1px solid {t["BORDER_BUTTON"]};
        border-radius: 6px;
        padding: 4px;
    }}
    QMenu::item {{
        padding: 6px 16px;
        border-radius: 4px;
        color: {t["TEXT_PRIMARY"]};
    }}
    QMenu::item:selected {{
        background-color: {t["BG_ACTIVE_ROW"]};
    }}
    """
