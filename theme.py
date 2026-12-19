"""UI theme for the 1D-CNN Shrimp Disease Classifier (presentation only).

Direction
- Layout: Thalassa-style dashboard (sidebar nav, pale-blue canvas, white rounded cards).
- Hero: ocean landing-page banner (deep-blue gradient, light rays, bubbles, wave edge).
- Type: Plus Jakarta Sans (headings), DM Sans (numbers), Inter (body, tables, inputs).
- One warm accent: the shrimp itself; everything else stays in blues and a single mint.
"""

import base64
import html
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

_ASSETS = Path(__file__).parent / "assets"

# ---------------------------------------------------------------- icons (24x24, stroke)
_ICONS = {
    "target": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="4.5"/><circle cx="12" cy="12" r=".9"/>',
    "gauge": '<path d="M4 16a8 8 0 1 1 16 0"/><path d="M12 16l4-5"/>',
    "tag": '<path d="M3 12V4h8l9 9-8 8-9-9z"/><circle cx="7.5" cy="8.5" r="1"/>',
    "layers": '<path d="M12 3l9 5-9 5-9-5 9-5z"/><path d="M3 13l9 5 9-5"/>',
    "chart": '<path d="M5 20V10M12 20V4M19 20v-7"/>',
    "image": '<rect x="3" y="4" width="18" height="16" rx="3"/><circle cx="9" cy="10" r="1.6"/><path d="M21 16l-5-5-8 9"/>',
}

_NAV_ICONS = ("target", "chart", "image")


def _svg(name: str) -> str:
    return f'<svg viewBox="0 0 24 24">{_ICONS[name]}</svg>'


def _svg_data_uri(name: str, color: str) -> str:
    raw = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        f'stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        f"{_ICONS[name]}</svg>"
    )
    return "data:image/svg+xml;base64," + base64.b64encode(raw.encode()).decode()


def _logo_uri() -> str:
    path = _ASSETS / "shrimp_logo.png"
    if not path.exists():
        return ""
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def _shrimp_uri() -> str:
    path = _ASSETS / "shrimp.png"
    if not path.exists():
        return ""
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


# ---------------------------------------------------------------- CSS
_CSS = r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@500;600;700&family=Inter:wght@400;500;600&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

:root {
  --ink: #12304A;
  --muted: #6A869C;
  --deep: #0A4380;
  --ocean: #1769B4;
  --sky: #E4F1FB;
  --line: #DCEAF5;
  --mint: #5CCBB0;
  --canvas: #E9F3FB;
  --f-display: "Plus Jakarta Sans", "Inter", system-ui, sans-serif;
  --f-num: "DM Sans", "Inter", system-ui, sans-serif;
  --f-body: "Inter", system-ui, -apple-system, "Segoe UI", sans-serif;
  --shadow: 0 10px 28px -16px rgba(20, 90, 160, .30);
}

/* ---------- canvas ---------- */
.stApp {
  color: var(--ink);
  background:
    radial-gradient(900px 480px at 100% 0%, rgba(120, 190, 235, .32), rgba(120, 190, 235, 0) 62%) fixed,
    linear-gradient(180deg, #EAF3FB 0%, #DFEDF8 100%) fixed;
  overflow-x: clip;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMain"] { min-width: 0; }
[data-testid="stMainBlockContainer"], .block-container {
  max-width: 1240px;
  min-width: 0;
  padding: 1.5rem 2.2rem 4rem;
}
@media (max-width: 900px) {
  [data-testid="stMainBlockContainer"], .block-container { padding: 1.1rem 1rem 3rem; }
}

/* ---------- type ---------- */
.stApp, .stApp p, .stApp span, .stApp div, .stApp label, .stApp li, .stApp button, .stApp input {
  font-family: var(--f-body) !important; -webkit-font-smoothing: antialiased;
}
.stApp h1, .stApp h2, .stApp h3, .stApp h4 { font-family: var(--f-display) !important; color: var(--ink); letter-spacing: -.015em; }
.stApp h3 { font-size: 1.4rem; font-weight: 700; padding: .4rem 0 .1rem; }
.stApp h4 { font-size: 1.02rem; font-weight: 700; padding: .25rem 0 1rem; margin: 0; }
.stApp code, .stApp pre, .stApp code span, .stApp pre span {
  font-family: ui-monospace, "SF Mono", Menlo, "JetBrains Mono", Consolas, monospace !important;
}
.stApp [data-testid="stIconMaterial"], .stApp [class*="material-symbols"] { font-family: "Material Symbols Rounded" !important; }
.stApp code {
  background: var(--sky);
  color: var(--deep);
  border-radius: 7px;
  padding: .1em .45em;
  font-size: .85em;
  overflow-wrap: anywhere;
}
[data-testid="stCaptionContainer"] { color: var(--muted) !important; }
[data-testid="stWidgetLabel"] p { font-weight: 600; font-size: .85rem; color: var(--muted); }

/* ---------- sidebar (nav) ---------- */
[data-testid="stSidebar"] {
  background: #fff;
  border-right: 1px solid var(--line);
  width: 288px !important;
  min-width: 288px !important;
  max-width: 288px !important;
  flex: 0 0 288px !important;
  overflow-x: hidden;
}
[data-testid="stSidebarContent"] { padding: .4rem .9rem 1.4rem; overflow-x: hidden; }
[data-testid="stSidebarHeader"] { padding: .6rem .4rem 0; height: auto; }

/* Pastikan sidebar tidak dibungkus card/border wrapper */
[data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] > div,
[data-testid="stSidebar"] [class*="st-key-card"] {
  background: transparent !important;
  background-color: transparent !important;
  border: none !important;
  border-radius: 0 !important;
  box-shadow: none !important;
  padding: 0 !important;
}

.brand { display: flex; align-items: center; gap: 12px; padding: .4rem .4rem 1.4rem; min-width: 0; }
.brand-mark {
  width: 46px; height: 46px; flex: none;
  display: grid; place-items: center;
  background: transparent; border: none; box-shadow: none; border-radius: 0;
}
.brand-mark svg { width: 28px; height: 28px; fill: none; stroke: var(--deep); stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }
.brand-mark img { width: 44px; height: 44px; object-fit: contain; display: block; background: transparent; }
.brand-name { font: 700 1rem/1.2 var(--f-display); color: var(--ink); }
.brand-sub { font-size: .78rem; color: var(--muted); }

[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: .35rem; min-width: 0; }
[data-testid="stSidebar"] [data-testid="stButton"] button {
  display: flex !important; align-items: center !important; justify-content: flex-start !important;
  gap: 12px !important; width: 100% !important; min-height: 44px !important;
  padding: 11px 14px !important; border: none !important; border-radius: 14px !important;
  background: transparent !important; box-shadow: none !important; color: var(--muted) !important;
  transition: background .15s, color .15s;
}
[data-testid="stSidebar"] [data-testid="stButton"] button::before {
  content: "" !important; width: 20px !important; height: 20px !important; flex: none !important;
  background: var(--nav-ico) center / contain no-repeat !important;
}
[data-testid="stSidebar"] [data-testid="stButton"] button p {
  font-weight: 600 !important; font-size: .9rem !important; line-height: 1.3 !important;
  color: inherit !important; margin: 0 !important; white-space: nowrap !important;
}
[data-testid="stSidebar"] [data-testid="stButton"] button > div { flex: 1; min-width: 0; text-align: left; }
[data-testid="stSidebar"] [data-testid="stButton"] button:hover {
  background: #F2F8FD !important; color: var(--ink) !important;
}
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"],
[data-testid="stSidebar"] [data-testid="stButton"] button[data-testid="stBaseButton-primary"] {
  background: var(--sky) !important; color: var(--deep) !important;
}
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"]:hover,
[data-testid="stSidebar"] [data-testid="stButton"] button[data-testid="stBaseButton-primary"]:hover {
  background: var(--sky) !important; color: var(--deep) !important;
}

.st-key-nav_btn_0 button { --nav-ico: url("__NAV0_MUTED__"); }
.st-key-nav_btn_0 button[kind="primary"],
.st-key-nav_btn_0 button[data-testid="stBaseButton-primary"] { --nav-ico: url("__NAV0_ACTIVE__"); }
.st-key-nav_btn_1 button { --nav-ico: url("__NAV1_MUTED__"); }
.st-key-nav_btn_1 button[kind="primary"],
.st-key-nav_btn_1 button[data-testid="stBaseButton-primary"] { --nav-ico: url("__NAV1_ACTIVE__"); }
.st-key-nav_btn_2 button { --nav-ico: url("__NAV2_MUTED__"); }
.st-key-nav_btn_2 button[kind="primary"],
.st-key-nav_btn_2 button[data-testid="stBaseButton-primary"] { --nav-ico: url("__NAV2_ACTIVE__"); }

.pipe { margin-top: 1.6rem; padding: 16px; border-radius: 20px; background: linear-gradient(150deg, #E6F4FB 0%, #D6EEF0 100%); border: 1px solid var(--line); }
.pipe-title { font-size: .76rem; font-weight: 600; color: var(--muted); }
.pipe-name { font: 700 .95rem/1.35 var(--f-display); color: var(--deep); margin: 4px 0 12px; overflow-wrap: anywhere; }
.pipe-chips { display: flex; flex-wrap: wrap; gap: 6px; }
.pipe-chips span { background: rgba(255, 255, 255, .8); border-radius: 99px; padding: 4px 10px; font-size: .74rem; color: var(--muted); }
.pipe-chips b { font-family: var(--f-num); color: var(--ink); margin-left: 4px; }

/* ---------- hero ---------- */
.hero {
  position: relative; overflow: hidden; max-width: 100%;
  border-radius: 30px; min-height: 212px; padding: 36px 44px 64px; margin-bottom: 1.4rem;
  background:
    linear-gradient(105deg, rgba(255,255,255,0) 14%, rgba(255,255,255,.11) 22%, rgba(255,255,255,0) 30%, rgba(255,255,255,.07) 44%, rgba(255,255,255,0) 54%),
    radial-gradient(520px 280px at 88% 0%, rgba(130, 205, 255, .6), rgba(130, 205, 255, 0) 70%),
    linear-gradient(120deg, #0A4380 0%, #1769B4 52%, #3E9CDB 100%);
  box-shadow: 0 22px 44px -22px rgba(10, 67, 128, .65);
}
.stApp .hero h1 { font: 800 2.1rem/1.12 var(--f-display) !important; letter-spacing: -.025em; color: #fff; margin: 0 0 .7rem; padding: 0; max-width: 560px; }
.stApp .hero p { max-width: 500px; margin: 0; color: rgba(255, 255, 255, .84); font-size: .95rem; line-height: 1.6; }
.stApp .hero code { background: rgba(255, 255, 255, .16); color: #fff; }
.hero-shrimp { position: absolute; right: 9%; top: 14px; height: 178px; transform: rotate(-5deg); z-index: 2; filter: drop-shadow(0 16px 14px rgba(4, 36, 86, .38)); }
.hero-waves { position: absolute; left: 0; bottom: -1px; width: 100%; height: 62px; z-index: 3; }
.hero .b { position: absolute; border-radius: 50%; border: 1.5px solid rgba(255, 255, 255, .38);
  background: radial-gradient(circle at 30% 30%, rgba(255, 255, 255, .4), rgba(255, 255, 255, 0) 62%); }
.hero .b1 { width: 18px; height: 18px; right: 30%; top: 34px; }
.hero .b2 { width: 10px; height: 10px; right: 27%; top: 74px; }
.hero .b3 { width: 26px; height: 26px; right: 4%; top: 52px; }
.hero .b4 { width: 12px; height: 12px; right: 36%; top: 120px; }
.hero .b5 { width: 8px; height: 8px; right: 6%; top: 112px; }
@media (max-width: 900px) { .hero-shrimp, .hero .b { display: none; } .hero { padding: 28px 24px 60px; } }

/* ---------- cards: white solid section card ----------
   Streamlit 1.39: stVerticalBlockBorderWrapper > div > stVerticalBlock.st-key-card*
   Kotak card = wrapper di luar elemen ber-key, jadi wrapper itulah yang dibuat putih. */
[data-testid="stMain"] [data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] [class*="st-key-card"]) {
  gap: 1.15rem;
}
[data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"]:has(> div > [class*="st-key-card"]) {
  background: #ffffff !important;
  background-color: #ffffff !important;
  border: 1px solid var(--line) !important;
  border-radius: 24px !important;
  box-shadow: var(--shadow) !important;
  padding: 1.2rem 1.4rem !important;
  min-width: 0;
}
/* elemen dalam (yang punya class key) transparan, tanpa box dobel */
[data-testid="stMain"] [class*="st-key-card"] {
  background: transparent !important;
  background-color: transparent !important;
  border: none !important;
  box-shadow: none !important;
  min-width: 0;
}

.kpi {
  background: #fff; border: 1px solid var(--line); border-radius: 24px; padding: 18px 20px; box-shadow: var(--shadow);
  min-height: 132px; margin-bottom: 1rem; display: flex; flex-direction: column; gap: 12px; min-width: 0;
}
.kpi-top { display: flex; align-items: center; gap: 10px; min-width: 0; }
.kpi-ico { width: 34px; height: 34px; flex: none; border-radius: 12px; background: var(--sky); color: var(--ocean); display: grid; place-items: center; }
.kpi-ico svg { width: 18px; height: 18px; fill: none; stroke: currentColor; stroke-width: 1.8; stroke-linecap: round; stroke-linejoin: round; }
.kpi-label { font-size: .82rem; font-weight: 500; color: var(--muted); }
.kpi-value { font: 700 1.75rem/1.1 var(--f-num); letter-spacing: -.02em; color: var(--ink); overflow-wrap: anywhere; }
.kpi-bar { height: 8px; border-radius: 99px; background: #E4EFF8; overflow: hidden; }
.kpi-bar i { display: block; height: 100%; border-radius: 99px; background: linear-gradient(90deg, #1E78C8, var(--mint)); }

.stApp .kpi.kpi--accent,
.stApp [data-testid="stTabPanel"] .kpi.kpi--accent {
  background: linear-gradient(140deg, #0E5CA8 0%, #2A8FD6 100%) !important;
  border-color: transparent !important;
  box-shadow: 0 18px 32px -16px rgba(14, 92, 168, .8) !important;
}
.stApp .kpi.kpi--accent .kpi-label { color: rgba(255, 255, 255, .86) !important; }
.stApp .kpi.kpi--accent .kpi-value { color: #fff !important; }
.stApp .kpi.kpi--accent .kpi-ico { background: rgba(255, 255, 255, .22) !important; color: #fff !important; }

[data-testid="stMetric"] { background: #fff; border: 1px solid var(--line); border-radius: 22px; padding: 16px 18px; box-shadow: var(--shadow); min-width: 0; }
[data-testid="stMetricLabel"] p { font-size: .8rem; font-weight: 500; color: var(--muted); }
[data-testid="stMetricValue"], [data-testid="stMetricValue"] div { font-family: var(--f-num) !important; font-weight: 700; font-size: 1.5rem; letter-spacing: -.02em; color: var(--ink); }

/* ---------- class probability bars ---------- */
.pb { display: flex; flex-direction: column; gap: 18px; margin: .25rem 0 1rem; }
.pb-row { display: grid; grid-template-columns: 120px minmax(0, 1fr) 96px; align-items: center; gap: 16px; }
.pb-name { font-weight: 600; font-size: .92rem; color: var(--ink); display: flex; flex-direction: column; gap: 3px; align-items: flex-start; min-width: 0; }
.pb-tag { font-size: .68rem; font-weight: 600; color: #0B6B58; background: #D7F3EA; border-radius: 99px; padding: 2px 8px; }
.pb-track { height: 12px; border-radius: 99px; background: #E4EFF8; overflow: hidden; }
.pb-fill { height: 100%; border-radius: 99px; background: #B9D5EC; min-width: 4px; }
.pb-row.top .pb-fill { background: linear-gradient(90deg, #1E78C8, var(--mint)); }
.pb-val { text-align: right; font: 700 .98rem var(--f-num); color: var(--ink); line-height: 1.25; }
.pb-val small { display: block; font-weight: 500; font-size: .72rem; color: var(--muted); }
@media (max-width: 700px) { .pb-row { grid-template-columns: 84px minmax(0, 1fr) 70px; gap: 10px; } }

/* ---------- tables ---------- */
.tbl {
  border: 1px solid #ffffff !important; border-radius: 18px;
  overflow-x: auto; overflow-y: auto; -webkit-overflow-scrolling: touch;
  max-width: 100%; background: #fff; margin-bottom: 1rem; max-height: 520px;
  box-shadow: var(--shadow) !important;
}
.tbl table { width: 100%; border-collapse: collapse; font-size: .88rem; }
.tbl th { position: sticky; top: 0; z-index: 1; background: #fff; text-align: left; padding: 14px 18px; font-size: .78rem;
  font-weight: 600; color: var(--muted); border-bottom: 1px solid var(--line); white-space: nowrap; }
.tbl td { padding: 13px 18px; border-bottom: 1px solid #EDF3F9; color: var(--ink); white-space: nowrap; }
.tbl tbody tr:last-child td { border-bottom: none; }
.tbl tbody tr:hover td { background: #F7FBFE; }
.tbl th.n, .tbl td.n { text-align: right; }
.tbl td.n { font-family: var(--f-num); font-variant-numeric: tabular-nums; font-weight: 500; }
.tbl td.k { font-weight: 600; }
.tbl.raw { max-height: 360px; margin-bottom: 0; border-radius: 16px; padding-bottom: 2px; }
.tbl.raw th, .tbl.raw td { padding: 9px 14px; font-size: .84rem; }
.tbl.raw thead th { border-bottom: 1px solid var(--line); }
.tbl.raw tbody th { position: static; background: #fff; text-align: left; font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace; font-size: .8rem; font-weight: 600; color: var(--deep); white-space: nowrap; border-bottom: 1px solid #EDF3F9; }
.tbl.raw td.n { font-family: var(--f-num); font-variant-numeric: tabular-nums; font-weight: 500; }
.tbl.raw tbody tr:last-child th,
.tbl.raw tbody tr:last-child td { border-bottom: none !important; }
/* area dalam tabel dibuat putih solid */
.tbl,
.tbl table,
.tbl thead,
.tbl tbody,
.tbl tr,
.tbl th,
.tbl td { background-color: #ffffff !important; }
.tbl tbody tr:hover td { background-color: #F7FBFE !important; }
[data-testid="stMarkdownContainer"]:has(> .tbl),
[data-testid="stMarkdownContainer"]:has(> .tbl) > * { background: transparent; max-width: 100%; min-width: 0; }
[data-testid="stExpander"] details { background: #ffffff !important; max-width: 100%; overflow: hidden; }
.tbl .best { background: #D7F3EA; color: #0B6B58; border-radius: 8px; padding: 3px 9px; font-weight: 700; }
.pill { display: inline-block; padding: 4px 12px; border-radius: 99px; font-size: .76rem; font-weight: 600; }
.pill.blue { background: #DDEBFA; color: #145A9A; }
.pill.green { background: #D7F3EA; color: #0B6B58; }
.pill.red { background: #FFE1DA; color: #B03A24; }
.pill.amber { background: #FFEBC7; color: #8F5A00; }
.pill.gray { background: #E8EFF5; color: #4D6479; }

/* ---------- alerts ---------- */
[data-testid="stAlert"] { border-radius: 18px; }
[data-testid="stAlert"] [data-baseweb="notification"], [data-testid="stAlertContainer"] {
  border: 1px solid var(--line) !important; border-radius: 18px !important; color: var(--ink);
  background: linear-gradient(120deg, #F4FAFE, #DCEEF9) !important; padding: 14px 18px;
}
[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) [data-baseweb="notification"],
[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) [data-testid="stAlertContainer"] {
  background: linear-gradient(120deg, #F0FAF6, #D3F1E6) !important; border-color: #C4EADB !important;
}
[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) [data-baseweb="notification"],
[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) [data-testid="stAlertContainer"] {
  background: linear-gradient(120deg, #FFF8EC, #FFE6C4) !important; border-color: #F8DDB3 !important;
}
[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) [data-baseweb="notification"],
[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) [data-testid="stAlertContainer"] {
  background: linear-gradient(120deg, #FFF2EE, #FFD5CA) !important; border-color: #F8CBBE !important;
}

/* ---------- inputs, tables, expanders, images ---------- */
[data-baseweb="input"], [data-baseweb="base-input"] { border-radius: 14px !important; background: #F4F9FD !important; }
[data-testid="stNumberInput"] [data-baseweb="input"] { border: 1px solid var(--line) !important; }
[data-testid="stNumberInput"] [data-baseweb="input"]:focus-within { border-color: var(--ocean) !important; box-shadow: 0 0 0 3px rgba(23, 105, 180, .15); }
[data-testid="stNumberInput"] input { font-weight: 600; color: var(--ink); }
[data-testid="stNumberInput"] button { border-radius: 10px; color: var(--ocean); }
[data-baseweb="select"] > div { border-radius: 14px; background: #F4F9FD; border: 1px solid var(--line); color: var(--ink); }
[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 16px; overflow: hidden; max-width: 100%; }
[data-testid="stExpander"] { border: none; max-width: 100%; }
[data-testid="stExpander"] details {
  background: #ffffff !important;
  border: 1px solid var(--line) !important;
  border-radius: 18px !important;
  box-shadow: var(--shadow) !important;
  padding: 2px 6px 6px;
  overflow: hidden;
}
[data-testid="stExpander"] summary {
  background: #ffffff !important;
  font-weight: 600;
  color: var(--ink);
  padding: .75rem 1rem;
}
[data-testid="stExpander"] pre { max-width: 100%; overflow-x: auto; }
[data-testid="stImage"] { max-width: 100%; }
[data-testid="stImage"] img { max-width: 100%; height: auto; border-radius: 18px; border: 1px solid var(--line); background: #fff; }
[data-testid="stVegaLiteChart"], [data-testid="stArrowVegaLiteChart"] { border-radius: 16px; overflow: hidden; max-width: 100%; }

:focus-visible { outline: 2px solid var(--ocean); outline-offset: 2px; }
@media (prefers-reduced-motion: reduce) { * { transition: none !important; animation: none !important; } }
</style>
"""

_WAVES = (
    '<svg class="hero-waves" viewBox="0 0 1200 62" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<path d="M0 30 C150 6 300 54 450 30 S750 6 900 30 S1100 50 1200 26 V62 H0Z" fill="rgba(255,255,255,.18)"/>'
    '<path d="M0 46 C160 30 300 58 480 44 S800 30 960 46 S1120 56 1200 42 V62 H0Z" fill="#E9F3FB"/>'
    '</svg>'
)

_BRAND_MARK = (
    '<svg viewBox="0 0 24 24"><path d="M3 9c2.5-2 4.5-2 7 0s4.5 2 7 0 2.5-1.2 4-.6"/>'
    '<path d="M3 15c2.5-2 4.5-2 7 0s4.5 2 7 0 2.5-1.2 4-.6"/></svg>'
)


# ---------------------------------------------------------------- public helpers
def inject_theme() -> None:
    """Inject global CSS. Call once, right after st.set_page_config."""
    css = _CSS
    for i, icon_name in enumerate(_NAV_ICONS):
        css = css.replace(f"__NAV{i}_MUTED__", _svg_data_uri(icon_name, "#6A869C"))
        css = css.replace(f"__NAV{i}_ACTIVE__", _svg_data_uri(icon_name, "#0A4380"))
    st.markdown(css, unsafe_allow_html=True)


def card(name: str):
    """White rounded card (styled via the container's border wrapper)."""
    return st.container(key=f"card-{name}", border=True)


def render_brand() -> None:
    logo = _logo_uri()
    mark = f'<img src="{logo}" alt="Shrimp logo"/>' if logo else _BRAND_MARK
    st.markdown(
        f'<div class="brand"><div class="brand-mark">{mark}</div>'
        '<div><div class="brand-name">Shrimp Disease</div><div class="brand-sub">1D-CNN Classifier</div></div></div>',
        unsafe_allow_html=True,
    )


def render_pipeline(pre: dict[str, Any] | None) -> None:
    """Sidebar card with the saved best pipeline (read-only)."""
    if not pre or not (pre.get("best_scenario") or pre.get("metrics")):
        return
    chips = ""
    metrics = pre.get("metrics")
    if isinstance(metrics, dict):
        for label, key in (("Accuracy", "Accuracy (%)"), ("F1", "F1_Score (%)")):
            val = metrics.get(key)
            if val is not None:
                shown = f"{val:.2f}%" if isinstance(val, (int, float)) else html.escape(str(val))
                chips += f"<span>{label}<b>{shown}</b></span>"
    name = html.escape(str(pre.get("best_scenario") or "Saved model"))
    st.markdown(
        f'<div class="pipe"><div class="pipe-title">Active pipeline</div><div class="pipe-name">{name}</div>'
        f'<div class="pipe-chips">{chips}</div></div>',
        unsafe_allow_html=True,
    )


def render_hero(title: str, caption_html: str) -> None:
    """Ocean banner with the shrimp swimming above the waves."""
    src = _shrimp_uri()
    shrimp = f'<img class="hero-shrimp" src="{src}" alt=""/>' if src else ""
    st.markdown(
        '<div class="hero">'
        '<i class="b b1"></i><i class="b b2"></i><i class="b b3"></i><i class="b b4"></i><i class="b b5"></i>'
        f"<h1>{html.escape(title)}</h1><p>{caption_html}</p>{shrimp}{_WAVES}</div>",
        unsafe_allow_html=True,
    )


def kpi_card(label: str, value: str, icon: str, accent: bool = False, progress: float | None = None) -> str:
    """HTML for one KPI card. progress is 0-100."""
    bar = ""
    if progress is not None:
        pct = max(0.0, min(100.0, float(progress)))
        bar = f'<div class="kpi-bar"><i style="width:{pct:.1f}%"></i></div>'
    tone = " kpi--accent" if accent else ""
    return (
        f'<div class="kpi{tone}"><div class="kpi-top"><span class="kpi-ico">{_svg(icon)}</span>'
        f'<span class="kpi-label">{html.escape(label)}</span></div>'
        f'<div class="kpi-value">{html.escape(value)}</div>{bar}</div>'
    )


def prob_bars(class_names: list[str], probs: list[float]) -> str:
    """HTML horizontal bars for softmax probabilities; the top class is highlighted."""
    top = max(range(len(probs)), key=lambda i: probs[i]) if probs else -1
    rows = []
    for i, (name, p) in enumerate(zip(class_names, probs)):
        pct = max(0.0, min(100.0, p * 100.0))
        is_top = i == top
        tag = '<span class="pb-tag">Predicted</span>' if is_top else ""
        rows.append(
            f'<div class="pb-row{" top" if is_top else ""}">'
            f'<div class="pb-name">{html.escape(str(name))}{tag}</div>'
            f'<div class="pb-track"><div class="pb-fill" style="width:{pct:.2f}%"></div></div>'
            f'<div class="pb-val">{pct:.2f}%<small>{p:.4f}</small></div></div>'
        )
    return f'<div class="pb">{"".join(rows)}</div>'


_PILL_TONES = {"healthy": "green", "wssv": "red", "bg": "blue", "bg_wssv": "amber"}
_BEST_KEYS = ("accuracy", "precision", "recall", "f1", "auc")


def _fmt(v: Any) -> str:
    if v is None or (isinstance(v, float) and v != v):
        return "–"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, int) or (hasattr(v, "dtype") and getattr(v.dtype, "kind", "") in "iu"):
        return str(int(v))
    if isinstance(v, float) or (hasattr(v, "dtype") and getattr(v.dtype, "kind", "") == "f"):
        f = float(v)
        if f == 0 or abs(f) >= 1e-4:
            s = f"{f:.4f}".rstrip("0").rstrip(".")
            return s if s not in ("", "-0") else "0"
        return f"{f:.1e}"
    return str(v)


def raw_row_html(row: pd.Series) -> str:
    """One row shown as Feature | Value (display only, same values)."""
    body = []
    for name, v in row.items():
        text = html.escape(_fmt(v))
        val = f'<span class="pill blue">{text}</span>' if str(name) == "label" else text
        body.append(f"<tr><th>{html.escape(str(name))}</th><td class=\"n\">{val}</td></tr>")
    return (
        '<div class="tbl raw"><table><thead><tr><th>Feature</th><th class="n">Value</th></tr></thead>'
        f'<tbody>{"".join(body)}</tbody></table></div>'
    )


def table_html(df: pd.DataFrame, pill_cols: tuple[str, ...] = (), highlight_best: bool = False) -> str:
    """Render a DataFrame as a clean, light table (display only, same values)."""
    cols = list(df.columns)
    numeric = {c: pd.api.types.is_numeric_dtype(df[c]) for c in cols}
    best: dict[str, float] = {}
    if highlight_best:
        for c in cols:
            if numeric[c] and any(k in str(c).lower() for k in _BEST_KEYS) and df[c].notna().any():
                best[c] = df[c].max()
    head = "".join(f'<th class="{"n" if numeric[c] else ""}">{html.escape(str(c))}</th>' for c in cols)
    body = []
    for _, row in df.iterrows():
        cells = []
        for i, c in enumerate(cols):
            v = row[c]
            text = html.escape(_fmt(v))
            if c in pill_cols:
                tone = _PILL_TONES.get(str(v).strip().lower(), "gray")
                cells.append(f'<td><span class="pill {tone}">{text}</span></td>')
                continue
            if c in best and v == best[c]:
                text = f'<span class="best">{text}</span>'
            klass = "n" if numeric[c] else ("k" if i == 0 else "")
            cells.append(f'<td class="{klass}">{text}</td>')
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f'<div class="tbl"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def render_nav(pages: list[str]) -> str:
    """Sidebar navigation (single button per item so icon and label stay aligned)."""
    if st.session_state.get("page") not in pages:
        st.session_state["page"] = pages[0]
    for i, name in enumerate(pages):
        active = st.session_state["page"] == name
        if st.button(
            name,
            key=f"nav_btn_{i}",
            type="primary" if active else "secondary",
            use_container_width=True,
        ):
            st.session_state["page"] = name
            st.rerun()
    return st.session_state["page"]