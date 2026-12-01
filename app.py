# Esta sección importa las librerías que necesito para armar la app web, trabajar con datos, hacer gráficos y entrenar los modelos de ML
import os
import base64
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)
# Esta sección configura el ícono de la pestaña, el título y el diseño ancho de la página en Streamlit
FAVICON_SVG = (
    "<svg width='24' height='24' viewBox='0 0 24 24' fill='none' "
    "xmlns='http://www.w3.org/2000/svg'>"
    "<rect x='3' y='3' width='18' height='18' rx='5' fill='#10B981'/>"
    "<path d='M8 15L11.5 11L14 13.5L17 9' stroke='#FFFFFF' stroke-width='2.3' "
    "stroke-linecap='round' stroke-linejoin='round'/>"
    "</svg>"
)
FAVICON_B64 = base64.b64encode(FAVICON_SVG.encode("utf-8")).decode("utf-8")

st.set_page_config(
    page_title="HIPERMAXI MIRAFLORES | IA y Machine Learning",
    page_icon=f"data:image/svg+xml;base64,{FAVICON_B64}",
    layout="wide",
    initial_sidebar_state="collapsed"
)
# Esta sección define los estilos visuales (colores oscuros, tarjetas, animaciones y diseño adaptable a celular)
CSS_ESTILOS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@600;700&display=swap');

html, body, .stApp {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    max-width: 100vw;
    overflow-x: hidden;
}
[class*='css'] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}

section[data-testid='stSidebar'], button[data-testid='collapsedControl'], div[data-testid='stSidebarNav'] { display: none !important; }
header[data-testid='stHeader'] { display: none !important; }
div[data-testid='stToolbar'] { display: none !important; }
div[data-testid='stDecoration'] { display: none !important; }
div.block-container { padding-top: 0 !important; margin-top: 0 !important; }
div[data-testid='stStatusWidget'] { display: none !important; }
div[data-testid='stVerticalBlock'] > div:empty { display: none !important; }
.element-container:has(> div:empty) { display: none !important; }
div[data-testid='stMarkdownContainer']:empty { display: none !important; }

@keyframes pulseLive {
    0% { box-shadow: 0 0 0 0 rgba(52, 211, 153, 0.85); }
    70% { box-shadow: 0 0 0 12px rgba(52, 211, 153, 0); }
    100% { box-shadow: 0 0 0 0 rgba(52, 211, 153, 0); }
}
@keyframes iconDrift {
    0%, 100% { transform: translate3d(0, 0, 0) rotateY(0deg) scale(1); }
    50% { transform: translate3d(0, -4px, 10px) rotateY(12deg) scale(1.06); }
}
@keyframes hxIn {
    from { opacity: 0; transform: translate3d(0, 12px, 0); }
    to { opacity: 1; transform: translate3d(0, 0, 0); }
}
@keyframes hxPhotoZoom {
    0%, 100% { transform: scale(1.03); }
    50% { transform: scale(1.08); }
}
@keyframes hxFloatL {
    0%, 100% { transform: translate3d(0px, 0px, 0) rotate(-4deg) scale(1); }
    50% { transform: translate3d(16px, -14px, 0) rotate(4deg) scale(1.06); }
}
@keyframes hxFloatR {
    0%, 100% { transform: translate3d(0px, 0px, 0) rotate(4deg) scale(1); }
    50% { transform: translate3d(-16px, -14px, 0) rotate(-4deg) scale(1.06); }
}
@keyframes hxTitlePro {
    0% { background-position: 0% 50%; transform: translateY(0px) scale(1); }
    50% { background-position: 100% 50%; transform: translateY(-3px) scale(1.02); }
    100% { background-position: 0% 50%; transform: translateY(0px) scale(1); }
}
@keyframes panelTitleFloat {
    0% { background-position: 0% 50%; transform: translateY(0px) scale(1); }
    50% { background-position: 100% 50%; transform: translateY(-2.5px) scale(1.02); }
    100% { background-position: 0% 50%; transform: translateY(0px) scale(1); }
}
@keyframes iconSpinSlow {
    0%, 100% { transform: rotate(0deg) scale(1); }
    50% { transform: rotate(8deg) scale(1.08); }
}

.stApp {
    background-color: #050814;
    background-image:
        linear-gradient(rgba(56, 189, 248, 0.07) 1px, transparent 1px),
        linear-gradient(90deg, rgba(168, 85, 247, 0.07) 1px, transparent 1px),
        radial-gradient(circle at 12% 10%, rgba(16, 185, 129, 0.20), transparent 42%),
        radial-gradient(circle at 88% 16%, rgba(56, 189, 248, 0.22), transparent 44%),
        radial-gradient(circle at 50% 90%, rgba(168, 85, 247, 0.18), transparent 50%);
    background-size: 42px 42px, 42px 42px, 100% 100%, 100% 100%, 100% 100%;
}

.web-topbar {
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 16px;
    background: linear-gradient(125deg, rgba(16, 26, 48, 0.97) 0%, rgba(28, 19, 54, 0.96) 55%, rgba(14, 34, 56, 0.97) 100%);
    border: 1px solid rgba(56, 189, 248, 0.45); border-bottom: 3px solid #34D399;
    border-radius: 18px; padding: 14px 22px; margin-bottom: 18px;
    box-shadow: 0 14px 36px rgba(0, 0, 0, 0.55); animation: hxIn 0.25s ease both;
}
.brand-wrap { display: flex; align-items: center; gap: 13px; min-width: 0; }
.brand-logo-img { height: 44px; width: auto; max-width: 115px; object-fit: contain; background: #FFFFFF; padding: 4px 8px; border-radius: 10px; border: 2px solid #38BDF8; }
.brand-name { font-size: 1.06rem; font-weight: 800; color: #FFFFFF; letter-spacing: -0.01em; }
.brand-loc { font-size: 0.79rem; color: #CBD5E1; font-weight: 500; }
.status-group { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.pill-region { display: inline-flex; align-items: center; gap: 6px; background: rgba(16, 185, 129, 0.22); border: 1px solid rgba(52, 211, 153, 0.58); color: #6EE7B7; padding: 6px 12px; border-radius: 999px; font-size: 0.74rem; font-weight: 700; }
.pill-online { display: inline-flex; align-items: center; gap: 7px; background: rgba(56, 189, 248, 0.22); border: 1px solid rgba(56, 189, 248, 0.58); color: #7DD3FC; padding: 6px 12px; border-radius: 999px; font-size: 0.74rem; font-weight: 700; }
.live-dot { width: 8px; height: 8px; border-radius: 50%; background: #34D399; animation: pulseLive 2s infinite; }

.hx-hero {
    position: relative; overflow: hidden; width: 100vw; max-width: 100vw;
    margin-left: calc(50% - 50vw); margin-right: calc(50% - 50vw); margin-top: 0;
    min-height: 540px; border-radius: 0; margin-bottom: 22px; padding: 32px 36px;
    display: flex; flex-direction: column; justify-content: space-between;
    border-top: 1.5px solid rgba(56, 189, 248, 0.72); border-bottom: 3px solid #34D399;
    background-color: #060A17; box-shadow: 0 22px 58px rgba(0, 0, 0, 0.72), 0 0 36px rgba(56, 189, 248, 0.22);
}
.hx-house { position: absolute; inset: 0; width: 100%; height: 100%; z-index: 0; overflow: hidden; }
.hx-house::after { content: ''; position: absolute; inset: 0; background: radial-gradient(circle at 50% 50%, rgba(4, 10, 24, 0.22) 0%, rgba(4, 10, 24, 0.65) 100%); z-index: 1; }
.hx-house img { width: 100%; height: 100%; object-fit: cover; object-position: center; display: block; border-radius: 0 !important; animation: hxPhotoZoom 15s ease-in-out infinite; }

.hx-content {
    position: relative; z-index: 5; text-align: center; max-width: 960px; margin: auto;
    padding: 14px 26px; border-radius: 20px; background: rgba(6, 12, 26, 0.48);
    border: 1px solid rgba(255, 255, 255, 0.18);
}
.hx-title {
    margin: 0; font-size: 3.4rem; font-weight: 800; line-height: 1.05;
    letter-spacing: 0.08em; text-transform: uppercase;
    background: linear-gradient(90deg, #FFFFFF 0%, #34D399 25%, #38BDF8 50%, #E879F9 75%, #FFFFFF 100%);
    background-size: 240% auto; animation: hxTitlePro 4.5s ease-in-out infinite;
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    filter: drop-shadow(0 0 18px rgba(56, 189, 248, 0.55)) drop-shadow(0 4px 16px rgba(0, 0, 0, 0.92));
}

.hx-stage { position: relative; z-index: 6; display: flex; align-items: center; justify-content: space-between; width: 100%; margin-top: auto; pointer-events: none; }
.hx-col-side { display: flex; gap: 18px; align-items: center; }
.hx-prod { position: relative; width: 96px; height: 96px; border-radius: 50%; overflow: hidden; display: flex; align-items: center; justify-content: center; font-size: 0.85rem; font-weight: 800; color: #F8FAFC; background: rgba(15, 23, 42, 0.9); border: 2.5px solid #34D399; }
.hx-prod img { width: 100%; height: 100%; object-fit: cover; display: block; }
.hx-prod.p1 { border-color: #34D399; box-shadow: 0 0 24px rgba(52, 211, 153, 0.8), 0 12px 26px rgba(0, 0, 0, 0.75); animation: hxFloatL 4.3s ease-in-out infinite; }
.hx-prod.p2 { border-color: #38BDF8; box-shadow: 0 0 24px rgba(56, 189, 248, 0.8), 0 12px 26px rgba(0, 0, 0, 0.75); animation: hxFloatL 5.1s ease-in-out infinite reverse; }
.hx-prod.p3 { border-color: #E879F9; box-shadow: 0 0 24px rgba(232, 121, 249, 0.8), 0 12px 26px rgba(0, 0, 0, 0.75); animation: hxFloatR 4.6s ease-in-out infinite; }
.hx-prod.p4 { border-color: #FBBF24; box-shadow: 0 0 24px rgba(251, 191, 36, 0.8), 0 12px 26px rgba(0, 0, 0, 0.75); animation: hxFloatR 5.4s ease-in-out infinite reverse; }

.ctrl-panel {
    background: linear-gradient(145deg, rgba(16, 26, 48, 0.98) 0%, rgba(22, 18, 46, 0.98) 55%, rgba(11, 22, 40, 0.99) 100%);
    border: 1.5px solid rgba(56, 189, 248, 0.55);
    border-top: 4px solid #34D399;
    border-radius: 20px;
    padding: 20px 24px;
    margin-bottom: 22px;
    box-shadow: 0 16px 40px rgba(0, 0, 0, 0.55), 0 0 24px rgba(56, 189, 248, 0.14);
}
.status-loaded {
    display: inline-flex; align-items: center; gap: 8px;
    padding: 6px 14px; border-radius: 999px;
    font-size: 0.76rem; font-weight: 700; color: #ECFDF5;
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.32), rgba(56, 189, 248, 0.24));
    border: 1px solid rgba(52, 211, 153, 0.75);
}
.badge-web {
    display: inline-flex; align-items: center; gap: 5px;
    padding: 5px 11px; border-radius: 999px;
    font-size: 0.70rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em;
    background: rgba(15, 23, 42, 0.85); color: #E0F2FE; border: 1px solid rgba(56, 189, 248, 0.55);
}
.badge-green { background: rgba(6, 78, 59, 0.85); color: #ECFDF5; border: 1px solid rgba(52, 211, 153, 0.65); }

.hx-map-right {
    border-radius: 14px;
    overflow: hidden;
    border: 1.5px solid rgba(56, 189, 248, 0.45);
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.42);
    background: #0B1222;
}
.hx-map-right iframe {
    width: 100%;
    height: 210px;
    border: 0;
    display: block;
}

.metric-grid-4 { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 18px; margin: 14px 0 20px 0; }
.m-card { position: relative; overflow: hidden; background: linear-gradient(160deg, rgba(24, 37, 64, 0.98) 0%, rgba(10, 15, 29, 0.99) 100%); border: 1px solid rgba(148, 163, 184, 0.28); border-top: 3px solid var(--glow, #38BDF8); border-radius: 16px; padding: 16px 18px; box-shadow: 0 12px 26px rgba(0, 0, 0, 0.48); }
.m-card-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 10px; }
.m-card-title { font-size: 0.84rem; font-weight: 700; color: #E2E8F0; }
.m-icon-box { width: 40px; height: 40px; border-radius: 12px; display: flex; align-items: center; justify-content: center; background: rgba(255, 255, 255, 0.08); border: 1px solid rgba(255, 255, 255, 0.22); flex-shrink: 0; animation: iconDrift 3.6s ease-in-out infinite; }
.m-card-val { font-family: 'JetBrains Mono', monospace; font-size: 1.76rem; font-weight: 700; color: #FFFFFF; line-height: 1.15; margin-bottom: 6px; }
.m-card-sub { font-size: 0.78rem; color: #94A3B8; line-height: 1.38; }

.guide-banner { background: linear-gradient(90deg, rgba(16, 185, 129, 0.18) 0%, rgba(56, 189, 248, 0.16) 55%, rgba(168, 85, 247, 0.16) 100%); border: 1px solid rgba(56, 189, 248, 0.42); border-left: 4px solid #34D399; border-radius: 14px; padding: 14px 18px; margin: 12px 0 16px 0; color: #F8FAFC; font-size: 0.91rem; line-height: 1.54; }

/* CUADRATITOS DE VARIABLES (2 COLUMNAS EN LADO IZQUIERDO) */
.var-box-grid-left {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 12px;
    margin-top: 8px;
    margin-bottom: 14px;
}
.var-box-card {
    background: linear-gradient(155deg, rgba(18, 29, 54, 0.97) 0%, rgba(10, 16, 31, 0.99) 100%);
    border: 1px solid rgba(148, 163, 184, 0.24);
    border-top: 3px solid var(--vc, #38BDF8);
    border-radius: 14px;
    padding: 13px 14px;
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.38);
    display: flex;
    flex-direction: column;
    gap: 6px;
}
.var-box-top {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 8px;
}
.var-box-title {
    font-size: 0.85rem;
    font-weight: 800;
    color: #FFFFFF;
    line-height: 1.25;
}
.var-box-code {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.70rem;
    color: #7DD3FC;
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.28);
    padding: 2px 7px;
    border-radius: 6px;
    display: inline-block;
    width: fit-content;
}
.var-box-badge {
    font-size: 0.65rem;
    font-weight: 800;
    padding: 2px 7px;
    border-radius: 999px;
    color: #FFFFFF;
    background: var(--vc, #38BDF8);
    white-space: nowrap;
    flex-shrink: 0;
}
.var-box-desc {
    font-size: 0.76rem;
    color: #CBD5E1;
    line-height: 1.38;
}
.var-box-need {
    font-size: 0.74rem;
    color: #A7F3D0;
    background: rgba(16, 185, 129, 0.10);
    border-left: 2.5px solid #34D399;
    padding: 5px 8px;
    border-radius: 0 8px 8px 0;
    line-height: 1.36;
}
.var-chart-note {
    background: rgba(15, 23, 42, 0.90);
    border: 1px solid rgba(56, 189, 248, 0.32);
    border-left: 3.5px solid #38BDF8;
    border-radius: 12px;
    padding: 12px 14px;
    color: #CBD5E1;
    font-size: 0.79rem;
    line-height: 1.45;
    margin-top: 8px;
}

.stTabs [data-baseweb='tab-list'] { gap: 10px; background: linear-gradient(90deg, rgba(18, 31, 58, 0.96), rgba(26, 18, 52, 0.96)); padding: 9px; border-radius: 16px; border: 1.5px solid rgba(56, 189, 248, 0.48); box-shadow: 0 10px 26px rgba(56, 189, 248, 0.18); display: flex; flex-wrap: wrap; margin-bottom: 16px; }
.stTabs [data-baseweb='tab'] { height: 42px; border-radius: 11px; padding: 0 16px; color: #CBD5E1; font-weight: 700; background: rgba(30, 41, 59, 0.75); border: 1px solid rgba(148, 163, 184, 0.24); }
.stTabs [aria-selected='true'] { background: linear-gradient(135deg, #10B981 0%, #38BDF8 55%, #A855F7 100%) !important; color: #FFFFFF !important; font-weight: 800 !important; border-color: transparent !important; }

div[data-testid='stPlotlyChart'] { background: rgba(13, 21, 38, 0.90); border: 1px solid rgba(56, 189, 248, 0.30); border-radius: 16px; padding: 8px; margin-bottom: 16px; }
.web-footer { margin-top: 26px; padding: 16px 20px; border-radius: 14px; background: rgba(15, 23, 42, 0.92); border: 1px solid rgba(56, 189, 248, 0.30); display: flex; justify-content: space-between; flex-wrap: wrap; gap: 10px; color: #94A3B8; font-size: 0.82rem; }

div[data-testid='stVerticalBlock']:empty,
div[data-testid='stMarkdownContainer']:empty,
div[data-testid='stMarkdownContainer'] > div:empty,
.element-container:empty,
.element-container:has(> div:empty),
.element-container:has(> div > div:empty) {
    display: none !important;
    height: 0 !important;
    min-height: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
    border: none !important;
}
.hx-panel-hero-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 14px;
    padding: 14px 20px;
    margin-bottom: 14px;
    border-radius: 18px;
    background: linear-gradient(120deg, rgba(15, 28, 54, 0.98), rgba(32, 20, 62, 0.96), rgba(14, 38, 58, 0.98));
    border: 1.5px solid rgba(56, 189, 248, 0.55);
}
.hx-panel-center {
    flex: 1 1 300px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
}
.hx-panel-title-wrap {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 10px;
}
.hx-panel-icon-badge {
    width: 36px;
    height: 36px;
    border-radius: 12px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    background: rgba(56, 189, 248, 0.16);
    border: 1px solid rgba(52, 211, 153, 0.65);
    animation: iconSpinSlow 3.8s ease-in-out infinite;
}
.hx-panel-title-move {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1.18rem;
    font-weight: 800;
    letter-spacing: 0.10em;
    text-transform: uppercase;
    background: linear-gradient(90deg, #FFFFFF 0%, #34D399 30%, #38BDF8 60%, #E879F9 85%, #FFFFFF 100%);
    background-size: 220% auto;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: panelTitleFloat 4.2s ease-in-out infinite;
}
.hx-ctrl-label-row {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-size: 0.80rem;
    font-weight: 700;
    color: #E2E8F0;
    margin-bottom: 4px;
}

@media (max-width: 768px) {
  .var-box-grid-left { grid-template-columns: 1fr; }
  .hx-hero { min-height: 380px; border-radius: 0; padding: 18px 14px; }
  .hx-title { font-size: 2.0rem; }
  .hx-stage { flex-direction: row; justify-content: space-between; gap: 8px; }
  .hx-col-side { gap: 8px; }
  .hx-prod { width: 64px; height: 64px; font-size: 0.82rem; }
  .block-container { padding-left: 0.65rem !important; padding-right: 0.65rem !important; padding-top: 0 !important; }
  .metric-grid-4 { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
  .m-card { padding: 12px 13px; border-radius: 14px; }
  .m-card-val { font-size: 1.38rem; }
  .m-card-title { font-size: 0.77rem; }
  .m-card-sub { font-size: 0.72rem; }
  .m-icon-box { width: 34px; height: 34px; }
  .web-topbar { padding: 12px 14px; border-radius: 14px; }
  .brand-logo-img { height: 36px; max-width: 88px; }
  .brand-name { font-size: 0.92rem; }
  .brand-loc { font-size: 0.72rem; }
  .guide-banner { padding: 12px 14px; font-size: 0.84rem; }
  .stTabs [data-baseweb='tab'] { padding: 0 9px; font-size: 0.78rem; height: 36px; }
  .hx-map-right iframe { height: 190px; }
}
@media (max-width: 600px) {
    .hx-panel-title-move { font-size: 1.0rem; letter-spacing: 0.06em; }
}
</style>
"""

st.markdown(CSS_ESTILOS, unsafe_allow_html=True)

# Esta sección mete un pequeño script para recordar la posición del scroll cuando la página se recarga
components.html(
    """
    <script>
    (function() {
        const doc = window.parent.document;
        const win = window.parent;
        const key = "hx_scroll_y_v1";
        let timer = null;

        function getScrollTarget() {
            const main = doc.querySelector("section.main");
            if (main && main.scrollHeight > main.clientHeight + 20) return main;
            return doc.scrollingElement || doc.documentElement;
        }

        function saveScroll() {
            const el = getScrollTarget();
            const y = (el === doc.scrollingElement || el === doc.documentElement)
                ? (win.scrollY || el.scrollTop || 0)
                : el.scrollTop;
            if (y > 40) {
                sessionStorage.setItem(key, String(y));
            }
        }

        function restoreScroll() {
            const saved = sessionStorage.getItem(key);
            if (!saved) return;
            const y = parseInt(saved, 10);
            if (!y || y <= 40) return;
            const el = getScrollTarget();
            if (el === doc.scrollingElement || el === doc.documentElement) {
                win.scrollTo({ top: y, behavior: "instant" });
            } else {
                el.scrollTop = y;
            }
        }

        doc.addEventListener("scroll", function() {
            if (timer) clearTimeout(timer);
            timer = setTimeout(saveScroll, 90);
        }, { passive: true, capture: true });

        setTimeout(restoreScroll, 60);
        setTimeout(restoreScroll, 220);
    })();
    </script>
    """,
    height=0,
)
# Esta sección guarda los íconos SVG y las funciones para cargar imágenes, la portada, el logo, el mapa y las tarjetas
ICONOS_SVG = {
    "calendar": "<svg width='20' height='20' viewBox='0 0 24 24' fill='none' stroke='#38BDF8' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'><rect x='3' y='4' width='18' height='18' rx='2'/><line x1='16' y1='2' x2='16' y2='6'/><line x1='8' y1='2' x2='8' y2='6'/><line x1='3' y1='10' x2='21' y2='10'/></svg>",
    "box": "<svg width='20' height='20' viewBox='0 0 24 24' fill='none' stroke='#34D399' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'><path d='M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z'/><polyline points='3.27 6.96 12 12.01 20.73 6.96'/><line x1='12' y1='22.08' x2='12' y2='12'/></svg>",
    "trend_up": "<svg width='20' height='20' viewBox='0 0 24 24' fill='none' stroke='#FBBF24' stroke-width='2.3' stroke-linecap='round' stroke-linejoin='round'><polyline points='23 6 13.5 15.5 8.5 10.5 1 18'/><polyline points='17 6 23 6 23 12'/></svg>",
    "pulse_badge": "<svg width='20' height='20' viewBox='0 0 24 24' fill='none' stroke='#FB923C' stroke-width='2.3' stroke-linecap='round' stroke-linejoin='round'><polyline points='22 12 18 12 15 21 9 3 6 12 2 12'/></svg>",
    "ruler": "<svg width='20' height='20' viewBox='0 0 24 24' fill='none' stroke='#FBBF24' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'><path d='M21.3 15.3a2.4 2.4 0 0 1 0 3.4l-2.6 2.6a2.4 2.4 0 0 1-3.4 0L2.7 8.7a2.41 2.41 0 0 1 0-3.4l2.6-2.6a2.41 2.41 0 0 1 3.4 0Z'/><path d='m14.5 12.5 2-2'/><path d='m11.5 9.5 2-2'/><path d='m8.5 6.5 2-2'/><path d='m17.5 15.5 2-2'/></svg>",
    "chart": "<svg width='20' height='20' viewBox='0 0 24 24' fill='none' stroke='#38BDF8' stroke-width='2.3' stroke-linecap='round' stroke-linejoin='round'><line x1='18' y1='20' x2='18' y2='10'/><line x1='12' y1='20' x2='12' y2='4'/><line x1='6' y1='20' x2='6' y2='14'/></svg>",
    "layers": "<svg width='20' height='20' viewBox='0 0 24 24' fill='none' stroke='#34D399' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'><polygon points='12 2 2 7 12 12 22 7 12 2'/><polyline points='2 17 12 22 22 17'/><polyline points='2 12 12 17 22 12'/></svg>",
    "target": "<svg width='20' height='20' viewBox='0 0 24 24' fill='none' stroke='#C084FC' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'><circle cx='12' cy='12' r='10'/><circle cx='12' cy='12' r='6'/><circle cx='12' cy='12' r='2'/></svg>",
    "check": "<svg width='20' height='20' viewBox='0 0 24 24' fill='none' stroke='#34D399' stroke-width='2.4' stroke-linecap='round' stroke-linejoin='round'><path d='M22 11.08V12a10 10 0 1 1-5.93-9.14'/><polyline points='22 4 12 14.01 9 11.01'/></svg>",
    "radar": "<svg width='20' height='20' viewBox='0 0 24 24' fill='none' stroke='#FBBF24' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'><path d='M19.07 4.93a10 10 0 0 0-14.14 0'/><path d='M15.54 8.46a5 5 0 0 0-7.07 0'/><circle cx='12' cy='12' r='1'/><path d='M8.46 15.54a5 5 0 0 0 7.07 0'/><path d='M4.93 19.07a10 10 0 0 0 14.14 0'/></svg>",
    "scale": "<svg width='20' height='20' viewBox='0 0 24 24' fill='none' stroke='#C084FC' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'><path d='m16 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z'/><path d='m2 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z'/><path d='M7 21h10'/><path d='M12 3v18'/><path d='M3 7h2c2 0 5-1 7-2 2 1 5 2 7 2h2'/></svg>",
    "pulse": "<svg width='20' height='20' viewBox='0 0 24 24' fill='none' stroke='#F472B6' stroke-width='2.3' stroke-linecap='round' stroke-linejoin='round'><polyline points='22 12 18 12 15 21 9 3 6 12 2 12'/></svg>",
    "pin": "<svg width='16' height='16' viewBox='0 0 24 24' fill='none' stroke='#34D399' stroke-width='2.3' stroke-linecap='round' stroke-linejoin='round'><path d='M21 10c0 7-9 13-9 13s-9-6-9-13a9 9 0 0 1 18 0z'/><circle cx='12' cy='10' r='3'/></svg>",
    "coin": "<svg width='20' height='20' viewBox='0 0 24 24' fill='none' stroke='#34D399' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'><circle cx='12' cy='12' r='10'/><path d='M16 8h-6a2 2 0 1 0 0 4h4a2 2 0 1 1 0 4H8'/><path d='M12 18V6'/></svg>",
}


@st.cache_data(show_spinner=False)
def _img_local_b64_cached(nombre):
    if os.path.exists(nombre):
        with open(nombre, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        mime = "image/png" if nombre.lower().endswith(".png") else "image/jpeg"
        return f"data:{mime};base64,{b64}"
    return None


def _img_local_b64(candidatos):
    for nombre in candidatos:
        uri = _img_local_b64_cached(nombre)
        if uri:
            return uri
    return None


def obtener_html_portada_hx():
    src_casa = _img_local_b64(["hipermaxi_miraflores.jpg", "hipermaxi_miraflores.png", "hipermaxi_miraflores.jpeg", "escena_hipermaxi.jpg", "escena_hipermaxi.png"])
    src_gaseosa = _img_local_b64(["gaseosa.png", "gaseosa.jpg", "gaseosa.jpeg"])
    src_salmon = _img_local_b64(["salmon.png", "salmon.jpg", "salmon.jpeg", "pescado.png", "pescado.jpg"])
    src_pan = _img_local_b64(["pan.jpg", "pan.png", "pan.jpeg", "pan_blanco.jpg", "pan_blanco.png"])
    src_bombones = _img_local_b64(["bombones.png", "bombones.jpg", "bombones.jpeg", "chocolate.png", "chocolate.jpg"])

    casa_html = (
        f"<img src='{src_casa}' alt='Hipermaxi'/>"
        if src_casa else
        "<div style='width:100%;height:100%;display:flex;align-items:center;justify-content:center;color:#CBD5E1;font-weight:700;'>Coloca hipermaxi_miraflores.jpg en la carpeta del proyecto</div>"
    )

    prod_gaseosa = f"<img src='{src_gaseosa}' alt='Gaseosa'/>" if src_gaseosa else "Gaseosa"
    prod_salmon = f"<img src='{src_salmon}' alt='Salmón'/>" if src_salmon else "Salmón"
    prod_pan = f"<img src='{src_pan}' alt='Pan'/>" if src_pan else "Pan"
    prod_bombones = f"<img src='{src_bombones}' alt='Bombones'/>" if src_bombones else "Bombones"

    return (
        "<div class='hx-hero'>"
        f"<div class='hx-house'>{casa_html}</div>"
        "<div class='hx-content'>"
        "<h1 class='hx-title'>HIPERMAXI</h1>"
        "</div>"
        "<div class='hx-stage'>"
        f"<div class='hx-col-side'><div class='hx-prod p1'>{prod_gaseosa}</div><div class='hx-prod p2'>{prod_salmon}</div></div>"
        f"<div class='hx-col-side'><div class='hx-prod p3'>{prod_pan}</div><div class='hx-prod p4'>{prod_bombones}</div></div>"
        "</div>"
        "</div>"
    )


st.markdown(obtener_html_portada_hx(), unsafe_allow_html=True)


def obtener_html_logo():
    for nombre_archivo in ["logo_hipermaxi.png", "logo_hipermaxi.jpg", "logo_hipermaxi.jpeg", "hipermaxi.png", "hipermaxi.jpg"]:
        uri = _img_local_b64_cached(nombre_archivo)
        if uri:
            return f"<img src='{uri}' class='brand-logo-img' alt='Logo Hipermaxi'/>"
    return (
        "<div style='background:linear-gradient(135deg,#10B981,#38BDF8);"
        "border-radius:10px;padding:7px 11px;font-weight:800;color:#061018;font-size:0.86rem;letter-spacing:0.04em;'>"
        "HIPERMAXI</div>"
    )


def render_mapa_google_pequeno():
    gmap_url = "https://maps.google.com/maps?q=Hipermaxi+Miraflores+Calle+Cuba+1406+La+Paz+Bolivia&t=&z=16&ie=UTF8&iwloc=&output=embed"
    st.markdown(
        f"""
        <div class='hx-map-right'>
            <iframe
                src='{gmap_url}'
                loading='lazy'
                referrerpolicy='no-referrer-when-downgrade'
                allowfullscreen>
            </iframe>
        </div>
        """,
        unsafe_allow_html=True,
    )


def tarjeta_web(clave_icono, titulo, valor, detalle, color_glow="#38BDF8"):
    svg = ICONOS_SVG.get(clave_icono, ICONOS_SVG["chart"])
    return (
        f"<div class='m-card' style='--glow:{color_glow};'>"
        f"<div class='m-card-head'><span class='m-card-title'>{titulo}</span><div class='m-icon-box'>{svg}</div></div>"
        f"<div class='m-card-val'>{valor}</div>"
        f"<div class='m-card-sub'>{detalle}</div>"
        f"</div>"
    )


def aplicar_ejes_espanol(fig, height=390, title=None):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.55)",
        height=height,
        title=title
    )
    return fig


def formatear_ticks_espanol(fig, fechas_serie):
    fechas = pd.to_datetime(fechas_serie)
    if len(fechas) == 0:
        return fig
    meses_cortos = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]
    inicio_mes = fechas.min().to_period("M").to_timestamp()
    fin_mes = fechas.max().to_period("M").to_timestamp()
    rango_meses = pd.date_range(inicio_mes, fin_mes, freq="2MS")
    if len(rango_meses) > 12:
        rango_meses = pd.date_range(inicio_mes, fin_mes, freq="3MS")
    textos = [f"{meses_cortos[f.month - 1]} {f.year}" for f in rango_meses]
    fig.update_xaxes(tickmode="array", tickvals=rango_meses, ticktext=textos)
    return fig

# Esta sección explica cada variable usada en el modelo y muestra su correlación con las ventas diarias
CUADRATITOS_VARIABLES = [
    {
        "titulo": "Fecha del registro",
        "codigo": "date",
        "rol": "Dato Base",
        "color": "#38BDF8",
        "concepto": "Fecha diaria de cada observación de venta.",
        "para_que": "Ordena la serie en el tiempo, permite calcular rezagos y promedios, separa Train/Test y ubica días de semana y festividades.",
    },
    {
        "titulo": "Producto / Ítem",
        "codigo": "producto / item_id",
        "rol": "Dato Base",
        "color": "#34D399",
        "concepto": "Artículo evaluado (Gaseosa, Filete de salmón, Pan blanco, Bombón de chocolate).",
        "para_que": "Aísla la serie de cada producto para pronosticar su demanda propia sin mezclar escalas o comportamientos distintos.",
    },
    {
        "titulo": "Cantidad vendida (Objetivo)",
        "codigo": "quantity",
        "rol": "Objetivo (y)",
        "color": "#FBBF24",
        "concepto": "Unidades vendidas en el día; es la variable objetivo (y) que pronostican los modelos de regresión.",
        "para_que": "Entrena Regresión Lineal y Random Forest, genera variables pasadas y define 'Venta Alta' (> percentil 75) para clasificar.",
    },
    {
        "titulo": "Precio base",
        "codigo": "price_base",
        "rol": "Dato Base",
        "color": "#A855F7",
        "concepto": "Precio unitario de referencia del producto en bolivianos (Bs.).",
        "para_que": "Sirve para obtener el precio de referencia previo ('precio_ayer') y estimar ingresos aproximados en Bs. sobre los pronósticos.",
    },
    {
        "titulo": "Venta del día anterior",
        "codigo": "ventas_ayer",
        "rol": "Pronóstico • t-1",
        "color": "#38BDF8",
        "concepto": "Unidades vendidas exactamente 1 día antes (t - 1).",
        "para_que": "Captura la inercia o ritmo inmediato de venta de ayer para pronosticar hoy; también apoya clasificación y K-Means.",
    },
    {
        "titulo": "Venta hace 7 días",
        "codigo": "ventas_hace_7_dias",
        "rol": "Pronóstico • 7d",
        "color": "#10B981",
        "concepto": "Unidades vendidas 7 días atrás (mismo día de la semana pasada).",
        "para_que": "Es clave para pronosticar porque compara lunes con lunes, viernes con viernes o domingo con domingo según el ciclo semanal.",
    },
    {
        "titulo": "Venta hace 14 días",
        "codigo": "ventas_hace_14_dias",
        "rol": "Pronóstico • 14d",
        "color": "#60A5FA",
        "concepto": "Unidades vendidas 14 días atrás (dos semanas antes).",
        "para_que": "Aporta memoria de dos semanas para ayudar a Regresión Lineal y Random Forest en patrones que se repiten cada quincena.",
    },
    {
        "titulo": "Promedio móvil de 7 días",
        "codigo": "promedio_7_dias",
        "rol": "Pronóstico • Media 7d",
        "color": "#34D399",
        "concepto": "Promedio de ventas de los 7 días anteriores (sin incluir el día actual).",
        "para_que": "Suaviza las subidas y bajadas diarias para mostrar el ritmo reciente de demanda; entra en K-Means como 'promedio7_relativo'.",
    },
    {
        "titulo": "Promedio móvil de 28 días",
        "codigo": "promedio_28_dias",
        "rol": "Pronóstico • Media 28d",
        "color": "#06B6D4",
        "concepto": "Promedio de ventas de los 28 días anteriores (~4 semanas).",
        "para_que": "Representa la tendencia base o nivel de mediano plazo del producto para evitar que un día atípico distorsione el pronóstico.",
    },
    {
        "titulo": "Precio base anterior (Bs.)",
        "codigo": "precio_ayer",
        "rol": "Pronóstico • Precio",
        "color": "#F59E0B",
        "concepto": "Precio unitario (Bs.) del día anterior.",
        "para_que": "Entrega al modelo el nivel de precio previo sin usar datos del mismo día que aún no se cierran.",
    },
    {
        "titulo": "Fin de semana",
        "codigo": "es_fin_de_semana",
        "rol": "Pronóstico • Calendario",
        "color": "#A855F7",
        "concepto": "Indicador binario: 1 si es sábado o domingo; 0 de lunes a viernes.",
        "para_que": "Distingue los días de mayor afluencia o cambio de rutina en tienda para pronosticar y segmentar días en K-Means.",
    },
    {
        "titulo": "Días de la semana",
        "codigo": "dia_1 .. dia_6",
        "rol": "Pronóstico • Días",
        "color": "#EC4899",
        "concepto": "Variables indicadoras (1 o 0) de martes (1) a domingo (6), tomando el lunes como referencia base.",
        "para_que": "Permiten que el modelo ajuste el pronóstico según el día concreto de la semana (por ejemplo, viernes vs. domingo).",
    },
    {
        "titulo": "Ciclo anual (Seno y Coseno)",
        "codigo": "mes_seno, mes_coseno",
        "rol": "Pronóstico • Estacionalidad",
        "color": "#818CF8",
        "concepto": "Transformaciones trigonométricas del mes (seno y coseno de 2π·mes/12).",
        "para_que": "Capturan la estacionalidad anual de forma continua y evitan un salto brusco artificial entre diciembre y enero.",
    },
    {
        "titulo": "Festividades de Bolivia",
        "codigo": "fiesta_carnaval, fiesta_semana_santa, fiesta_difuntos, fiesta_navidad_ano_nuevo",
        "rol": "Pronóstico • Festivos",
        "color": "#F43F5E",
        "concepto": "Indicadores binarios (1 o 0) de ventanas festivas en Bolivia.",
        "para_que": "Ayudan a pronosticar picos estacionales concretos (bebidas en Carnaval, pescado/temporada en Semana Santa, panadería en Difuntos, dulces en Navidad/Año Nuevo).",
    },
]


def render_variables_y_grafica_lado_a_lado(df_model, features, producto_sel):
    st.markdown("#### Variables Necesarias para Pronosticar y su Relación con la Venta")
    col_var_izq, col_graf_der = st.columns([1.35, 1.0], gap="medium")

    with col_var_izq:
        html = ["<div class='var-box-grid-left'>"]
        for item in CUADRATITOS_VARIABLES:
            html.append(
                f"<div class='var-box-card' style='--vc:{item['color']};'>"
                f"<div class='var-box-top'><div class='var-box-title'>{item['titulo']}</div><span class='var-box-badge' style='--vc:{item['color']};'>{item['rol']}</span></div>"
                f"<span class='var-box-code'>{item['codigo']}</span>"
                f"<div class='var-box-desc'><strong>Concepto:</strong> {item['concepto']}</div>"
                f"<div class='var-box-need'><strong>¿Para qué se necesita?</strong> {item['para_que']}</div>"
                f"</div>"
            )
        html.append("</div>")
        st.markdown("".join(html), unsafe_allow_html=True)

    with col_graf_der:
        cols_num = [c for c in features if c in df_model.columns and not c.startswith("dia_")]
        corrs = (
            df_model[cols_num + ["quantity"]]
            .corr(numeric_only=True)["quantity"]
            .drop("quantity")
            .dropna()
            .sort_values(ascending=True)
        )

        nombres_cortos = {
            "ventas_ayer": "Venta ayer (t-1)",
            "ventas_hace_7_dias": "Venta hace 7 días",
            "ventas_hace_14_dias": "Venta hace 14 días",
            "promedio_7_dias": "Media móvil 7d",
            "promedio_28_dias": "Media móvil 28d",
            "precio_ayer": "Precio ayer (Bs.)",
            "es_fin_de_semana": "Fin de semana",
            "mes_seno": "Ciclo anual (Seno)",
            "mes_coseno": "Ciclo anual (Coseno)",
            "fiesta_carnaval": "Carnaval",
            "fiesta_semana_santa": "Semana Santa",
            "fiesta_difuntos": "Todos los Difuntos",
            "fiesta_navidad_ano_nuevo": "Navidad / Año Nuevo",
        }

        df_corr = pd.DataFrame({
            "Variable": [nombres_cortos.get(k, k) for k in corrs.index],
            "Correlación": corrs.values
        })

        fig_corr = px.bar(
            df_corr,
            x="Correlación",
            y="Variable",
            orientation="h",
            color="Correlación",
            color_continuous_scale="Tealgrn",
            range_x=[-0.35, 1.0]
        )
        fig_corr = aplicar_ejes_espanol(
            fig_corr,
            height=450,
            title=f"Correlación con Venta Diaria ({producto_sel})"
        )
        fig_corr.update_layout(yaxis_title="", xaxis_title="Correlación con 'quantity'")
        st.plotly_chart(fig_corr, use_container_width=True)

        st.markdown(
            "<div class='var-chart-note'>"
            "<strong>¿Qué es esta gráfica y por qué sale así?</strong><br>"
            "Mide la relación lineal de cada variable con las unidades vendidas (<strong>quantity</strong>) de "
            "<strong>" + producto_sel + "</strong>. Las medias móviles y rezagos suelen mostrar mayor relación "
            "porque reflejan la inercia reciente, mientras que las festividades aparecen bajas en promedio "
            "porque valen <strong>1</strong> solo unos pocos días al año, pero siguen siendo clave cuando llega su fecha."
            "</div>",
            unsafe_allow_html=True
        )

# 5. CALENDARIO FESTIVO Y ALCANCE DE 4 PRODUCTOS
# Esta sección arma las fechas festivas de Bolivia, genera o limpia los datos de los 4 productos, crea variables de tiempo y pronostica días futuros
PRODUCTOS_ALCANCE = [
    "Gaseosa",
    "Filete de salmón",
    "Pan blanco",
    "Bombón de chocolate",
]


def domingo_pascua(anio):
    a = anio % 19; b = anio // 100; c = anio % 100; d = b // 4; e = b % 4
    f = (b + 8) // 25; g = (b - f + 1) // 3; h = (19 * a + b - d - g + 15) % 30
    i = c // 4; k = c % 4; l = (32 + 2 * e + 2 * i - h - k) % 7; m = (a + 11 * h + 22 * l) // 451
    mes = (h + l - 7 * m + 114) // 31; dia = (h + l - 7 * m + 114) % 31 + 1
    return pd.Timestamp(anio, mes, dia)


def obtener_calendario(anios):
    filas = []
    for anio in anios:
        pascua = domingo_pascua(anio)
        carnaval = pascua - pd.Timedelta(days=48)
        viernes_santo = pascua - pd.Timedelta(days=2)
        filas += [
            {"festividad": "Carnaval", "col": "fiesta_carnaval", "inicio": carnaval - pd.Timedelta(days=7), "fin": carnaval + pd.Timedelta(days=2)},
            {"festividad": "Semana Santa", "col": "fiesta_semana_santa", "inicio": viernes_santo - pd.Timedelta(days=7), "fin": viernes_santo + pd.Timedelta(days=1)},
            {"festividad": "Todos los Difuntos", "col": "fiesta_difuntos", "inicio": pd.Timestamp(anio, 10, 26), "fin": pd.Timestamp(anio, 11, 3)},
            {"festividad": "Navidad / Año Nuevo", "col": "fiesta_navidad_ano_nuevo", "inicio": pd.Timestamp(anio, 12, 18), "fin": pd.Timestamp(anio + 1, 1, 2)},
        ]
    return pd.DataFrame(filas)


@st.cache_data(show_spinner=False)
def cargar_datos_simulados():
    np.random.seed(42)
    fechas = pd.date_range("2022-08-28", "2024-09-26", freq="D")
    cal = obtener_calendario([2022, 2023, 2024])

    config_productos = {
        "Gaseosa": {"base": 260, "std": 50, "precio": 11.5, "pico_col": "fiesta_carnaval", "mult": 1.45},
        "Filete de salmón": {"base": 85, "std": 25, "precio": 48.0, "pico_col": "fiesta_semana_santa", "mult": 2.10},
        "Pan blanco": {"base": 310, "std": 45, "precio": 1.5, "pico_col": "fiesta_difuntos", "mult": 1.65},
        "Bombón de chocolate": {"base": 140, "std": 38, "precio": 26.0, "pico_col": "fiesta_navidad_ano_nuevo", "mult": 2.25},
    }

    registros = []
    for prod, cfg in config_productos.items():
        df = pd.DataFrame({"date": fechas, "producto": prod})
        for col in ["fiesta_carnaval", "fiesta_semana_santa", "fiesta_difuntos", "fiesta_navidad_ano_nuevo"]:
            df[col] = 0
        for _, r in cal.iterrows():
            mask = (df["date"] >= r["inicio"]) & (df["date"] <= r["fin"])
            df.loc[mask, r["col"]] = 1

        estacional = 1 + 0.14 * np.sin(2 * np.pi * df["date"].dt.dayofyear / 365.25)
        efecto_finde = np.where(df["date"].dt.dayofweek >= 5, 1.16, 0.96)
        efecto_fiesta = np.where(df[cfg["pico_col"]] == 1, cfg["mult"], 1.0)

        ruido = np.random.normal(0, cfg["std"], len(df))
        df["quantity"] = np.maximum(10, (cfg["base"] * estacional * efecto_finde * efecto_fiesta) + ruido).round(2)
        df["price_base"] = (cfg["precio"] + np.random.normal(0, 0.4, len(df))).round(2)
        registros.append(df)

    return pd.concat(registros, ignore_index=True)


def obtener_excluidos_catalogo(fuente_catalog):
    excluidos = set()
    if fuente_catalog is None:
        return excluidos
    try:
        df_cat = pd.read_csv(fuente_catalog, dtype=str)
        df_cat.columns = [c.strip().lower() for c in df_cat.columns]
        if "item_id" not in df_cat.columns:
            return excluidos
        cols_texto = [c for c in df_cat.columns if c != "item_id"]
        for _, row in df_cat.iterrows():
            iid = str(row["item_id"]).strip()
            if not iid or iid == "nan":
                continue
            texto = " ".join(str(row[c]).strip().lower() for c in cols_texto if pd.notna(row[c]))
            if "grupo auxiliar" in texto:
                excluidos.add(iid)
    except Exception:
        pass
    return excluidos


def cargar_precios_historicos(fuente_precios, store_id=1):
    if fuente_precios is None:
        return None
    try:
        df_p = pd.read_csv(fuente_precios, dtype={"item_id": str})
        df_p.columns = [c.strip().lower() for c in df_p.columns]
        if "item_id" not in df_p.columns:
            return None
        if "store_id" in df_p.columns:
            df_p["store_num"] = pd.to_numeric(df_p["store_id"], errors="coerce")
            df_p = df_p[df_p["store_num"] == store_id]

        col_fecha = next((c for c in ["date", "fecha", "start_date", "valid_from"] if c in df_p.columns), None)
        col_precio = next((c for c in ["price_base", "price", "precio", "regular_price", "current_price"] if c in df_p.columns), None)
        if not col_fecha or not col_precio:
            return None

        df_p["date"] = pd.to_datetime(df_p[col_fecha], errors="coerce")
        df_p["precio_hist"] = pd.to_numeric(df_p[col_precio], errors="coerce")
        df_p = df_p.dropna(subset=["item_id", "date", "precio_hist"])
        df_p = df_p[df_p["precio_hist"] > 0]
        if df_p.empty:
            return None

        return df_p.groupby(["item_id", "date"], as_index=False)["precio_hist"].mean()
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def procesar_archivos_csv(fuente_sales, fuente_catalog=None, fuente_precios=None, store_id=1):
    excluidos = obtener_excluidos_catalogo(fuente_catalog)
    df_precios = cargar_precios_historicos(fuente_precios, store_id=store_id)
    cal = obtener_calendario([2022, 2023, 2024])

    partes = []
    cols_posibles = ["date", "item_id", "quantity", "price_base", "store_id"]

    for bloque in pd.read_csv(fuente_sales, dtype={"item_id": str}, chunksize=250_000):
        bloque.columns = [c.strip().lower() for c in bloque.columns]
        cols_presentes = [c for c in cols_posibles if c in bloque.columns]
        if not {"date", "item_id", "quantity"}.issubset(set(cols_presentes)):
            continue
        sub = bloque[cols_presentes].copy()
        if "store_id" in sub.columns:
            sub["store_num"] = pd.to_numeric(sub["store_id"], errors="coerce")
            sub = sub[sub["store_num"] == store_id]
        if excluidos:
            sub = sub[~sub["item_id"].isin(excluidos)]
        if not sub.empty:
            partes.append(sub)

    if not partes:
        return cargar_datos_simulados(), False

    df = pd.concat(partes, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
    df["price_base"] = pd.to_numeric(df["price_base"], errors="coerce") if "price_base" in df.columns else np.nan
    df = df.dropna(subset=["date", "item_id", "quantity"])
    df = df[df["quantity"] >= 0]

    top_ids = list(df.groupby("item_id")["quantity"].count().sort_values(ascending=False).head(4).index)
    if not top_ids:
        return cargar_datos_simulados(), False

    df = df[df["item_id"].isin(top_ids)].copy()

    if df_precios is not None and not df_precios.empty:
        df = df.merge(df_precios, on=["item_id", "date"], how="left")
        df["price_base"] = df["price_base"].fillna(df["precio_hist"])
        df = df.drop(columns=["precio_hist"])

    mapa_4 = {iid: PRODUCTOS_ALCANCE[i] for i, iid in enumerate(top_ids) if i < len(PRODUCTOS_ALCANCE)}
    df["producto"] = df["item_id"].map(mapa_4)
    df = df.dropna(subset=["producto"])

    diario = df.groupby(["producto", "date"], as_index=False).agg(
        quantity=("quantity", "sum"),
        price_base=("price_base", "mean")
    )
    diario["price_base"] = diario.groupby("producto")["price_base"].ffill().bfill().fillna(15.0)
    diario = diario[diario["producto"].isin(PRODUCTOS_ALCANCE)].copy()

    for col in ["fiesta_carnaval", "fiesta_semana_santa", "fiesta_difuntos", "fiesta_navidad_ano_nuevo"]:
        diario[col] = 0
    for _, r in cal.iterrows():
        mask = (diario["date"] >= r["inicio"]) & (diario["date"] <= r["fin"])
        diario.loc[mask, r["col"]] = 1

    return diario, True


@st.cache_data(show_spinner=False)
def ingenieria_variables(df_prod):
    df = df_prod.sort_values("date").set_index("date").copy()
    df["ventas_ayer"] = df["quantity"].shift(1)
    df["ventas_hace_7_dias"] = df["quantity"].shift(7)
    df["ventas_hace_14_dias"] = df["quantity"].shift(14)
    df["promedio_7_dias"] = df["quantity"].shift(1).rolling(7).mean()
    df["promedio_28_dias"] = df["quantity"].shift(1).rolling(28).mean()
    df["precio_ayer"] = df["price_base"].shift(1)
    df["es_fin_de_semana"] = (df.index.dayofweek >= 5).astype(int)
    for d in range(1, 7):
        df[f"dia_{d}"] = (df.index.dayofweek == d).astype(int)
    df["mes_seno"] = np.sin(2 * np.pi * df.index.month / 12)
    df["mes_coseno"] = np.cos(2 * np.pi * df.index.month / 12)
    return df.dropna()


def pronosticar_futuro(df_hist, modelo_reg, modelo_cls, features, dias_futuros, festividad_futura):
    serie_ventas = list(df_hist["quantity"].astype(float))
    precio_ref = float(df_hist["price_base"].iloc[-1])
    ultima_fecha = df_hist.index.max()
    cal = obtener_calendario([ultima_fecha.year, ultima_fecha.year + 1])

    mapa_f = {
        "Carnaval": "fiesta_carnaval",
        "Semana Santa": "fiesta_semana_santa",
        "Todos los Difuntos": "fiesta_difuntos",
        "Navidad / Año Nuevo": "fiesta_navidad_ano_nuevo"
    }

    filas_futuras = []
    for paso in range(1, dias_futuros + 1):
        fecha_f = ultima_fecha + pd.Timedelta(days=paso)
        ventas_ayer = serie_ventas[-1]
        ventas_7d = serie_ventas[-7] if len(serie_ventas) >= 7 else np.mean(serie_ventas)
        ventas_14d = serie_ventas[-14] if len(serie_ventas) >= 14 else np.mean(serie_ventas)
        prom_7d = float(np.mean(serie_ventas[-7:]))
        prom_28d = float(np.mean(serie_ventas[-28:]))
        es_finde = int(fecha_f.dayofweek >= 5)

        fila = {
            "ventas_ayer": ventas_ayer,
            "ventas_hace_7_dias": ventas_7d,
            "ventas_hace_14_dias": ventas_14d,
            "promedio_7_dias": prom_7d,
            "promedio_28_dias": prom_28d,
            "precio_ayer": precio_ref,
            "es_fin_de_semana": es_finde,
            "mes_seno": np.sin(2 * np.pi * fecha_f.month / 12),
            "mes_coseno": np.cos(2 * np.pi * fecha_f.month / 12),
            "fiesta_carnaval": 0,
            "fiesta_semana_santa": 0,
            "fiesta_difuntos": 0,
            "fiesta_navidad_ano_nuevo": 0,
        }
        for d in range(1, 7):
            fila[f"dia_{d}"] = int(fecha_f.dayofweek == d)

        if festividad_futura == "Automática (Calendario Bolivia)":
            for _, r in cal.iterrows():
                if r["inicio"] <= fecha_f <= r["fin"]:
                    fila[r["col"]] = 1
        elif festividad_futura in mapa_f:
            fila[mapa_f[festividad_futura]] = 1

        X_f = pd.DataFrame([fila])[features]
        pred_q = max(0.0, float(modelo_reg.predict(X_f)[0]))
        prob_p = float(modelo_cls.predict_proba(X_f)[0][1])

        serie_ventas.append(pred_q)
        filas_futuras.append({
            "Fecha": fecha_f.strftime("%Y-%m-%d"),
            "Día": ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"][fecha_f.dayofweek],
            "Pronóstico (Unid.)": round(pred_q, 1),
            "Ingreso Est. (Bs.)": round(pred_q * precio_ref, 2),
            "Prob. Venta Alta": f"{prob_p:.1%}",
            "Estado": "Venta Alta" if prob_p >= 0.5 else "Normal"
        })

    return pd.DataFrame(filas_futuras), precio_ref

# Esta sección dibuja la barra superior con el nombre de la sucursal de Miraflores y los indicadores de estado
logo_html = obtener_html_logo()

st.markdown(
    f"<div class='web-topbar'>"
    f"<div class='brand-wrap'>{logo_html}"
    f"<div><div class='brand-name'>HIPERMAXI • SUCURSAL MIRAFLORES (SIMULACIÓN ACADÉMICA)</div>"
    f"<div class='brand-loc'>Calle Cuba N.° 1406 esq. Av. Brasil • La Paz, Bolivia</div></div></div>"
    f"<div class='status-group'>"
    f"<span class='pill-region'>{ICONOS_SVG['pin']}<span>Bolivia • Miraflores</span></span>"
    f"<span class='pill-online'><span class='live-dot'></span><span>IA + Machine Learning</span></span>"
    f"</div></div>",
    unsafe_allow_html=True
)

# Esta sección carga los CSV si existen (o datos simulados), muestra el mapa y pone los filtros de producto, fecha y grupos
ruta_sales = "sales.csv" if os.path.exists("sales.csv") else None
ruta_catalog = "catalog.csv" if os.path.exists("catalog.csv") else None
ruta_precios = "price_history.csv" if os.path.exists("price_history.csv") else None

if ruta_sales is not None:
    archivos_detectados = [n for n, ok in [("sales.csv", bool(ruta_sales)), ("catalog.csv", bool(ruta_catalog)), ("price_history.csv", bool(ruta_precios))] if ok]
    df_raw, uso_real = procesar_archivos_csv(
        ruta_sales,
        fuente_catalog=ruta_catalog,
        fuente_precios=ruta_precios,
        store_id=1
    )
    mensaje_exito_actual = (
        f"Carga exitosa de {', '.join(archivos_detectados)}"
        if uso_real else "Carga exitosa del alcance referencial Miraflores"
    )
else:
    df_raw = cargar_datos_simulados()
    mensaje_exito_actual = "Carga exitosa del alcance referencial Miraflores (2022–2024)"

opciones_alcance = [p for p in PRODUCTOS_ALCANCE if p in df_raw["producto"].unique()]
if not opciones_alcance:
    df_raw = cargar_datos_simulados()
    opciones_alcance = PRODUCTOS_ALCANCE

st.markdown("<div class='ctrl-panel'>", unsafe_allow_html=True)
st.markdown(
    f"""
    <div class='hx-panel-hero-bar'>
        <div>
            <span class='badge-web badge-green'>BI + ML</span>
            <span class='badge-web'>Pronóstico</span>
        </div>
        <div class='hx-panel-center'>
            <div class='hx-panel-title-wrap'>
                <span class='hx-panel-icon-badge'>{ICONOS_SVG['radar']}</span>
                <span class='hx-panel-title-move'>PANEL DE CONTROL PREDICTIVO</span>
            </div>
        </div>
        <div>
            <span class='status-loaded'>{ICONOS_SVG['check']}<span>{mensaje_exito_actual}</span></span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

col_ctrl, col_mapa = st.columns([1.45, 1.0], vertical_alignment="center")
with col_ctrl:
    f1, f2 = st.columns(2)
    with f1:
        st.markdown(f"<div class='hx-ctrl-label-row'>{ICONOS_SVG['box']}<span>Producto (Ítem) a predecir</span></div>", unsafe_allow_html=True)
        producto_sel = st.selectbox("Producto (Ítem) a predecir:", opciones_alcance, label_visibility="collapsed", key="hx_prod_sel")
    with f2:
        st.markdown(f"<div class='hx-ctrl-label-row'>{ICONOS_SVG['calendar']}<span>Fecha de corte (Train / Test)</span></div>", unsafe_allow_html=True)
        fecha_corte = st.date_input("Fecha de corte (Train / Test):", value=pd.to_datetime("2024-01-01"), label_visibility="collapsed", key="hx_fecha_corte")

    f3, f4 = st.columns([1.4, 0.85], vertical_alignment="bottom")
    with f3:
        st.markdown(f"<div class='hx-ctrl-label-row'>{ICONOS_SVG['layers']}<span>Grupos K-Means</span></div>", unsafe_allow_html=True)
        k_clusters = st.slider("Grupos K-Means:", min_value=2, max_value=5, value=3, label_visibility="collapsed", key="hx_k_clusters")
    with f4:
        st.markdown(f"<div class='hx-ctrl-label-row'>{ICONOS_SVG['pulse']}<span>Actualizar</span></div>", unsafe_allow_html=True)
        if st.button("Recargar CSV / Datos", use_container_width=True, key="hx_btn_recargar"):
            st.cache_data.clear()
            st.rerun()

with col_mapa:
    render_mapa_google_pequeno()

st.markdown("</div>", unsafe_allow_html=True)

# 8. ENTRENAMIENTO DE MODELOS
# Esta sección separa los datos en entrenamiento y prueba, y entrena Regresión Lineal, Random Forest y Regresión Logística
df_prod_raw = df_raw[df_raw["producto"] == producto_sel]
df_model = ingenieria_variables(df_prod_raw)

FEATURES = [
    "ventas_ayer", "ventas_hace_7_dias", "promedio_7_dias", "promedio_28_dias",
    "precio_ayer", "es_fin_de_semana",
    "fiesta_carnaval", "fiesta_semana_santa", "fiesta_difuntos", "fiesta_navidad_ano_nuevo",
    "ventas_hace_14_dias",
    "dia_1", "dia_2", "dia_3", "dia_4", "dia_5", "dia_6",
    "mes_seno", "mes_coseno"
]

train = df_model[df_model.index < pd.to_datetime(fecha_corte)]
test = df_model[df_model.index >= pd.to_datetime(fecha_corte)]

if len(train) < 10 or len(test) < 5:
    st.error("El rango de entrenamiento o prueba es muy pequeño para esa fecha de corte.")
    st.stop()

X_tr, y_tr = train[FEATURES], train["quantity"]
X_te, y_te = test[FEATURES], test["quantity"]

lr = LinearRegression().fit(X_tr, y_tr)
rf = RandomForestRegressor(n_estimators=180, random_state=42).fit(X_tr, y_tr)

pred_lr = lr.predict(X_te)
pred_rf = rf.predict(X_te)
mae_ref_7d = mean_absolute_error(y_te, test["ventas_hace_7_dias"])

umbral_alto = y_tr.quantile(0.75)
y_tr_cls = (y_tr > umbral_alto).astype(int)
y_te_cls = (y_te > umbral_alto).astype(int)

log_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_tr, y_tr_cls)
prob_alta = log_model.predict_proba(X_te)[:, 1]
pred_cls = (prob_alta >= 0.5).astype(int)

media_q = float(df_model["quantity"].mean())
mediana_q = float(df_model["quantity"].median())
desv_q = float(df_model["quantity"].std())
rango_q = float(df_model["quantity"].max() - df_model["quantity"].min())

# 9. PESTAÑAS DE ANALÍTICA Y MACHINE LEARNING
# Esta sección arma las 5 pestañas principales con las gráficas, tablas y resultados del análisis y los modelos
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Exploración y Variables",
    "2. Pronóstico y Modelos",
    "3. Pronóstico Futuro",
    "4. Clasificación y K-Means",
    "5. Simulador de Escenarios"
])

# Esta pestaña muestra estadísticas básicas, la serie histórica con festivos, las tarjetas de variables y su correlación
with tab1:
    st.markdown(
        "<div class='metric-grid-4'>"
        + tarjeta_web("box", "Media (μ) y Mediana", f"{media_q:.1f} / {mediana_q:.1f}", f"Ítem: {producto_sel} • Rango: {rango_q:.1f}", "#38BDF8")
        + tarjeta_web("radar", "Desviación Estándar (σ)", f"{desv_q:.1f}", f"Varianza (σ²): {desv_q**2:,.0f}", "#A855F7")
        + tarjeta_web("trend_up", "Pico Máximo Histórico", f"{df_model['quantity'].max():.1f}", f"Mínimo: {df_model['quantity'].min():.1f} unid.", "#FBBF24")
        + tarjeta_web("pulse_badge", "Umbral Venta Alta (P75)", f"{umbral_alto:.1f}", "Percentil 75 en entrenamiento", "#34D399")
        + "</div>",
        unsafe_allow_html=True
    )

    fig_hist = go.Figure()
    fig_hist.add_trace(go.Scatter(
        x=df_model.index, y=df_model["quantity"],
        mode="lines", name="Venta Diaria",
        line=dict(color="#38BDF8", width=2.3),
        fill="tozeroy", fillcolor="rgba(56, 189, 248, 0.12)"
    ))
    fig_hist.add_trace(go.Scatter(
        x=df_model.index, y=df_model["promedio_28_dias"],
        mode="lines", name="Promedio Móvil 28 Días",
        line=dict(color="#FBBF24", width=2.6, dash="dot")
    ))

    cal_plot = obtener_calendario([2022, 2023, 2024])
    colores_fiesta = {
        "Carnaval": "#F43F5E",
        "Semana Santa": "#F59E0B",
        "Todos los Difuntos": "#A855F7",
        "Navidad / Año Nuevo": "#10B981"
    }
    for _, r in cal_plot.iterrows():
        if r["fin"] >= df_model.index.min() and r["inicio"] <= df_model.index.max():
            fig_hist.add_vrect(
                x0=r["inicio"], x1=r["fin"],
                fillcolor=colores_fiesta[r["festividad"]], opacity=0.18, line_width=0
            )

    fig_hist = aplicar_ejes_espanol(fig_hist, height=390, title=f"Serie Diaria de {producto_sel}, Media Móvil (28d) y Festividades")
    fig_hist = formatear_ticks_espanol(fig_hist, df_model.index)
    fig_hist.update_layout(legend=dict(orientation="h", y=1.13))
    st.plotly_chart(fig_hist, use_container_width=True)

    render_variables_y_grafica_lado_a_lado(df_model, FEATURES, producto_sel)

# Esta pestaña compara las ventas reales con las predicciones de Regresión Lineal y Random Forest en el periodo de prueba
with tab2:
    mae_lr = mean_absolute_error(y_te, pred_lr)
    rmse_lr = np.sqrt(mean_squared_error(y_te, pred_lr))
    r2_lr = r2_score(y_te, pred_lr)

    mae_rf = mean_absolute_error(y_te, pred_rf)
    rmse_rf = np.sqrt(mean_squared_error(y_te, pred_rf))
    r2_rf = r2_score(y_te, pred_rf)

    st.markdown(
        "<div class='metric-grid-4'>"
        + tarjeta_web("ruler", "MAE Regresión Lineal", f"{mae_lr:.2f}", f"Ref. 7 días: {mae_ref_7d:.2f} • RMSE: {rmse_lr:.2f}", "#FBBF24")
        + tarjeta_web("chart", "R² Regresión Lineal", f"{r2_lr:.3f}", "Varianza explicada en prueba", "#38BDF8")
        + tarjeta_web("layers", "MAE Random Forest", f"{mae_rf:.2f}", f"RMSE: {rmse_rf:.2f} • R²: {r2_rf:.3f}", "#34D399")
        + tarjeta_web("target", "R² Random Forest", f"{r2_rf:.3f}", "Capacidad no lineal en prueba", "#A855F7")
        + "</div>",
        unsafe_allow_html=True
    )

    fig_pred = go.Figure()
    fig_pred.add_trace(go.Scatter(x=test.index, y=y_te, name="Venta Real", line=dict(color="#38BDF8", width=2.6)))
    fig_pred.add_trace(go.Scatter(x=test.index, y=pred_lr, name="Pronóstico Regresión Lineal", line=dict(color="#FBBF24", width=2.3, dash="dash")))
    fig_pred.add_trace(go.Scatter(x=test.index, y=pred_rf, name="Pronóstico Random Forest", line=dict(color="#34D399", width=2.6)))
    fig_pred = aplicar_ejes_espanol(fig_pred, height=390, title="Venta Real vs. Pronóstico Lineal y Random Forest (Periodo de Prueba)")
    fig_pred = formatear_ticks_espanol(fig_pred, test.index)
    fig_pred.update_layout(legend=dict(orientation="h", y=1.13))
    st.plotly_chart(fig_pred, use_container_width=True)

    c_left, c_right = st.columns(2)
    with c_left:
        imp = pd.DataFrame({
            "Variable": [
                {
                    "ventas_ayer": "Venta del día anterior",
                    "ventas_hace_7_dias": "Venta hace 7 días",
                    "promedio_7_dias": "Promedio móvil 7 días",
                    "promedio_28_dias": "Promedio móvil 28 días",
                    "precio_ayer": "Precio base anterior (Bs.)",
                    "es_fin_de_semana": "Fin de semana",
                    "fiesta_carnaval": "Festividad: Carnaval",
                    "fiesta_semana_santa": "Festividad: Semana Santa",
                    "fiesta_difuntos": "Festividad: Todos los Difuntos",
                    "fiesta_navidad_ano_nuevo": "Festividad: Navidad / Año Nuevo",
                    "ventas_hace_14_dias": "Venta hace 14 días",
                    "dia_1": "Día: Martes",
                    "dia_2": "Día: Miércoles",
                    "dia_3": "Día: Jueves",
                    "dia_4": "Día: Viernes",
                    "dia_5": "Día: Sábado",
                    "dia_6": "Día: Domingo",
                    "mes_seno": "Ciclo anual: Seno del mes",
                    "mes_coseno": "Ciclo anual: Coseno del mes",
                }[f] for f in FEATURES
            ],
            "Importancia": rf.feature_importances_
        }).sort_values("Importancia", ascending=True).tail(8)
        fig_imp = px.bar(
            imp, x="Importancia", y="Variable", orientation="h",
            color="Importancia", color_continuous_scale="Turbo"
        )
        fig_imp = aplicar_ejes_espanol(fig_imp, height=360, title="Top 8 Variables Más Influyentes (Random Forest)")
        fig_imp.update_layout(yaxis_title="")
        st.plotly_chart(fig_imp, use_container_width=True)

    with c_right:
        df_comp = pd.DataFrame({
            "Fecha": test.index.strftime("%Y-%m-%d"),
            "Venta Real": y_te.values,
            "Pronóstico RF": np.round(pred_rf, 1),
            "Pronóstico Lineal": np.round(pred_lr, 1),
            "Error Abs. (RF)": np.round(np.abs(y_te.values - pred_rf), 1)
        })
        st.markdown("#### Detalle de Pronóstico en Prueba (Últimos 15 Días)")
        st.dataframe(df_comp.tail(15), use_container_width=True, hide_index=True, height=315)

# Esta pestaña proyecta las ventas, ingresos estimados y días de venta alta para los próximos días elegidos
with tab3:
    st.markdown(
        "<div class='guide-banner'><strong>Pronóstico exploratorio hacia adelante:</strong> Proyecta los próximos días "
        "a partir del último dato histórico disponible. Es un escenario exploratorio y no reemplaza datos recientes ni control de inventario.</div>",
        unsafe_allow_html=True
    )

    pf1, pf2, pf3 = st.columns([1, 1.4, 1])
    horizonte_dias = pf1.selectbox("Horizonte de pronóstico:", [7, 14, 21, 30], index=1, key="fut_horizonte")
    fest_futura = pf2.selectbox(
        "Escenario festivo futuro:",
        ["Automática (Calendario Bolivia)", "Ninguna (Día Normal)", "Carnaval", "Semana Santa", "Todos los Difuntos", "Navidad / Año Nuevo"],
        key="fut_fest"
    )
    modelo_futuro = pf3.selectbox("Modelo de pronóstico:", ["Random Forest", "Regresión Lineal"], key="fut_modelo")

    reg_elegido = rf if modelo_futuro == "Random Forest" else lr
    df_futuro, precio_actual = pronosticar_futuro(df_model, reg_elegido, log_model, FEATURES, horizonte_dias, fest_futura)

    total_unid_fut = df_futuro["Pronóstico (Unid.)"].sum()
    prom_unid_fut = df_futuro["Pronóstico (Unid.)"].mean()
    total_ing_fut = df_futuro["Ingreso Est. (Bs.)"].sum()
    dias_pico_fut = int((df_futuro["Estado"] == "Venta Alta").sum())

    st.markdown(
        "<div class='metric-grid-4'>"
        + tarjeta_web("box", f"Total Proyectado ({horizonte_dias}d)", f"{total_unid_fut:,.0f}", f"Media diaria: {prom_unid_fut:.1f} unid.", "#38BDF8")
        + tarjeta_web("coin", "Ingreso Estimado", f"Bs. {total_ing_fut:,.0f}", f"Precio ref.: Bs. {precio_actual:.2f}", "#34D399")
        + tarjeta_web("pulse_badge", "Días de Venta Alta", f"{dias_pico_fut} días", f"En los próximos {horizonte_dias} días", "#F59E0B")
        + tarjeta_web("chart", "Modelo Activo", modelo_futuro, f"Escenario: {fest_futura}", "#A855F7")
        + "</div>",
        unsafe_allow_html=True
    )

    fig_fut = px.bar(
        df_futuro, x="Fecha", y="Pronóstico (Unid.)", color="Estado",
        color_discrete_map={"Venta Alta": "#F59E0B", "Normal": "#38BDF8"}
    )
    fig_fut = aplicar_ejes_espanol(fig_fut, height=370, title=f"Pronóstico Diario Próximos {horizonte_dias} Días ({modelo_futuro})")
    st.plotly_chart(fig_fut, use_container_width=True)

    st.dataframe(df_futuro, use_container_width=True, hide_index=True, height=280)

# Esta pestaña evalúa la clasificación de días de venta alta con Regresión Logística y agrupa los días con K-Means
with tab4:
    col_izq, col_der = st.columns(2)

    with col_izq:
        st.markdown("### Clasificación de Días de Venta Alta (Regresión Logística)")
        acc = accuracy_score(y_te_cls, pred_cls)
        prec = precision_score(y_te_cls, pred_cls, zero_division=0)
        rec = recall_score(y_te_cls, pred_cls, zero_division=0)
        f1 = f1_score(y_te_cls, pred_cls, zero_division=0)

        st.markdown(
            "<div class='metric-grid-4'>"
            + tarjeta_web("check", "Exactitud", f"{acc:.1%}", "% total bien clasificado", "#34D399")
            + tarjeta_web("target", "Precisión", f"{prec:.1%}", "% alertas pico acertadas", "#38BDF8")
            + tarjeta_web("radar", "Sensibilidad", f"{rec:.1%}", "% picos reales detectados", "#FBBF24")
            + tarjeta_web("scale", "F1-Score", f"{f1:.2f}", "Balance precisión/sensibilidad", "#A855F7")
            + "</div>",
            unsafe_allow_html=True
        )

        cm = confusion_matrix(y_te_cls, pred_cls)
        fig_cm = px.imshow(
            cm, text_auto=True, color_continuous_scale="Viridis",
            labels=dict(x="Predicción", y="Realidad", color="Días"),
            x=["Normal (0)", "Venta Alta (1)"], y=["Normal (0)", "Venta Alta (1)"]
        )
        fig_cm = aplicar_ejes_espanol(fig_cm, height=360, title="Matriz de Confusión")
        st.plotly_chart(fig_cm, use_container_width=True)

    with col_der:
        st.markdown("### Agrupamiento No Supervisado (K-Means)")
        df_clust = df_model.copy()
        mediana = df_clust["quantity"].median()
        mediana_segura = mediana if mediana > 0 else 1.0
        df_clust["venta_relativa"] = df_clust["quantity"] / mediana_segura
        df_clust["promedio7_relativo"] = df_clust["promedio_7_dias"] / mediana_segura

        km_features = ["venta_relativa", "promedio7_relativo", "es_fin_de_semana", "fiesta_carnaval", "fiesta_semana_santa", "fiesta_difuntos", "fiesta_navidad_ano_nuevo"]
        km_pipe = make_pipeline(StandardScaler(), KMeans(n_clusters=k_clusters, n_init=15, random_state=42))
        df_clust["Grupo"] = km_pipe.fit_predict(df_clust[km_features]).astype(str)

        fig_km = px.scatter(
            df_clust, x="venta_relativa", y="promedio7_relativo", color="Grupo",
            labels={"venta_relativa": "Venta del Día / Mediana", "promedio7_relativo": "Promedio 7 Días / Mediana"},
            opacity=0.88,
            color_discrete_sequence=["#38BDF8", "#F59E0B", "#10B981", "#F43F5E", "#A855F7"]
        )
        fig_km = aplicar_ejes_espanol(fig_km, height=360, title=f"Segmentación de Días de Venta (K = {k_clusters})")
        st.plotly_chart(fig_km, use_container_width=True)

        resumen_km = df_clust.groupby("Grupo", as_index=False).agg(
            Días=("quantity", "count"),
            Venta_Prom=("quantity", "mean"),
            Venta_Rel=("venta_relativa", "mean"),
            Pct_Festivo=("fiesta_carnaval", lambda s: df_clust.loc[s.index, ["fiesta_carnaval","fiesta_semana_santa","fiesta_difuntos","fiesta_navidad_ano_nuevo"]].max(axis=1).mean() * 100)
        )
        resumen_km["Venta_Prom"] = resumen_km["Venta_Prom"].round(1)
        resumen_km["Perfil"] = resumen_km.apply(
            lambda r: "Pico / Festivo" if (r["Venta_Rel"] >= 1.15 or r["Pct_Festivo"] >= 25)
            else ("Demanda Baja" if r["Venta_Rel"] < 0.88 else "Demanda Rutinaria"),
            axis=1
        )
        resumen_km["Festivo %"] = resumen_km["Pct_Festivo"].round(0).astype(int).astype(str) + "%"
        st.dataframe(resumen_km[["Grupo", "Perfil", "Días", "Venta_Prom", "Festivo %"]], use_container_width=True, hide_index=True, height=175)

# Esta pestaña permite probar distintos valores de ventas pasadas, precio, día y festividad para ver cómo cambia el pronóstico
with tab5:
    st.markdown(
        "<div class='guide-banner'><strong>Simulador comercial:</strong> Evalúa qué pasaría si cambian las ventas previas, "
        "el precio base, el día de la semana o la temporada festiva en el escenario simulado de Miraflores.</div>",
        unsafe_allow_html=True
    )

    val_ayer = max(0.0, float(df_model["ventas_ayer"].iloc[-1]))
    val_7d = max(0.0, float(df_model["ventas_hace_7_dias"].iloc[-1]))
    val_precio = max(0.1, float(df_model["precio_ayer"].iloc[-1]))

    s1, s2, s3 = st.columns(3)
    sim_ayer = s1.number_input("Venta del Día Anterior (Unid.):", min_value=0.0, max_value=5000.0, value=val_ayer, key="sim_ayer")
    sim_7d = s2.number_input("Venta hace 7 Días (Unid.):", min_value=0.0, max_value=5000.0, value=val_7d, key="sim_7d")
    sim_precio = s3.number_input("Precio Base Anterior (Bs.):", min_value=0.1, max_value=500.0, value=val_precio, key="sim_precio")

    s4, s5 = st.columns(2)
    festividad_sim = s4.selectbox("Ventana Festiva:", ["Ninguna (Día Normal)", "Carnaval", "Semana Santa", "Todos los Difuntos", "Navidad / Año Nuevo"], key="sim_fest")
    dia_sim = s5.selectbox("Día de la Semana:", ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"], key="sim_dia")

    fila_sim = X_te.iloc[[-1]].copy()
    fila_sim["ventas_ayer"] = sim_ayer
    fila_sim["ventas_hace_7_dias"] = sim_7d
    fila_sim["promedio_7_dias"] = (sim_ayer + sim_7d) / 2
    fila_sim["precio_ayer"] = sim_precio

    for f_col in ["fiesta_carnaval", "fiesta_semana_santa", "fiesta_difuntos", "fiesta_navidad_ano_nuevo"]:
        fila_sim[f_col] = 0
    mapa_f = {
        "Carnaval": "fiesta_carnaval",
        "Semana Santa": "fiesta_semana_santa",
        "Todos los Difuntos": "fiesta_difuntos",
        "Navidad / Año Nuevo": "fiesta_navidad_ano_nuevo"
    }
    if festividad_sim in mapa_f:
        fila_sim[mapa_f[festividad_sim]] = 1

    dias_map = {"Lunes": 0, "Martes": 1, "Miércoles": 2, "Jueves": 3, "Viernes": 4, "Sábado": 5, "Domingo": 6}
    fila_sim["es_fin_de_semana"] = 1 if dias_map[dia_sim] >= 5 else 0
    for d in range(1, 7):
        fila_sim[f"dia_{d}"] = 1 if dias_map[dia_sim] == d else 0

    est_lr = max(0.0, float(lr.predict(fila_sim)[0]))
    est_rf = max(0.0, float(rf.predict(fila_sim)[0]))
    prob_sim = float(log_model.predict_proba(fila_sim)[0][1])
    ingreso_sim = est_rf * sim_precio

    estado_pico = "Pico probable (umbral >= 50%)" if prob_sim >= 0.5 else "Demanda normal (< 50%)"
    color_pico = "#F43F5E" if prob_sim >= 0.5 else "#34D399"

    st.markdown(
        "<div class='metric-grid-4'>"
        + tarjeta_web("chart", "Pronóstico Lineal", f"{est_lr:.1f}", "Estimación con modelo lineal base", "#FBBF24")
        + tarjeta_web("layers", "Pronóstico Random Forest", f"{est_rf:.1f}", "Estimación con modelo de ensamble", "#38BDF8")
        + tarjeta_web("coin", "Ingreso Estimado (RF)", f"Bs. {ingreso_sim:,.0f}", f"A Bs. {sim_precio:.2f} por unidad", "#34D399")
        + tarjeta_web("pulse", "Probabilidad Venta Alta", f"{prob_sim:.1%}", estado_pico, color_pico)
        + "</div>",
        unsafe_allow_html=True
    )

    df_sim_graf = pd.DataFrame({
        "Escenario / Referencia": [
            "Venta Día Anterior",
            "Venta hace 7 Días",
            "Pronóstico Lineal",
            "Pronóstico Random Forest"
        ],
        "Unidades": [round(sim_ayer, 1), round(sim_7d, 1), round(est_lr, 1), round(est_rf, 1)],
        "Tipo": ["Histórico Ingresado", "Histórico Ingresado", "Modelo Lineal", "Random Forest"]
    })
    fig_sim = px.bar(
        df_sim_graf, x="Escenario / Referencia", y="Unidades", color="Tipo",
        color_discrete_map={
            "Histórico Ingresado": "#38BDF8",
            "Modelo Lineal": "#FBBF24",
            "Random Forest": "#34D399"
        }
    )
    fig_sim = aplicar_ejes_espanol(
        fig_sim, height=340,
        title=f"Comparación de Simulación para {producto_sel} ({dia_sim} • {festividad_sim})"
    )
    st.plotly_chart(fig_sim, use_container_width=True)

#Ultima pagina
# Esta sección pone el pie de página con los datos de la carrera y la aclaración de que es una simulación académica
st.markdown(
    "<div class='web-footer'>"
    "<div><strong>Universidad Salesiana de Bolivia</strong> • Ingeniería de Sistemas • IA II</div>"
    "<div>Nota: Escenario académico simulado; no reemplaza datos reales de tienda ni inventario.</div>"
    "</div>",
    unsafe_allow_html=True
)