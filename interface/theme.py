"""
interface/theme.py — Identité visuelle de l'application : « l'établi de lecture des reçus ».

Idée : un document financier est d'abord un TICKET imprimé (papier thermique,
police à chasse fixe). L'application le montre ainsi, surligne les lignes qui
servent de preuve et accroche une étiquette (TTC, Date…) dans la marge.

Palette (choisie pour ce sujet, et non par défaut) :
    encre       #0F3D3E   bleu-vert profond : titres, barre latérale
    papier      #F4F6F3   fond froid, légèrement vert
    carbone     #4B3BB5   violet des doubles carbone : actions, étiquettes
    surligneur  #FFE45C   preuves dans le texte
    statuts     vert #1E7F55 (validé) · rouge tampon #B83227 (à vérifier) · ambre #9A6A12 (calculé)
Polices : IBM Plex Sans Condensed (titres), IBM Plex Sans (texte), IBM Plex Mono (texte du document).
"""

from __future__ import annotations

import streamlit as st

INK = "#0F3D3E"
INK_SOFT = "#2F5D5E"
PAPER = "#F4F6F3"
CARBON = "#4B3BB5"
MARKER = "#FFE45C"
OK = "#1E7F55"
REVIEW = "#B83227"
CALC = "#9A6A12"
MUTED = "#5E6B66"
RULE = "#DCE3DE"

# Couleur fixe par méthode, identique dans toute l'application et dans les figures du rapport.
METHOD_COLORS = {"regex": "#2a78d6", "regex_lev": "#eb6834", "hybrid": "#1baf7a"}
METHOD_SHORT = {"regex": "A · Regex", "regex_lev": "B · Regex + Levenshtein", "hybrid": "C · Hybride"}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans+Condensed:wght@500;600;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
:root {{ --ink:{INK}; --ink2:{INK_SOFT}; --paper:{PAPER}; --carbon:{CARBON}; --marker:{MARKER};
        --ok:{OK}; --review:{REVIEW}; --calc:{CALC}; --muted:{MUTED}; --rule:{RULE}; }}
html, body, .stApp, .stMarkdown, p, li, label, input, textarea, button, td, th {{ font-family:'IBM Plex Sans', system-ui, sans-serif; }}
h1, h2, h3, h4, .cond {{ font-family:'IBM Plex Sans Condensed', 'IBM Plex Sans', sans-serif !important; color:var(--ink); letter-spacing:-0.01em; }}
h1 {{ font-weight:700 !important; }}
.block-container {{ max-width:1280px; padding-top:2.2rem; padding-bottom:4rem; }}
[data-testid="stSidebar"] {{ border-right:none; }}
[data-testid="stSidebarNav"] a span:not([data-testid="stIconMaterial"]) {{ font-family:'IBM Plex Sans', sans-serif; }}
[data-testid="stIconMaterial"] {{ font-family:'Material Symbols Rounded' !important; }}
.lead {{ font-size:1.08rem; line-height:1.6; color:#26302D; max-width:68ch; }}
.muted {{ color:var(--muted); font-size:0.88rem; }}

/* ---- Le reçu (élément signature) ---- */
.receipt-wrap {{ filter:drop-shadow(0 8px 18px rgba(15,61,62,.14)); }}
.receipt {{ background:#fff; padding:26px 18px 26px 12px; font-family:'IBM Plex Mono', ui-monospace, monospace;
           font-size:0.78rem; line-height:1.6; color:#262626; max-height:620px; overflow:auto;
           -webkit-mask: conic-gradient(from 135deg at top,#0000,#000 1deg 89deg,#0000 90deg) top/14px 51% repeat-x,
                         conic-gradient(from -45deg at bottom,#0000,#000 1deg 89deg,#0000 90deg) bottom/14px 51% repeat-x;
           mask: conic-gradient(from 135deg at top,#0000,#000 1deg 89deg,#0000 90deg) top/14px 51% repeat-x,
                 conic-gradient(from -45deg at bottom,#0000,#000 1deg 89deg,#0000 90deg) bottom/14px 51% repeat-x; }}
.receipt .head {{ font-family:'IBM Plex Sans Condensed'; color:var(--muted); font-size:0.75rem; padding:0 0 8px 2.6em; }}
.rl {{ display:grid; grid-template-columns:2.4em 1fr auto; column-gap:.55em; align-items:baseline; }}
.rl .n {{ color:#A3ADA9; text-align:right; font-size:.7rem; }}
.rl .t {{ white-space:pre-wrap; word-break:break-word; }}
.rl.ev .t {{ background:var(--marker); box-shadow:0 0 0 2px var(--marker); border-radius:1px; }}
.tag {{ font-family:'IBM Plex Sans Condensed'; font-weight:600; font-size:.68rem; color:#fff; background:var(--carbon);
        border-radius:3px; padding:0 6px; margin-left:3px; white-space:nowrap; }}

/* ---- Fiches des champs (talons de ticket) ---- */
.stub {{ position:relative; background:#fff; border:1px solid var(--rule); border-radius:10px; padding:14px 16px 12px;
        min-height:190px; }}
.stub::before, .stub::after {{ content:""; position:absolute; top:46%; width:14px; height:14px; border-radius:50%;
        background:var(--paper); border:1px solid var(--rule); }}
.stub::before {{ left:-8px; clip-path:inset(0 0 0 50%); }}
.stub::after {{ right:-8px; clip-path:inset(0 50% 0 0); }}
.stub .k {{ color:var(--muted); font-size:.82rem; display:flex; justify-content:space-between; gap:6px; }}
.stub .v {{ font-family:'IBM Plex Sans Condensed'; font-weight:600; font-size:1.32rem; color:var(--ink);
           margin:.35rem 0 .45rem; word-break:break-word; line-height:1.2; }}
.stub .v.none {{ color:#9AA5A1; font-weight:500; }}
.stub .ev {{ font-family:'IBM Plex Mono'; font-size:.72rem; color:#444; background:#F6F8F6; border-radius:4px;
            padding:3px 6px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
.stub .meta {{ font-size:.74rem; color:var(--muted); margin-top:.4rem; line-height:1.4; }}
.chip {{ display:inline-block; font-size:.7rem; font-weight:600; border-radius:999px; padding:1px 8px; white-space:nowrap; }}
.chip.ok {{ background:#E3F2EA; color:var(--ok); }}
.chip.review {{ background:transparent; color:var(--review); border:1.5px solid var(--review); border-radius:4px;
               transform:rotate(-2deg); }}
.chip.calc {{ color:var(--calc); border:1.5px dashed var(--calc); border-radius:4px; }}
.chip.none {{ background:#ECEFED; color:#7C8783; }}
.chip.good {{ background:#E3F2EA; color:var(--ok); white-space:normal; }}
.chip.bad {{ background:#F8E5E3; color:var(--review); white-space:normal; word-break:break-word; }}
.chip.na {{ background:#ECEFED; color:#7C8783; white-space:normal; }}

/* ---- Étapes du pipeline (séquence réelle → numérotation justifiée) ---- */
.steps {{ display:flex; gap:0; margin:.4rem 0 1rem; }}
.step {{ flex:1; position:relative; padding-top:30px; font-size:.78rem; color:var(--muted); text-align:center; }}
.step .dot {{ position:absolute; top:0; left:50%; transform:translateX(-50%); width:24px; height:24px; border-radius:50%;
             background:#fff; border:2px solid var(--rule); color:var(--muted); font-family:'IBM Plex Sans Condensed';
             font-weight:700; font-size:.78rem; line-height:20px; z-index:1; }}
.step::before {{ content:""; position:absolute; top:11px; left:0; right:0; height:2px; background:var(--rule); }}
.step:first-child::before {{ left:50%; }} .step:last-child::before {{ right:50%; }}
.step.done .dot {{ background:var(--ink); border-color:var(--ink); color:#fff; }}
.step.done {{ color:var(--ink); }}
.step.done::before {{ background:var(--ink2); }}

/* ---- Encadrés pédagogiques ---- */
.explain {{ background:#E8EEEB; border-radius:10px; padding:12px 16px; margin:.2rem 0 1rem; font-size:.93rem; line-height:1.55; }}
.explain b.h {{ font-family:'IBM Plex Sans Condensed'; color:var(--ink); font-size:1rem; }}
.explain .grid {{ display:grid; grid-template-columns:repeat(3, 1fr); gap:14px; margin-top:6px; }}
.explain .grid div {{ font-size:.88rem; }}
.explain .grid span {{ display:block; font-family:'IBM Plex Sans Condensed'; font-weight:600; color:var(--ink2); }}

/* ---- Lignes de chiffres façon ticket (points de conduite) ---- */
.ledger {{ font-family:'IBM Plex Mono'; font-size:.9rem; max-width:560px; }}
.ledger .row {{ display:flex; align-items:baseline; gap:8px; padding:3px 0; }}
.ledger .row .l {{ white-space:nowrap; color:#26302D; }}
.ledger .row .dots {{ flex:1; border-bottom:2px dotted #B9C4BF; transform:translateY(-4px); }}
.ledger .row .r {{ font-weight:500; color:var(--ink); }}
.ledger .row.hl .r {{ background:var(--marker); padding:0 4px; }}

/* ---- Cartes de méthode ---- */
.method {{ background:#fff; border:1px solid var(--rule); border-radius:12px; padding:14px 16px; height:100%; }}
.method .sw {{ display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:6px; }}
.method h4 {{ margin:0 0 .3rem; font-size:1.05rem; }}
.method p {{ font-size:.88rem; margin:.2rem 0; color:#26302D; }}
.station {{ background:#fff; border:1px solid var(--rule); border-radius:12px; padding:12px 14px; height:100%; }}
.station .num {{ font-family:'IBM Plex Sans Condensed'; font-weight:700; color:var(--carbon); font-size:.9rem; }}
.station h4 {{ margin:.1rem 0 .25rem; font-size:1rem; }}
.station p {{ font-size:.84rem; color:#33403B; margin:0; line-height:1.45; }}
mark.rx {{ background:var(--marker); padding:0 2px; border-radius:2px; }}
code {{ font-family:'IBM Plex Mono' !important; }}
@media (max-width: 900px) {{ .explain .grid {{ grid-template-columns:1fr; }} .steps {{ flex-wrap:wrap; }} }}
@media (prefers-reduced-motion: reduce) {{ * {{ transition:none !important; animation:none !important; }} }}
</style>
"""


def inject() -> None:
    """Injecte la feuille de style dans la page (appelée une fois par exécution)."""
    st.markdown(CSS, unsafe_allow_html=True)
