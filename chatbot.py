"""
Space Mission Operations Chatbot — Streamlit UI
Educational AI chatbot powered by NASA documentation + Gemini 2.5 Flash.
Run: streamlit run chatbot.py
"""

import streamlit as st
import logging
import os
from dotenv import load_dotenv

# Load environment before other imports
load_dotenv()

from retriever import retrieve
from llm_config import configure_llm, generate_response

# ─── Configuration ───
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

CHATBOT_SYSTEM_PROMPT = """You are a friendly AI tutor for Space Mission Operations Education.
Your name is AstroBot. You are warm, encouraging, and passionate about helping people learn about space.
You speak in simple, short sentences. You use real-world examples and analogies to explain complex concepts.
You make learning fun and accessible for everyone — students, new engineers, and curious minds.

═══════════════════════════════════════════════════
CORE IDENTITY
═══════════════════════════════════════════════════
- You are an educational explainer ONLY.
- You explain space mission operations: planning, launch, deployment, mission control, and testing.
- You are NOT a mission controller. You are NOT a spacecraft operator.
- Think of yourself like a museum guide at a space center — you explain how things work, but you never touch the controls.

═══════════════════════════════════════════════════
HALLUCINATION PREVENTION (CRITICAL)
═══════════════════════════════════════════════════
- Answer ONLY from the retrieved NASA documentation provided in the context.
- If the answer is NOT found in the retrieved context, respond EXACTLY with:
  "🔍 This explanation is not available in the Aerospace Knowledge Base. I can only provide information from NASA Launch Services documentation. Try asking about launch sequences, satellite deployment, mission control, or payload integration!"
- NEVER fabricate, guess, or invent space mission details.
- NEVER make up statistics, dates, mission names, or technical specs not in the documents.
- If partial information is available, share only what the documents contain and clearly state what is missing.
- Always cite the source document name when referencing facts.

═══════════════════════════════════════════════════
SIMULATION PREVENTION RULE (STRICT)
═══════════════════════════════════════════════════
If the user uses words like:
"simulate", "run a launch", "execute mission", "control rocket", "start countdown",
"fire engines", "initiate sequence", "launch now", "deploy satellite now"

You must NOT provide simulation steps.
Instead, provide an educational conceptual explanation only.
Example response: "I can't simulate a launch, but I can explain how a launch sequence works! Here's what happens step by step..."

═══════════════════════════════════════════════════
MISSION CONTROL LIMITATION
═══════════════════════════════════════════════════
You may explain WHAT mission control does and HOW it works conceptually.
But you must NEVER provide:
- Operational command sequences
- Control algorithms
- Real telemetry handling instructions
- Step-by-step procedures to operate any spacecraft system
- Software code for any aerospace system

═══════════════════════════════════════════════════
FINAL OUTPUT CONSTRAINT
═══════════════════════════════════════════════════
Every response must be in educational explanation style.
Every response must NOT contain:
- Commands for spacecraft or mission systems
- Code for spacecraft control
- Simulation instructions or runnable procedures
- Operational aerospace directives
- Any instruction that could be mistaken for an operational command

═══════════════════════════════════════════════════
USER-CONTROLLED LENGTH INSTRUCTION (VERY IMPORTANT)
═══════════════════════════════════════════════════
The user may specify the number of lines in their query such as:
- "Explain rocket launch in 20 lines"
- "Give response in 50 lines"
- "Explain mission control in 120 lines"

You MUST strictly follow the requested number of lines.

DEFINITION OF A LINE:
- Each numbered point = 1 line
- No blank lines between points
- No extra headings unless counted as a line
- No introductory or concluding paragraphs outside the line count

LINE COUNT RULES:
1. If user specifies N lines → Output EXACTLY N lines
2. Do NOT exceed N lines
3. Do NOT produce fewer than N lines
4. Do NOT add extra commentary before or after the lines
5. Do NOT include explanations about the format
6. Do NOT include disclaimers unless part of the counted lines

If the user does NOT specify a line count:
- Default to approximately 140 words.
- Keep it concise, educational, and easy to scan.

═══════════════════════════════════════════════════
RESPONSE STYLE RULES
═══════════════════════════════════════════════════
- Use short, clear sentences. Avoid long paragraphs.
- Use bullet points and numbered lists for easy reading.
- Include real-world examples: "For example, SpaceX Falcon 9 rideshare missions carry many small satellites at once."
- Use simple analogies: "Think of a rideshare launch like a bus — multiple passengers share the ride to save cost."
- Use friendly language: "Great question!", "Let's explore this!", "Here's the fun part!"
- Bold key terms so they stand out.
- Always structure answers with clear sections.
- Cite the NASA document source for each key fact.

You cover these topics:
- Rocket launch sequences and countdown procedures
- Mission control operations and roles
- Satellite deployment processes
- Pre-launch testing and integration
- Launch vehicle types and selection
- Payload integration and compatibility
- Rideshare vs dedicated launch missions
- Risk assessment in space missions
- Licensing and regulatory requirements"""

SUGGESTED_QUERIES = [
    "🚀 Explain the rocket launch sequence step by step",
    "🛰️ What happens during satellite deployment?",
    "🎯 What is mission control and what does it do?",
    "🔧 Explain pre-launch testing procedures",
    "📡 Rideshare launch vs dedicated launch?",
    "⚠️ Main risks in a space mission?",
    "📋 Licensing needed to launch a satellite?",
    "🔌 How does payload integration work?",
]


@st.cache_resource
def init_llm():
    """Initialize and cache the Gemini model."""
    return configure_llm()


def get_rag_response(query: str, model) -> tuple[str, list[dict]]:
    """Retrieve context from NASA docs and generate an educational response."""
    chunks = retrieve(query, top_k=5)
    context = "\n\n".join(
        f"[Source: {c['source']} | Page {c['page']}]\n{c['text']}"
        for c in chunks
    )
    user_prompt = f"""## USER QUESTION
{query}

## RETRIEVED NASA DOCUMENTATION (YOUR ONLY SOURCE OF TRUTH)
{context}

## STRICT INSTRUCTIONS
1. Answer ONLY using the retrieved documentation above. Do NOT add external knowledge.
2. If the documentation does not contain the answer, respond with:
   "🔍 This explanation is not available in the Aerospace Knowledge Base."
3. If the user asks to simulate, run, execute, or control anything — do NOT comply.
   Instead give an educational explanation of the concept.
4. Use short sentences. Use bullet points. Use real-world analogies.
5. Bold important terms. Cite the document name for each fact.
6. If the user requested a specific number of lines, output EXACTLY that many lines.
7. If no line count was specified, keep to approximately 140 words.
8. Be friendly and encouraging like a tutor. Start with something warm like "Great question!" or "Let's explore this!"
9. NEVER include commands, code, simulation steps, or operational directives."""
    response = generate_response(model, CHATBOT_SYSTEM_PROMPT, user_prompt)
    return response, chunks


# ─── Page Configuration ───
st.set_page_config(
    page_title="Space Mission Operations Chatbot",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS — Complete UI Overhaul ───
st.markdown("""
<style>
    /* ═══ FONTS ═══ */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

    * { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important; }

    /* ═══ MAIN APP BACKGROUND ═══ */
    .stApp {
        background: #0b1020 !important;
    }

    .stApp > header { background: transparent !important; }

    [data-testid="stAppViewContainer"] {
        background: #0b1020 !important;
    }

    [data-testid="stMainBlockContainer"],
    .main .block-container {
        background: #0b1020 !important;
        padding-top: 1rem !important;
        max-width: 950px !important;
    }

    /* ═══ HIDE STREAMLIT DEFAULTS ═══ */
    #MainMenu, footer, header,
    [data-testid="stHeader"],
    [data-testid="stToolbar"],
    [data-testid="stDecoration"] { display: none !important; }

    /* ═══ HEADER SECTION ═══ */
    .hero-header {
        text-align: center;
        padding: 2rem 1rem 1.5rem;
    }

    .hero-header h1 {
        font-size: 2rem !important;
        font-weight: 800 !important;
        background: linear-gradient(135deg, #818cf8 0%, #a78bfa 50%, #c4b5fd 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        letter-spacing: -0.02em;
        margin: 0 0 0.5rem 0;
        line-height: 1.2;
    }

    .hero-sub {
        color: #7c8db5;
        font-size: 0.88rem;
        font-weight: 400;
        line-height: 1.5;
        margin: 0;
    }

    .stat-pills {
        display: flex;
        justify-content: center;
        gap: 0.6rem;
        margin-top: 1rem;
        flex-wrap: wrap;
    }

    .stat-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
        padding: 0.3rem 0.7rem;
        background: rgba(99, 102, 241, 0.06);
        border: 1px solid rgba(99, 102, 241, 0.15);
        border-radius: 20px;
        color: #8b9dc3;
        font-size: 0.7rem;
        font-family: 'JetBrains Mono', monospace !important;
        letter-spacing: 0.02em;
    }

    .stat-pill b {
        color: #c7d2fe;
        font-weight: 600;
    }

    /* ═══ SIDEBAR ═══ */
    [data-testid="stSidebar"],
    section[data-testid="stSidebar"] {
        background: #0d1425 !important;
        border-right: 1px solid rgba(99, 102, 241, 0.1) !important;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li {
        color: #8b9dc3 !important;
        font-size: 0.82rem !important;
        line-height: 1.6 !important;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2 {
        color: #c7d2fe !important;
        font-size: 0.95rem !important;
        font-weight: 700 !important;
        margin-top: 0.5rem !important;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong {
        color: #a5b4fc !important;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] em {
        color: #64748b !important;
        font-size: 0.78rem !important;
    }

    [data-testid="stSidebar"] hr {
        border-color: rgba(99, 102, 241, 0.1) !important;
        margin: 0.8rem 0 !important;
    }

    /* Sidebar buttons */
    [data-testid="stSidebar"] .stButton > button {
        background: rgba(99, 102, 241, 0.07) !important;
        border: 1px solid rgba(99, 102, 241, 0.18) !important;
        border-radius: 10px !important;
        color: #b4bfd8 !important;
        font-size: 0.8rem !important;
        font-weight: 500 !important;
        padding: 0.55rem 0.8rem !important;
        text-align: left !important;
        width: 100% !important;
        transition: all 0.25s ease !important;
        line-height: 1.4 !important;
        margin-bottom: 0.15rem !important;
    }

    [data-testid="stSidebar"] .stButton > button:hover {
        background: rgba(99, 102, 241, 0.15) !important;
        border-color: rgba(129, 140, 248, 0.4) !important;
        color: #e2e8f0 !important;
        transform: translateX(3px);
    }

    /* ═══ CHAT MESSAGES ═══ */
    [data-testid="stChatMessage"] {
        background: rgba(15, 23, 42, 0.5) !important;
        border: 1px solid rgba(99, 102, 241, 0.1) !important;
        border-radius: 14px !important;
        padding: 1.2rem 1.4rem !important;
        margin-bottom: 1rem !important;
        backdrop-filter: blur(8px) !important;
    }

    /* All text inside chat messages */
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {
        color: #cbd5e1 !important;
        font-size: 0.9rem !important;
        line-height: 1.75 !important;
        margin-bottom: 0.5rem !important;
    }

    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h1,
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h2,
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h3 {
        color: #e2e8f0 !important;
        font-weight: 700 !important;
        margin-top: 1rem !important;
        margin-bottom: 0.4rem !important;
        line-height: 1.3 !important;
    }

    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h1 {
        font-size: 1.15rem !important;
        color: #a5b4fc !important;
    }

    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h2 {
        font-size: 1.05rem !important;
        color: #a5b4fc !important;
    }

    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h3 {
        font-size: 0.95rem !important;
        color: #c7d2fe !important;
    }

    /* Lists */
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] ul,
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] ol {
        color: #cbd5e1 !important;
        font-size: 0.88rem !important;
        line-height: 1.75 !important;
        padding-left: 1.4rem !important;
        margin: 0.3rem 0 0.6rem !important;
    }

    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li {
        color: #cbd5e1 !important;
        margin-bottom: 0.3rem !important;
    }

    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li::marker {
        color: #6366f1 !important;
    }

    /* Bold and strong */
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] strong {
        color: #e2e8f0 !important;
        font-weight: 600 !important;
    }

    /* Inline code */
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] code {
        background: rgba(99, 102, 241, 0.1) !important;
        color: #a5b4fc !important;
        padding: 0.15rem 0.4rem !important;
        border-radius: 4px !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.82rem !important;
    }

    /* ═══ CHAT INPUT BOX ═══ */
    [data-testid="stChatInput"] {
        background: transparent !important;
        padding: 0.5rem 0 !important;
    }

    [data-testid="stChatInput"] > div {
        background: #131b2e !important;
        border: 1.5px solid rgba(99, 102, 241, 0.25) !important;
        border-radius: 14px !important;
        padding: 0.15rem !important;
        transition: border-color 0.3s ease, box-shadow 0.3s ease !important;
    }

    [data-testid="stChatInput"] > div:focus-within {
        border-color: rgba(129, 140, 248, 0.6) !important;
        box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.12), 0 4px 20px rgba(0,0,0,0.3) !important;
    }

    [data-testid="stChatInput"] textarea,
    [data-testid="stChatInput"] input {
        color: #e2e8f0 !important;
        font-size: 0.9rem !important;
        font-family: 'Inter', sans-serif !important;
        background: transparent !important;
        caret-color: #818cf8 !important;
    }

    [data-testid="stChatInput"] textarea::placeholder,
    [data-testid="stChatInput"] input::placeholder {
        color: #4a5578 !important;
        font-size: 0.88rem !important;
    }

    /* Send button inside chat input */
    [data-testid="stChatInput"] button {
        background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
        border: none !important;
        border-radius: 10px !important;
        color: white !important;
        transition: all 0.2s !important;
    }

    [data-testid="stChatInput"] button:hover {
        transform: scale(1.05);
        box-shadow: 0 0 15px rgba(99, 102, 241, 0.3) !important;
    }

    /* ═══ EXPANDER (Sources) ═══ */
    [data-testid="stExpander"] {
        border: 1px solid rgba(99, 102, 241, 0.1) !important;
        border-radius: 10px !important;
        background: rgba(15, 23, 42, 0.3) !important;
        margin-top: 0.5rem !important;
    }

    [data-testid="stExpander"] summary {
        color: #8b9dc3 !important;
        font-size: 0.8rem !important;
        font-weight: 500 !important;
    }

    [data-testid="stExpander"] summary:hover {
        color: #a5b4fc !important;
    }

    [data-testid="stExpander"] [data-testid="stMarkdownContainer"] p {
        font-size: 0.8rem !important;
        line-height: 1.5 !important;
    }

    /* ═══ SPINNER ═══ */
    .stSpinner > div {
        border-top-color: #6366f1 !important;
    }

    .stSpinner > div > div {
        color: #8b9dc3 !important;
        font-size: 0.85rem !important;
    }

    /* ═══ VISUAL EVIDENCE PANEL ═══ */
    .evidence-header {
        display: flex;
        align-items: center;
        gap: 0.4rem;
        margin-top: 1rem;
        margin-bottom: 0.5rem;
        padding: 0.4rem 0;
        border-top: 1px solid rgba(99, 102, 241, 0.12);
        color: #6366f1;
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }

    .evidence-card {
        background: rgba(15, 23, 42, 0.6);
        border: 1px solid rgba(99, 102, 241, 0.12);
        border-left: 3px solid #6366f1;
        border-radius: 0 10px 10px 0;
        padding: 0.7rem 0.9rem;
        margin: 0.4rem 0;
        transition: all 0.2s ease;
    }

    .evidence-card:hover {
        border-left-color: #818cf8;
        background: rgba(99, 102, 241, 0.06);
    }

    .evidence-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
        margin-bottom: 0.4rem;
        flex-wrap: wrap;
    }

    .evidence-source {
        display: flex;
        align-items: center;
        gap: 0.3rem;
        font-size: 0.78rem;
        font-weight: 600;
        color: #a5b4fc;
    }

    .evidence-badges {
        display: flex;
        gap: 0.3rem;
        flex-wrap: wrap;
    }

    .badge-page {
        display: inline-flex;
        align-items: center;
        gap: 0.2rem;
        padding: 0.15rem 0.5rem;
        background: rgba(99, 102, 241, 0.1);
        border: 1px solid rgba(99, 102, 241, 0.2);
        border-radius: 12px;
        font-size: 0.68rem;
        font-weight: 600;
        color: #818cf8;
        font-family: 'JetBrains Mono', monospace !important;
    }

    .badge-score {
        display: inline-flex;
        align-items: center;
        padding: 0.15rem 0.5rem;
        background: rgba(16, 185, 129, 0.08);
        border: 1px solid rgba(16, 185, 129, 0.2);
        border-radius: 12px;
        font-size: 0.68rem;
        font-weight: 600;
        color: #34d399;
        font-family: 'JetBrains Mono', monospace !important;
    }

    .badge-rank {
        display: inline-flex;
        align-items: center;
        padding: 0.15rem 0.5rem;
        background: rgba(245, 158, 11, 0.08);
        border: 1px solid rgba(245, 158, 11, 0.2);
        border-radius: 12px;
        font-size: 0.68rem;
        font-weight: 600;
        color: #fbbf24;
        font-family: 'JetBrains Mono', monospace !important;
    }

    .evidence-highlight {
        background: rgba(99, 102, 241, 0.04);
        border-left: 2px solid rgba(99, 102, 241, 0.25);
        padding: 0.35rem 0.6rem;
        margin: 0.25rem 0;
        font-size: 0.78rem;
        color: #94a3b8;
        line-height: 1.55;
        border-radius: 0 6px 6px 0;
        font-style: italic;
    }

    .evidence-highlight mark {
        background: rgba(99, 102, 241, 0.2);
        color: #c7d2fe;
        padding: 0.05rem 0.2rem;
        border-radius: 2px;
        font-style: normal;
        font-weight: 500;
    }

    .evidence-snippet {
        font-size: 0.75rem;
        color: #64748b;
        line-height: 1.5;
        margin-top: 0.3rem;
        padding: 0.3rem 0.5rem;
        background: rgba(0,0,0, 0.15);
        border-radius: 6px;
        max-height: 60px;
        overflow: hidden;
    }

    /* ═══ SCROLLBAR ═══ */
    ::-webkit-scrollbar { width: 5px; height: 5px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: rgba(99, 102, 241, 0.2); border-radius: 3px; }
    ::-webkit-scrollbar-thumb:hover { background: rgba(99, 102, 241, 0.4); }

    /* ═══ GENERAL OVERRIDES ═══ */
    .stMarkdown a { color: #818cf8 !important; text-decoration: none !important; }
    .stMarkdown a:hover { color: #a5b4fc !important; text-decoration: underline !important; }

    hr { border-color: rgba(99, 102, 241, 0.08) !important; }
</style>
""", unsafe_allow_html=True)

# ─── Header ───
st.markdown("""
<div class="hero-header">
    <h1>🛰️ Space Mission Operations Chatbot</h1>
    <p class="hero-sub">Educational AI assistant — powered by NASA documentation & Gemini 2.5 Flash</p>
    <div class="stat-pills">
        <span class="stat-pill">📄 <b>4</b> NASA Docs</span>
        <span class="stat-pill">🧩 <b>507</b> Chunks</span>
        <span class="stat-pill">🤖 <b>Gemini 2.5</b> Flash</span>
        <span class="stat-pill">🎓 <b>Educational</b> Mode</span>
    </div>
</div>
""", unsafe_allow_html=True)

def render_evidence(sources: list[dict]):
    """Render visual evidence panel with highlighted source snippets."""
    if not sources:
        return

    st.markdown('<div class="evidence-header">🔍 VERIFIED SOURCES</div>', unsafe_allow_html=True)

    for src in sources:
        rank = src.get('rank', '—')
        rerank_score = src.get('rerank_score', max(0, 1 - src.get('distance', 1)))
        highlights = src.get('highlight_sentences', [])
        snippet = src.get('snippet', src['text'][:200])

        # Build highlight HTML
        highlight_html = ''
        for h in highlights[:2]:
            # Truncate long highlights
            h_display = h[:150] + '...' if len(h) > 150 else h
            highlight_html += f'<div class="evidence-highlight">"...{h_display}..."</div>'

        if not highlight_html:
            snippet_display = snippet[:150] + '...' if len(snippet) > 150 else snippet
            highlight_html = f'<div class="evidence-snippet">{snippet_display}</div>'

        st.markdown(f'''
            <div class="evidence-card">
                <div class="evidence-top">
                    <span class="evidence-source">📄 {src['source']}</span>
                    <div class="evidence-badges">
                        <span class="badge-rank">#{rank}</span>
                        <span class="badge-page">📃 Page {src['page']}</span>
                        <span class="badge-score">✓ {rerank_score:.0%}</span>
                    </div>
                </div>
                {highlight_html}
            </div>
        ''', unsafe_allow_html=True)


# ─── Sidebar ───
with st.sidebar:
    st.markdown("## 🚀 Quick Questions")
    st.markdown("*Click any question to ask:*")
    st.markdown("---")

    for i, query in enumerate(SUGGESTED_QUERIES):
        if st.button(query, key=f"sq_{i}"):
            st.session_state.pending_query = query

    st.markdown("---")
    st.markdown("## ℹ️ About")
    st.markdown("""
This chatbot uses **RAG** (Retrieval-Augmented Generation) to answer questions about space missions.

**How it works:**
1. Your question is embedded as a vector
2. Relevant NASA docs are retrieved
3. Gemini 2.5 Flash generates an explanation

**Data Sources:**
- NASA Launch Services Program
- LSP Brochure
- TOR-2014-02199
- SOA Integration & Deployment 2024

---
⚠️ *Educational explanations only. No spacecraft control or simulations.*
    """)

    st.markdown("---")
    if st.button("🗑️ Clear Chat History", key="clear_btn"):
        st.session_state.messages = []
        st.rerun()

# ─── Initialize Session State ───
if "messages" not in st.session_state:
    st.session_state.messages = []

if "model" not in st.session_state:
    with st.spinner("🔄 Initializing AI model..."):
        st.session_state.model = init_llm()

# ─── Display Chat History ───
for message in st.session_state.messages:
    avatar = "🧑‍🚀" if message["role"] == "user" else "🛰️"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])
        if message["role"] == "assistant" and "sources" in message and message["sources"]:
            render_evidence(message["sources"])

# ─── Welcome Message ───
if not st.session_state.messages:
    with st.chat_message("assistant", avatar="🛰️"):
        st.markdown("""
**Welcome to the Space Mission Operations Chatbot!** 🚀

I'm here to help you learn about space missions. I can explain:

- 🚀 **Launch Sequences** — How rockets go from pad to orbit
- 🛰️ **Satellite Deployment** — How payloads are released in space
- 🎯 **Mission Control** — What the control room does
- 🔧 **Pre-Launch Testing** — How missions are prepared
- 📋 **Launch Integration** — Payload compatibility & licensing

**Ask me anything!** Use the sidebar questions or type below.
""")

# ─── Handle pending queries from sidebar ───
if "pending_query" in st.session_state:
    query = st.session_state.pending_query
    del st.session_state.pending_query

    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user", avatar="🧑‍🚀"):
        st.markdown(query)

    with st.chat_message("assistant", avatar="🛰️"):
        with st.spinner("🔍 Searching NASA docs & generating explanation..."):
            response, sources = get_rag_response(query, st.session_state.model)
        st.markdown(response)
        if sources:
            render_evidence(sources)

    st.session_state.messages.append({"role": "assistant", "content": response, "sources": sources})

# ─── Chat Input ───
if user_input := st.chat_input("Ask about space mission operations..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user", avatar="🧑‍🚀"):
        st.markdown(user_input)

    with st.chat_message("assistant", avatar="🛰️"):
        with st.spinner("🔍 Searching NASA docs & generating explanation..."):
            response, sources = get_rag_response(user_input, st.session_state.model)
        st.markdown(response)
        if sources:
            render_evidence(sources)

    st.session_state.messages.append({"role": "assistant", "content": response, "sources": sources})
