"""
PSM Smart Hub - Streamlit web app.

    streamlit run app.py
"""

import hashlib
import json
import base64
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from chatbot import FacultyBot, build_dataset, evaluate_models, load_intents
from doc_rag import DocumentLibrary, DocumentQA
from language import UI
from poster_reader import (MAX_FILE_MB, SUPPORTED_TYPES, PosterReader,
                           PosterReaderError, get_api_key, make_ics)

# ------------------------------------------------------------- page header
DATA = Path(__file__).parent / "data"
st.set_page_config(page_title="PSM Smart Hub", page_icon="🎓", layout="wide")
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    /* Force Inter everywhere EXCEPT Streamlit's Material icons */
    html, body, .stApp,
    h1, h2, h3, h4, p, a, button, label, input,
    div:not([data-testid="stIconMaterial"]),
    span:not([data-testid="stIconMaterial"]) {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }

    /* Restore icon font for sidebar arrows & built-in icons */
    [data-testid="stIconMaterial"],
    .material-symbols-rounded {
        font-family: "Material Symbols Rounded" !important;
    }
    /* 1. Tighter top padding so the hero section sits higher above the fold */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2.5rem;
        max-width: 1180px;
    }

    /* 2. Subtle card styling for st.container(border=True) */
    [data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 12px;
        border-color: #E2E8F0;
        background-color: #FFFFFF;
        transition: box-shadow 0.2s ease, border-color 0.2s ease;
    }
    [data-testid="stVerticalBlockBorderWrapper"]:hover {
        border-color: #0F5C6E;
        box-shadow: 0 4px 12px rgba(15, 92, 110, 0.08);
    }

    /* 3. Metric cards on the Home and Model Insights pages */
    [data-testid="stMetric"] {
        background-color: #F4F7F9;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.9rem 1.1rem;
    }
    [data-testid="stMetricValue"] {
        color: #0F5C6E;
        font-weight: 700;
    }

    /* 4. Rounded buttons (quick-start prompts, downloads, portal links) */
    .stButton > button,
    .stDownloadButton > button,
    .stLinkButton > a {
        border-radius: 10px;
        font-weight: 500;
        transition: all 0.15s ease;
    }
    .stButton > button[kind="secondary"]:hover,
    .stDownloadButton > button:hover,
    .stLinkButton > a:hover {
        border-color: #0F5C6E;
        color: #0F5C6E;
        background-color: #F0F7F8;
    }

    /* 5. Cleaner chat bubbles */
    [data-testid="stChatMessage"] {
        border-radius: 12px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.5rem;
    }

    /* 6. Subtle sidebar divider & spacing */
    [data-testid="stSidebar"] {
        border-right: 1px solid #E2E8F0;
    }

    /* 7. Hide default Streamlit footer */
    footer {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)

def page_header(eyebrow: str, title: str, subtitle: str = ""):
    sub_html = (
        f'<p style="margin:0.4rem 0 0 0; font-size:0.98rem; color:#475569;">{subtitle}</p>'
        if subtitle else ""
    )
    st.markdown(f"""
    <div style="
        background: linear-gradient(135deg, #F0F7F8 0%, #FFFFFF 100%);
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.15rem 1.6rem 1.15rem 1.85rem;
        margin-top: 0.25rem;
        margin-bottom: 1.2rem;
        position: relative;
        overflow: hidden;
    ">
        <div style="
            position: absolute;
            left: 0; top: 0; bottom: 0;
            width: 6px;
            background-color: #0F5C6E;
        "></div>
        <p style="color:#0F5C6E; font-weight:600; font-size:0.78rem; margin:0 0 0.25rem 0; letter-spacing:0.04em; text-transform:uppercase;">
            {eyebrow}
        </p>
        <h2 style="margin:0; font-size:1.65rem; color:#1E293B; padding:0; line-height:1.2;">
            {title}
        </h2>
        {sub_html}
    </div>
    """, unsafe_allow_html=True)

def img_to_base64(path: str) -> str:
    p = Path(path)
    if not p.exists():
        return ""
    return base64.b64encode(p.read_bytes()).decode("utf-8")    

# ------------------------------------------------------------- loaders
@st.cache_resource(show_spinner="Loading chatbot…")
def get_bot():
    return FacultyBot("Linear SVM")


@st.cache_data(show_spinner="Running model evaluation…")
def get_results():
    return evaluate_models(build_dataset(load_intents()))


@st.cache_data
def load_profile():
    return json.loads((DATA / "faculty_profile.json").read_text(encoding="utf-8"))


@st.cache_resource(show_spinner="Indexing documents…")
def get_library():
    return DocumentLibrary()


@st.cache_resource(show_spinner=False)
def get_reader(key):
    try:
        return PosterReader(key)
    except Exception:
        return None


bot = get_bot()
profile = load_profile()
library = get_library()
api_key = get_api_key(st.secrets)
reader = get_reader(api_key) if api_key else None
doc_qa = DocumentQA(library, reader) if (reader and len(library)) else None

PAGES = ["nav_home", "nav_chat", "nav_poster", "nav_links", "nav_ai"]

def go(page):
    st.session_state.page = page

# ------------------------------------------------------------- sidebar
with st.sidebar:
    lang = st.radio("Language / Bahasa", ["en", "ms"], horizontal=True,
                    format_func=lambda x: "English" if x == "en" else "BM")
    T = UI[lang]
    faculty = f"{profile['name'][lang]} ({profile['short_name']})"
    st.title("🎓 PSM Smart Hub")
    st.radio("Menu", PAGES, key="page", format_func=lambda k: T[k],
             label_visibility="collapsed")
    st.divider()
    show_debug = st.toggle(T["show_conf"], value=False)
    if st.button(T["clear"], width="stretch"):
        st.session_state.messages = []
        st.rerun()

page = st.session_state.page

def tr(field):
    """Pick the current language from a {'en':..., 'ms':...} field."""
    return field.get(lang, field.get("en", "")) if isinstance(field, dict) else field

# ------------------------------------------------------------- home
if page == "nav_home":
    subtitle = (
        "Pembantu AI pelajar untuk program, info kampus dan poster acara."
        if lang == "ms"
        else "Your AI-powered student assistant for programmes, campus info, and event posters."
    )
    logo_b64 = img_to_base64("data/psm_logo.png")
    logo_html = (
        f'<div style="width:190px; height:95px; display:flex; align-items:center; '
        f'justify-content:center; overflow:hidden; flex-shrink:0;">'
        f'<img src="data:image/png;base64,{logo_b64}" '
        f'style="height:100%; width:auto; object-fit:contain; '
        f'transform:scale(2.1); mix-blend-mode:multiply;" />'
        f'</div>'
        if logo_b64 else ""
    )

    st.markdown(f"""
    <div style="
        background: linear-gradient(135deg, #F0F7F8 0%, #FFFFFF 100%);
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.35rem 1.8rem 1.35rem 1.95rem;
        margin-top: 0.25rem;
        margin-bottom: 1.2rem;
        position: relative;
        overflow: hidden;
        display: flex;
        align-items: center;
        gap: 1.5rem;
    ">
        <div style="
            position: absolute;
            left: 0; top: 0; bottom: 0;
            width: 6px;
            background-color: #0F5C6E;
        "></div>
        {logo_html}
        <div style="flex: 1;">
            <h1 style="margin:0; font-size:2.1rem; color:#1E293B; padding:0; line-height:1.15;">
                AskPSM
            </h1>
            <p style="color:#0F5C6E; font-weight:600; font-size:0.9rem; margin:0.25rem 0 0 0; line-height:1.35;">
                {profile["name"][lang]}, {profile["university"]}
            </p>
            <p style="margin:0.4rem 0 0 0; font-size:0.95rem; color:#475569;">
                {subtitle}
            </p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    b1, b2, _ = st.columns([1, 1, 3])
    b1.button(f"💬 {T['cta_chat']}", on_click=go, args=("nav_chat",),
              type="primary", width="stretch")
    b2.button(f"🖼️ {T['cta_poster']}", on_click=go, args=("nav_poster",),
              width="stretch")

    m = st.columns(4)
    m[0].metric(T["stat_programmes"], len(profile["programmes"]))
    m[1].metric(T["stat_lecturers"], len(bot.lecturers))
    m[2].metric(T["stat_years"], pd.Timestamp.now().year - profile["established"])
    m[3].metric(T["stat_docs"], len(library))

    left, right = st.columns([3, 2], gap="large")
    with left:
        tabs = st.tabs([T["home_about"], T["home_vision"], T["home_mission"]])
        tabs[0].write(tr(profile["about"]))
        tabs[1].write(tr(profile["vision"]))
        tabs[2].write(tr(profile["mission"]))

        st.subheader(T["home_programmes"])
        for p in profile["programmes"]:
            with st.container(border=True):
                st.markdown(
                    f'<span style="color:#0F5C6E; font-weight:600;">{tr(p["name"])}</span>',
                    unsafe_allow_html=True,
                )
                st.caption(
                    f'<span style="color:#1E293B;">{tr(p["level"])} · {tr(p["duration"])}</span>',
                    unsafe_allow_html=True,
                )
                st.write(tr(p["description"]))

        st.subheader(T["home_expertise"])
        areas = (bot.lecturers["expertise"].str.split(";").explode()
                 .str.strip().str.title().value_counts()).head(10)
        st.bar_chart(areas, horizontal=True, color="#0F5C6E", x_label="", y_label="")

# leaderdship design
    with right: 
        st.subheader(T["home_leadership"])
        with st.container(border=True):
            leaders = profile["leadership"]
            for i, person in enumerate(leaders):
                st.markdown(f"""
                <div style="line-height:1.4; margin-bottom:{'0.75rem' if i < len(leaders) - 1 else '0'};
                            padding-bottom:{'0.85rem' if i < len(leaders) - 1 else '0.85rem'};
                            border-bottom:{'1px solid #E2E8F0' if i < len(leaders) - 1 else 'none'};">
                    <div style="font-size:0.88rem; color:#0F5C6E; font-weight:600;">{tr(person['role'])}</div>
                    <div style="font-size:1.05rem; font-weight:600; color:#1E293B;">{person['name']}</div>
                    <a href="mailto:{person['email']}" style="font-size:0.84rem; color:#475569; text-decoration:none;">{person['email']}</a>
                </div>
                """, unsafe_allow_html=True)

        st.subheader(T["home_find_us"])
        with st.container(border=True):
            loc = profile["location"]
            st.map(pd.DataFrame({"lat": [loc["latitude"]], "lon": [loc["longitude"]]}),
                   zoom=15, height=220)
            c = profile["contact"]
            st.markdown(
                f"📍 {loc['address']}  \n"
                f"📞 {c['phone']}  \n"
                f"📧 [{c['email']}](mailto:{c['email']})  \n"
                f"🕒 {c['office_hours']}  \n"
                f"🌐 [{c['website']}]({c['website']})"
            )

        st.subheader(T["home_docs"])
        with st.container(border=True):
            if not len(library):
                st.caption(T["home_no_docs"])
            for name, data in library.files.items():
                st.download_button(f"📄 {name}", data, file_name=name,
                                   mime="application/pdf", width="stretch")

# ------------------------------------------------------------- chat
elif page == "nav_chat":
    chat_sub = (
        "Tanya tentang struktur kursus, yuran, pensyarah, atau bas kampus."
        if lang == "ms"
        else "Ask about courses, fees, lecturers, or campus buses."
    )
    page_header("AskPSM", T["nav_chat"], chat_sub)
    st.session_state.setdefault("messages", [])

    def handle(question):
        # Look at the previous bot intent (instant, no API call)
        last_intent = next(
            (m.get("intent") for m in reversed(st.session_state.messages)
             if m["role"] == "assistant" and m.get("intent")),
            None,
        )

        ql = question.lower()
        query_for_bot = question

        # If the user asks a follow-up like "where to wait the bus?" right after C10
        if last_intent == "bus_to_town" and any(w in ql for w in ["wait", "tunggu", "where", "mana", "stop"]):
            if not any(w in ql for w in ["johor", "sanwa", "la holidays", "kl", "melaka", "kampung", "home"]):
                query_for_bot = "where to wait for c10 bus to kuantan"

        r = bot.respond(query_for_bot, default_lang=lang)
        r["source"] = "written"
        if r["try_documents"] and doc_qa:
            try:
                with st.spinner("…"):
                    found = doc_qa.answer(query_for_bot, r["lang"])
                if found:
                    r.update(answer=found["answer"], sources=found["sources"],
                             source="documents")
            except PosterReaderError as e:
                st.toast(str(e))
        if r.get("intent") == "campus_shuttle":
            r["images"] = [
                (str(DATA / "bus_schedule.jpg"), "UMPSA Paya Besar Campus Shuttle"),
            ]
        elif r.get("intent") == "bus_to_town":
            r["images"] = [
                (str(DATA / "bas_my_c10.png"), "BAS.MY Kuantan C10 — Laluan Gambang"),
            ]
        elif r.get("intent") == "library":
            r["images"] = [
                (str(DATA / "library_hours.png"), "UMPSA Library Opening Hours"),
            ]
        st.session_state.messages += [{"role": "user", "answer": question},
                                      {"role": "assistant", **r}]

    if not st.session_state.messages:
        st.write(T["chat_start"])
        cols = st.columns(3)
        for i, q in enumerate(T["quick"]):
            cols[i % 3].button(q, width="stretch", on_click=handle, args=(q,))

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["answer"])
            for img_path, caption in m.get("images", []):
                st.image(img_path, caption=caption, width="stretch")
            if m.get("sources"):
                st.caption(f"📄 {T['sources']}: " + "; ".join(m["sources"]))
            if show_debug and m["role"] == "assistant":
                st.caption(" · ".join(f"{t}: {p:.0%}" for t, p in m["top"])
                           + f" · lang={m['lang']} · answer={m['source']}")

    if prompt := st.chat_input(T["chat_placeholder"]):
        handle(prompt)
        st.rerun()


# --------------------------------------------------- poster / PDF reader
elif page == "nav_poster":
    poster_sub = (
        "Muat naik poster acara atau PDF program dan tanya apa sahaja tentangnya."
        if lang == "ms"
        else "Upload an event poster or programme PDF and ask anything about it."
    )
    page_header("AskPSM", T["nav_poster"], poster_sub)

    if not reader:
        st.warning("This feature needs a working Gemini API key. Add `GEMINI_API_KEY` "
                   "to `.streamlit/secrets.toml` (locally) or the app's Secrets "
                   "settings on Streamlit Cloud.")
        st.stop()

    @st.cache_data(show_spinner=False, max_entries=50)
    def cached_details(file_hash, _data, name):
        return reader.extract_details(_data, name)

    upload = st.file_uploader(f"Poster / PDF (max {MAX_FILE_MB} MB)",
                              type=list(SUPPORTED_TYPES))
    if not upload:
        st.stop()

    data = upload.getvalue()
    file_hash = hashlib.sha256(data).hexdigest()
    if st.session_state.get("poster_hash") != file_hash:
        st.session_state.poster_hash = file_hash
        st.session_state.poster_chat = []

    try:
        with st.spinner("…"):
            info = cached_details(file_hash, data, upload.name)
    except PosterReaderError as e:
        st.error(str(e))
        st.stop()

    left, right = st.columns([2, 3])
    with left:
        if upload.type.startswith("image/"):
            st.image(data, width="stretch")
        else:
            st.caption(f"📄 {upload.name}")
    with right:
        if not info.get("is_event_or_programme", True):
            st.info("This doesn't look like an event or programme document, "
                    "but you can still ask questions about it below.")
        st.subheader(info.get("title") or "Untitled")
        st.write(info.get("summary", ""))
        labels = {"date": "📅", "time": "🕒", "venue": "📍", "organiser": "🏛️",
                  "target_audience": "👥", "fee": "💰", "registration": "📝",
                  "contact": "📞"}
        for key, icon in labels.items():
            if info.get(key):
                st.markdown(f"{icon} **{key.replace('_', ' ').capitalize()}:** {info[key]}")
        ics = make_ics(info)
        if ics:
            st.download_button("📅 Add to my calendar", ics, file_name="event.ics",
                               mime="text/calendar")

    st.divider()
    st.caption(f"Answers come only from this file · model: {reader.model}")
    for role, text in st.session_state.poster_chat:
        with st.chat_message(role):
            st.markdown(text)

    if question := st.chat_input("e.g. 'Do I need to register?' / 'Perlu daftar ke?'"):
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("…"):
                    answer = reader.ask(data, upload.name, question,
                                        st.session_state.poster_chat[-6:])
            except PosterReaderError as e:
                answer = f"⚠️ {e}"
            st.markdown(answer)
        st.session_state.poster_chat += [("user", question), ("assistant", answer)]

# --------------------------------------------------------- quick links
elif page == "nav_links":
    page_header("AskPSM", T["links_title"], T["links_sub"])

    links = profile.get("quick_links", [])
    for row in range(0, len(links), 2):
        cols = st.columns(2)
        for col, item in zip(cols, links[row : row + 2]):
            with col.container(border=True, height=235):
                st.subheader(tr(item["title"]))
                st.write(tr(item["description"]))
                st.link_button(T["open_link"], item["url"], width="stretch")

# ------------------------------------------------------- model insights
else:
    ai_sub = (
        "Lihat cara pengelasan niat, carian dokumen (RAG) dan Gemini berfungsi bersama."
        if lang == "ms"
        else "See how intent classification, document search (RAG), and Gemini work together."
    )
    page_header("AskPSM", T["nav_ai"], ai_sub)

    results = get_results()

    steps = (
        [
            ("01", "Pengesanan bahasa", "Mengesan soalan Bahasa Melayu atau Inggeris supaya jawapan sepadan."),
            ("02", "Pengelasan niat", "TF-IDF bersama model ML terbaik menentukan topik soalan."),
            ("03", "RAG (PDF rasmi)", "Mencari halaman PDF paling relevan; Gemini menjawab berdasarkan halaman tersebut."),
            ("04", "Guardrails", "Menolak soalan keyakinan rendah atau guna jawapan bertulis jika tiada dalam PDF."),
        ]
        if lang == "ms"
        else [
            ("01", "Language detection", "Picks English or BM so the reply matches the student's language."),
            ("02", "Intent classification", "TF-IDF + the best of four ML models decides the topic."),
            ("03", "RAG (Official PDFs)", "Finds the most relevant PDF pages; Gemini answers only from them, citing the page."),
            ("04", "Guardrails", "Low-confidence questions are rejected, or the written answer is used instead."),
        ]
    )
    step_cols = st.columns(4)
    for col, (num, title, desc) in zip(step_cols, steps):
        with col:
            st.markdown(f"""
            <div style="
                background:#FFFFFF;
                border:1px solid #E2E8F0;
                border-top:4px solid #0F5C6E;
                border-radius:12px;
                padding:0.9rem 1rem;
                min-height:145px;
                margin-bottom:1rem;
            ">
                <div style="font-size:0.75rem; font-weight:700; color:#0F5C6E; margin-bottom:0.25rem;">STEP {num}</div>
                <div style="font-size:0.95rem; font-weight:600; color:#1E293B; margin-bottom:0.35rem;">{title}</div>
                <div style="font-size:0.84rem; color:#475569; line-height:1.45;">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Training phrases", results["n_samples"])
    c2.metric("Topics (intents)", results["n_intents"])
    c3.metric("Test accuracy", f"{results['test_accuracy']:.1%}")
    c4.metric("PDF pages indexed", len(library.pages))

    st.subheader("Model comparison")
    with st.container(border=True):
        comp = results["comparison"].copy()
        st.bar_chart(
            comp.set_index("model")["cv_f1_macro"],
            horizontal=True,
            color="#0F5C6E",
            x_label="",
            y_label="",
        )
        st.dataframe(
            comp.style.format({c: "{:.3f}" for c in comp.columns if c != "model"}),
            hide_index=True,
            width="stretch",
        )
        st.caption(f"Selected model: **{results['best_model']}** (highest macro F1).")

    left, right = st.columns(2)
    with left:
        st.subheader("Performance per topic")
        with st.container(border=True):
            st.dataframe(results["report"].style.format("{:.2f}"), width="stretch")
    with right:
        st.subheader("Confusion matrix (test set)")
        with st.container(border=True):
            cm = results["confusion"]
            fig, ax = plt.subplots(figsize=(7, 6))
            ax.imshow(cm.values, cmap="Blues")
            ax.set_xticks(range(len(cm)), cm.columns, rotation=60, ha="right")
            ax.set_yticks(range(len(cm)), cm.index)
            vmax = cm.values.max() if cm.values.size else 1
            for i in range(len(cm)):
                for j in range(len(cm)):
                    val = cm.values[i, j]
                    if val:
                        ax.text(
                            j, i, val, ha="center", va="center",
                            color="white" if val > vmax * 0.5 else "#1E293B",
                        )
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            fig.tight_layout()
            st.pyplot(fig)

    st.subheader("Try it")
    with st.container(border=True):
        q = st.text_input("Type any question to see how the AI processes it")
        if q:
            r = bot.respond(q, default_lang=lang)
            st.write(f"Detected language: **{r['lang']}** · "
                     f"try documents: **{r['try_documents']}**")
            st.dataframe(
                [{"intent": t, "confidence": f"{p:.1%}"} for t, p in r["top"]],
                hide_index=True,
                width="stretch",
            )
            hits = library.search(q)
            if hits:
                st.write("Most relevant PDF pages (retrieval step):")
                st.dataframe(
                    [{"document": d, "page": p, "similarity": round(s, 3)}
                     for d, p, s in hits],
                    hide_index=True,
                    width="stretch",
                )
