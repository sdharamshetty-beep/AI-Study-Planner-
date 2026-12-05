"""
AI Study Planner (styled edition)
---------------------------------
Features:
  1. Add / delete subjects via pop-up dialogs (button-style), difficulty badges, exam countdown
  2. Set available study hours for each weekday
  3. Generate a timetable (AI via Claude, or built-in smart scheduler)
  4. Track progress by ticking off completed sessions
  5. Mock interview tracker

Run with:  streamlit run app.py
Needs:     pip install streamlit pandas anthropic   (streamlit >= 1.37 recommended for dialogs)
"""

import base64
import json
import mimetypes
import os
from datetime import date, datetime, timedelta

import pandas as pd
import streamlit as st

DATA_FILE = "study_data.json"
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BANNER_FILES = ["banner.jpg", "banner.jpeg", "banner.png", "banner.webp", "banner.avif"]
DIFF_COLORS = {1: "#22c55e", 2: "#84cc16", 3: "#eab308", 4: "#f97316", 5: "#ef4444"}
DIFF_LABELS = {1: "Easy", 2: "Mild", 3: "Medium", 4: "Hard", 5: "Very hard"}


# --------------------------------------------------------------------------
# Storage
# --------------------------------------------------------------------------
def default_data():
    return {
        "subjects": [],
        "availability": {d: 2.0 for d in WEEKDAYS},
        "timetable": [],
        "mock_interviews": [],
        "mock_goal": 10,
    }


def load_data():
    if os.path.exists(DATA_FILE):
        try:
            with open(DATA_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            base = default_data()
            base.update(data)
            return base
        except (json.JSONDecodeError, OSError):
            pass
    return default_data()


def save_data(data):
    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


# --------------------------------------------------------------------------
# Scheduling helpers (unchanged logic)
# --------------------------------------------------------------------------
def build_days(start, horizon, availability):
    days = {}
    for i in range(horizon):
        d = start + timedelta(days=i)
        hours = float(availability.get(WEEKDAYS[d.weekday()], 0))
        if hours > 0:
            days[d.isoformat()] = hours
    return days


def smart_schedule(subjects, availability, start, horizon):
    remaining = {s["name"]: float(s["hours_needed"]) for s in subjects}
    exam = {s["name"]: datetime.strptime(s["exam_date"], "%Y-%m-%d").date() for s in subjects}
    difficulty = {s["name"]: int(s["difficulty"]) for s in subjects}

    entries = []
    for iso, hours in build_days(start, horizon, availability).items():
        day = date.fromisoformat(iso)
        today_hours = {}
        for _ in range(int(hours * 2)):
            best, best_score = None, 0.0
            for name, left in remaining.items():
                if left <= 0 or day >= exam[name]:
                    continue
                days_left = max(1, (exam[name] - day).days)
                score = difficulty[name] * left / days_left / (1 + today_hours.get(name, 0))
                if score > best_score:
                    best, best_score = name, score
            if best is None:
                break
            remaining[best] -= 0.5
            today_hours[best] = today_hours.get(best, 0) + 0.5
        for name, h in today_hours.items():
            entries.append({"date": iso, "subject": name, "hours": h, "topic": "", "done": False})
    return entries


def clean_json(text):
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1:
        raise ValueError("No JSON list found in AI response")
    return json.loads(text[start : end + 1])


def validate_entries(raw, subjects, days_map):
    names = {s["name"] for s in subjects}
    used, out = {}, []
    for r in raw:
        try:
            d, sub, h = str(r["date"]), r["subject"], float(r["hours"])
        except (KeyError, TypeError, ValueError):
            continue
        if sub not in names or d not in days_map or h <= 0:
            continue
        h = min(h, days_map[d] - used.get(d, 0))
        if h <= 0:
            continue
        used[d] = used.get(d, 0) + h
        out.append(
            {"date": d, "subject": sub, "hours": round(h, 2), "topic": str(r.get("topic", "")), "done": False}
        )
    out.sort(key=lambda e: e["date"])
    return out


SAMPLE_SUBJECTS = [
    ("Mathematics", 5, 20.0, 21),
    ("Physics", 4, 16.0, 18),
    ("Chemistry", 4, 14.0, 20),
    ("English", 2, 8.0, 15),
    ("Computer Science", 3, 12.0, 25),
]


def add_subjects(data, items):
    existing = {s["name"].lower() for s in data["subjects"]}
    added = []
    for it in items:
        name = str(it.get("name", "")).strip()
        if not name or name.lower() in existing:
            continue
        data["subjects"].append(
            {
                "name": name,
                "difficulty": int(it.get("difficulty", 3)),
                "hours_needed": float(it.get("hours_needed", 10)),
                "exam_date": it.get("exam_date") or (date.today() + timedelta(days=14)).isoformat(),
            }
        )
        existing.add(name.lower())
        added.append(name)
    if added:
        save_data(data)
    return added


def extract_subjects_from_image(api_key, model, image_bytes, media_type):
    import anthropic

    client = anthropic.Anthropic(api_key=api_key)
    msg = client.messages.create(
        model=model,
        max_tokens=2000,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": base64.b64encode(image_bytes).decode(),
                        },
                    },
                    {
                        "type": "text",
                        "text": (
                            "This image shows a syllabus, exam schedule or list of subjects. "
                            "Extract every school/college subject. Reply with ONLY a JSON list. "
                            'Each item: {"name": "<subject>", "difficulty": <1-5 guess>, '
                            '"exam_date": "YYYY-MM-DD or empty string if not shown"}.'
                        ),
                    },
                ],
            }
        ],
    )
    return clean_json(msg.content[0].text)


def ai_schedule(api_key, model, subjects, availability, start, horizon, image_bytes=None, media_type=None):
    import anthropic

    days_map = build_days(start, horizon, availability)
    days_info = [
        {"date": iso, "weekday": WEEKDAYS[date.fromisoformat(iso).weekday()], "available_hours": h}
        for iso, h in days_map.items()
    ]
    prompt = f"""You are a study planning assistant. Create a study timetable.

Subjects (difficulty 1=easy to 5=hard):
{json.dumps(subjects, indent=2)}

Days and available study hours:
{json.dumps(days_info, indent=2)}

Rules:
- Never schedule more than available_hours on a day.
- Never schedule a subject on or after its exam_date.
- Give each subject close to its hours_needed in total (before the exam), if time allows.
- Give harder subjects and closer exams more priority.
- Mix subjects across a day; use blocks of 0.5 to 2 hours.
- Add a short "topic" suggestion for each session (e.g. "Revise chapter 1 + practice problems").

Reply with ONLY a JSON list, no other text. Each item:
{{"date": "YYYY-MM-DD", "subject": "<exact subject name>", "hours": <number>, "topic": "<short text>"}}"""

    content = [{"type": "text", "text": prompt}]
    if image_bytes:
        content = [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": media_type or "image/png",
                    "data": base64.b64encode(image_bytes).decode(),
                },
            },
            {
                "type": "text",
                "text": (
                    prompt
                    + "\n\nThe attached image is the person's existing study planner. Use it as the "
                    "basis for the new timetable: keep its subjects, session lengths, daily patterns "
                    "and style where possible, while still following the rules above."
                ),
            },
        ]

    client = anthropic.Anthropic(api_key=api_key)
    msg = client.messages.create(model=model, max_tokens=8000, messages=[{"role": "user", "content": content}])
    raw = clean_json(msg.content[0].text)
    entries = validate_entries(raw, subjects, days_map)
    if not entries:
        raise ValueError("AI returned no usable sessions")
    return entries


# --------------------------------------------------------------------------
# Styling helpers
# --------------------------------------------------------------------------
CSS = """
<style>
.block-container {padding-top: 1.2rem; max-width: 1200px;}
#MainMenu, footer {visibility: hidden;}

/* Banner: image is cropped to fit, centred, with rounded corners and a title overlay */
.banner {
    position: relative; width: 100%; height: 260px; border-radius: 20px; overflow: hidden;
    box-shadow: 0 10px 30px rgba(0,0,0,.18); margin-bottom: 1.2rem;
}
.banner img {width: 100%; height: 100%; object-fit: cover; object-position: center;}
.banner .overlay {
    position: absolute; inset: 0; display: flex; flex-direction: column; justify-content: flex-end;
    padding: 1.4rem 1.8rem; color: #fff;
    background: linear-gradient(to top, rgba(15,23,42,.85) 0%, rgba(15,23,42,.15) 60%, rgba(15,23,42,0) 100%);
}
.banner .overlay h1 {margin: 0; font-size: 2.1rem; font-weight: 800; color: #fff;}
.banner .overlay p {margin: .2rem 0 0; opacity: .9;}
.banner-fallback {
    border-radius: 20px; padding: 2.2rem 2rem; margin-bottom: 1.2rem; color: #fff;
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 50%, #ec4899 100%);
    box-shadow: 0 10px 30px rgba(99,102,241,.35);
}
.banner-fallback h1 {margin: 0; font-size: 2.1rem; font-weight: 800; color: #fff;}
.banner-fallback p {margin: .2rem 0 0; opacity: .9;}

/* Buttons */
div.stButton > button, div.stFormSubmitButton > button {
    border-radius: 12px; font-weight: 600; padding: .55rem 1.1rem; transition: all .15s ease;
}
div.stButton > button:hover, div.stFormSubmitButton > button:hover {
    transform: translateY(-1px); box-shadow: 0 6px 16px rgba(99,102,241,.28);
}
div.stButton > button[kind="primary"], div.stFormSubmitButton > button[kind="primary"] {
    background: linear-gradient(135deg, #6366f1, #8b5cf6); border: none; color: #fff;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {gap: 6px;}
.stTabs [data-baseweb="tab"] {
    border-radius: 12px 12px 0 0; padding: .6rem 1.1rem; font-weight: 600;
}
.stTabs [aria-selected="true"] {background: rgba(99,102,241,.12);}

/* Metric cards */
div[data-testid="stMetric"] {
    background: linear-gradient(135deg, rgba(99,102,241,.10), rgba(236,72,153,.08));
    border: 1px solid rgba(99,102,241,.20); border-radius: 16px; padding: 14px 18px;
}

/* Subject cards */
.subj-card {
    border-left: 6px solid var(--c); border-radius: 14px; padding: 12px 16px;
    background: rgba(127,127,127,.07); margin-bottom: 4px;
}
.subj-card .t {font-size: 1.05rem; font-weight: 700;}
.badge {
    display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: .75rem;
    font-weight: 700; color: #fff; margin-right: 6px; background: var(--c);
}
.chip {
    display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: .75rem;
    background: rgba(127,127,127,.18); margin-right: 6px;
}
.section-title {font-size: 1.25rem; font-weight: 800; margin: .6rem 0 .4rem;}
.day-head {font-weight: 800; color: #6366f1; margin-bottom: 4px;}
</style>
"""


def banner_html():
    path = next((os.path.join(BASE_DIR, f) for f in BANNER_FILES if os.path.exists(os.path.join(BASE_DIR, f))), None)
    if not path:
        return (
            '<div class="banner-fallback"><h1>📚 AI Study Planner</h1>'
            "<p>Plan smarter, study better. (Add banner.jpg next to app.py to show your photo here.)</p></div>"
        )
    mime = mimetypes.guess_type(path)[0] or ("image/avif" if path.endswith(".avif") else "image/jpeg")
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    return (
        f'<div class="banner"><img src="data:{mime};base64,{b64}" alt="banner">'
        '<div class="overlay"><h1>📚 AI Study Planner</h1>'
        "<p>Plan smarter, study better, track every session.</p></div></div>"
    )


def dialog(title):
    """Use st.dialog when available, otherwise fall back to an inline expander."""
    if hasattr(st, "dialog"):
        return st.dialog(title)

    def deco(fn):
        def wrapper():
            with st.expander(title, expanded=True):
                fn()

        return wrapper

    return deco


# --------------------------------------------------------------------------
# Dialogs (the "button type" add-subject options)
# --------------------------------------------------------------------------
@dialog("➕ Add a subject")
def add_subject_dialog():
    data = st.session_state.data
    with st.form("add_subject", clear_on_submit=True, border=False):
        name = st.text_input("Subject name", placeholder="e.g. Mathematics")
        c1, c2 = st.columns(2)
        difficulty = c1.slider("Difficulty (1 easy - 5 hard)", 1, 5, 3)
        hours_needed = c2.number_input("Total hours needed", 1.0, 500.0, 10.0, 0.5)
        exam_date = st.date_input("Exam date", value=date.today() + timedelta(days=14))
        if st.form_submit_button("Add subject", type="primary", use_container_width=True):
            name = name.strip()
            if not name:
                st.error("Please enter a subject name.")
            elif any(s["name"].lower() == name.lower() for s in data["subjects"]):
                st.error("That subject already exists.")
            else:
                data["subjects"].append(
                    {
                        "name": name,
                        "difficulty": difficulty,
                        "hours_needed": hours_needed,
                        "exam_date": exam_date.isoformat(),
                    }
                )
                save_data(data)
                st.toast(f"Added {name}", icon="✅")
                st.rerun()


@dialog("🖼️ Add subjects from an image")
def image_subject_dialog():
    data = st.session_state.data
    st.caption(
        "Upload a screenshot (Windows: Win+Shift+S, Mac: Cmd+Shift+4) or a photo of your syllabus. "
        "Claude reads the subjects from it."
    )
    img = st.file_uploader("Upload image", type=["png", "jpg", "jpeg", "webp"])
    if img is not None:
        st.image(img, caption="Your uploaded image", use_container_width=True)
        img_key = st.text_input(
            "Anthropic API key", value=os.environ.get("ANTHROPIC_API_KEY", ""), type="password", key="img_api_key"
        )
        if st.button("Read subjects from image", type="primary", use_container_width=True):
            if not img_key:
                st.error("Enter your API key first.")
            else:
                with st.spinner("Reading your image..."):
                    try:
                        found = extract_subjects_from_image(img_key, "claude-sonnet-5-5", img.getvalue(), img.type)
                        items = [
                            {
                                "name": f.get("name"),
                                "difficulty": f.get("difficulty", 3),
                                "hours_needed": 10,
                                "exam_date": f.get("exam_date") or None,
                            }
                            for f in found
                        ]
                        added = add_subjects(data, items)
                        if added:
                            st.toast("Added: " + ", ".join(added), icon="✅")
                            st.rerun()
                        else:
                            st.info("No new subjects found in the image.")
                    except Exception as e:
                        st.error(f"Could not read the image: {e}")


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------
st.set_page_config(page_title="AI Study Planner", page_icon="📚", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(banner_html(), unsafe_allow_html=True)

if "data" not in st.session_state:
    st.session_state.data = load_data()
data = st.session_state.data

tab_subjects, tab_hours, tab_plan, tab_progress, tab_mock = st.tabs(
    ["📘 Subjects", "⏰ Available hours", "🗓️ Timetable", "✅ Progress", "🎤 Mock interviews"]
)

# ---- Tab 1: Subjects -----------------------------------------------------
with tab_subjects:
    st.markdown('<div class="section-title">Manage subjects</div>', unsafe_allow_html=True)
    b1, b2, b3, _ = st.columns([1.2, 1.4, 1.4, 3])
    if b1.button("➕ Add subject", type="primary", use_container_width=True):
        add_subject_dialog()
    if b2.button("🖼️ From image", use_container_width=True):
        image_subject_dialog()
    if b3.button("✨ Sample subjects", use_container_width=True):
        items = [
            {
                "name": n,
                "difficulty": diff,
                "hours_needed": hrs,
                "exam_date": (date.today() + timedelta(days=days)).isoformat(),
            }
            for n, diff, hrs, days in SAMPLE_SUBJECTS
        ]
        added = add_subjects(data, items)
        if added:
            st.toast("Added: " + ", ".join(added), icon="✅")
            st.rerun()
        else:
            st.info("Sample subjects are already in your list.")

    st.markdown('<div class="section-title">Your subjects</div>', unsafe_allow_html=True)
    if not data["subjects"]:
        st.info("No subjects yet. Click **➕ Add subject** to start.")
    else:
        sm1, sm2, sm3 = st.columns(3)
        sm1.metric("Subjects", len(data["subjects"]))
        sm2.metric("Total hours needed", round(sum(float(s["hours_needed"]) for s in data["subjects"]), 1))
        nearest = min(date.fromisoformat(s["exam_date"]) for s in data["subjects"])
        sm3.metric("Next exam in", f"{(nearest - date.today()).days} days")
        st.write("")

    for i, s in enumerate(data["subjects"]):
        diff = int(s["difficulty"])
        days_left = (date.fromisoformat(s["exam_date"]) - date.today()).days
        c_card, c_btn = st.columns([12, 1])
        c_card.markdown(
            f"""<div class="subj-card" style="--c:{DIFF_COLORS.get(diff, '#6366f1')}">
            <div class="t">{s['name']}</div>
            <span class="badge">{DIFF_LABELS.get(diff, diff)} · {diff}/5</span>
            <span class="chip">⏱ {s['hours_needed']} h</span>
            <span class="chip">📅 {s['exam_date']}</span>
            <span class="chip">{'⚠️ ' if 0 <= days_left <= 7 else ''}{days_left} days left</span>
            </div>""",
            unsafe_allow_html=True,
        )
        if c_btn.button("🗑", key=f"del_{i}", help="Delete subject"):
            data["subjects"].pop(i)
            save_data(data)
            st.rerun()

# ---- Tab 2: Available hours ----------------------------------------------
with tab_hours:
    st.markdown('<div class="section-title">How many hours can you study each day?</div>', unsafe_allow_html=True)
    with st.container(border=True):
        cols = st.columns(7)
        for col, day in zip(cols, WEEKDAYS):
            data["availability"][day] = col.number_input(
                day[:3], 0.0, 16.0, float(data["availability"].get(day, 0)), 0.5, key=f"avail_{day}"
            )
    weekly = sum(data["availability"].values())
    h1, h2 = st.columns(2)
    h1.metric("Total hours per week", weekly)
    h2.metric("Average per day", round(weekly / 7, 1))
    st.bar_chart(pd.Series({d[:3]: data["availability"][d] for d in WEEKDAYS}))
    if st.button("💾 Save hours", type="primary"):
        save_data(data)
        st.toast("Saved!", icon="✅")

# ---- Tab 3: Timetable ----------------------------------------------------
with tab_plan:
    st.markdown('<div class="section-title">Generate your timetable</div>', unsafe_allow_html=True)
    with st.container(border=True):
        c1, c2 = st.columns(2)
        horizon = c1.slider("Plan how many days ahead?", 3, 60, 14)
        mode = c2.radio("Method", ["Smart scheduler (no API key)", "AI (Claude)"], horizontal=True)

        api_key, model = "", "claude-sonnet-5-5"
        if mode == "AI (Claude)":
            k1, k2 = st.columns([3, 2])
            api_key = k1.text_input(
                "Anthropic API key",
                value=os.environ.get("ANTHROPIC_API_KEY", ""),
                type="password",
                help="Or set the ANTHROPIC_API_KEY environment variable.",
            )
            model = k2.text_input("Model", value=model)

        with st.expander("🖼️ Use my existing study planner image (optional, AI mode)"):
            planner_img = st.file_uploader(
                "Upload planner image", type=["png", "jpg", "jpeg", "webp"], key="planner_img"
            )
            if planner_img is not None:
                st.image(planner_img, caption="Your study planner", width=400)
                if mode != "AI (Claude)":
                    st.info("Switch the method to 'AI (Claude)' so the AI can use this image.")

        generate = st.button("✨ Generate timetable", type="primary", use_container_width=True)

    if generate:
        if not data["subjects"]:
            st.error("Add at least one subject first.")
        elif sum(data["availability"].values()) == 0:
            st.error("Set some available hours first.")
        else:
            start = date.today()
            entries = None
            if mode == "AI (Claude)":
                if not api_key:
                    st.error("Enter your API key, or switch to the Smart scheduler.")
                else:
                    with st.spinner("Claude is planning your timetable..."):
                        try:
                            entries = ai_schedule(
                                api_key,
                                model,
                                data["subjects"],
                                data["availability"],
                                start,
                                horizon,
                                image_bytes=planner_img.getvalue() if planner_img else None,
                                media_type=planner_img.type if planner_img else None,
                            )
                        except Exception as e:
                            st.warning(f"AI planning failed ({e}). Using the smart scheduler instead.")
                            entries = smart_schedule(data["subjects"], data["availability"], start, horizon)
            else:
                entries = smart_schedule(data["subjects"], data["availability"], start, horizon)

            if entries is not None:
                data["timetable"] = entries
                save_data(data)
                st.success(f"Created {len(entries)} study sessions!")

    if data["timetable"]:
        df = pd.DataFrame(data["timetable"])
        df["day"] = pd.to_datetime(df["date"]).dt.day_name()
        df = df[["date", "day", "subject", "hours", "topic"]]
        df.columns = ["Date", "Day", "Subject", "Hours", "Topic"]
        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Hours": st.column_config.NumberColumn("Hours", format="%.1f h"),
                "Topic": st.column_config.TextColumn("Topic", width="large"),
            },
        )
        d1, d2, _ = st.columns([1, 1, 4])
        d1.download_button(
            "⬇️ Download CSV", df.to_csv(index=False).encode("utf-8"), "timetable.csv", "text/csv",
            use_container_width=True,
        )
        if d2.button("🧹 Clear", use_container_width=True):
            data["timetable"] = []
            save_data(data)
            st.rerun()
    else:
        st.info("No timetable yet.")

# ---- Tab 4: Progress -----------------------------------------------------
with tab_progress:
    st.markdown('<div class="section-title">Track your progress</div>', unsafe_allow_html=True)
    summary = st.container()

    if not data["timetable"]:
        st.info("Generate a timetable first.")
    else:
        by_day = {}
        for i, e in enumerate(data["timetable"]):
            by_day.setdefault(e["date"], []).append((i, e))

        for day_iso, items in by_day.items():
            d = date.fromisoformat(day_iso)
            with st.container(border=True):
                st.markdown(
                    f'<div class="day-head">{d.strftime("%A, %d %b %Y")}</div>', unsafe_allow_html=True
                )
                for i, e in items:
                    label = f"{e['subject']} - {e['hours']} h" + (f"  ({e['topic']})" if e["topic"] else "")
                    checked = st.checkbox(label, value=e["done"], key=f"done_{i}")
                    if checked != e["done"]:
                        e["done"] = checked
                        save_data(data)

        tt = pd.DataFrame(data["timetable"])
        total, done = tt["hours"].sum(), tt.loc[tt["done"], "hours"].sum()
        with summary:
            m1, m2, m3 = st.columns(3)
            m1.metric("Planned hours", round(total, 1))
            m2.metric("Completed hours", round(done, 1))
            m3.metric("Completion", f"{(done / total * 100) if total else 0:.0f}%")
            st.progress(float(done / total) if total else 0.0)

            per_subject = pd.DataFrame(
                {
                    "Planned": tt.groupby("subject")["hours"].sum(),
                    "Completed": tt[tt["done"]].groupby("subject")["hours"].sum(),
                }
            ).fillna(0)
            st.bar_chart(per_subject)

# ---- Tab 5: Mock interviews ----------------------------------------------
with tab_mock:
    st.markdown('<div class="section-title">Mock interview tracker</div>', unsafe_allow_html=True)
    mocks = data["mock_interviews"]

    with st.expander("➕ Log a mock interview", expanded=not mocks):
        with st.form("add_mock", clear_on_submit=True, border=False):
            c1, c2, c3 = st.columns(3)
            m_date = c1.date_input("Date", value=date.today())
            m_type = c2.selectbox("Type", ["HR", "Technical", "Aptitude", "Group Discussion", "Other"])
            m_score = c3.slider("Score (1-10)", 1, 10, 5)
            m_company = st.text_input("Company / topic (optional)")
            m_notes = st.text_area("Feedback / what to improve")
            if st.form_submit_button("Add mock interview", type="primary"):
                mocks.append(
                    {
                        "date": m_date.isoformat(),
                        "type": m_type,
                        "company": m_company.strip(),
                        "score": m_score,
                        "notes": m_notes.strip(),
                    }
                )
                mocks.sort(key=lambda m: m["date"])
                save_data(data)
                st.toast("Mock interview logged!", icon="✅")
                st.rerun()

    goal = st.number_input("My goal (number of mock interviews)", 1, 500, int(data.get("mock_goal", 10)))
    if goal != data.get("mock_goal"):
        data["mock_goal"] = int(goal)
        save_data(data)

    count = len(mocks)
    avg = sum(m["score"] for m in mocks) / count if count else 0
    m1, m2, m3 = st.columns(3)
    m1.metric("Mock interviews given", count)
    m2.metric("Average score", f"{avg:.1f}/10")
    m3.metric("Latest score", f"{mocks[-1]['score']}/10" if count else "-")
    st.progress(min(1.0, count / goal))
    st.caption(f"{count} of {goal} mock interviews done")

    if mocks:
        chart_df = pd.DataFrame(
            {"Score": [m["score"] for m in mocks]},
            index=[f"{i + 1}. {m['date']}" for i, m in enumerate(mocks)],
        )
        st.line_chart(chart_df)

        st.markdown('<div class="section-title">History</div>', unsafe_allow_html=True)
        for i in range(len(mocks) - 1, -1, -1):
            m = mocks[i]
            with st.container(border=True):
                c1, c2 = st.columns([10, 1])
                title = f"{m['date']} - {m['type']}" + (f" - {m['company']}" if m["company"] else "")
                c1.markdown(f"**{title}** &nbsp; `Score {m['score']}/10`")
                if m["notes"]:
                    c1.caption(m["notes"])
                if c2.button("🗑", key=f"del_mock_{i}", help="Delete"):
                    mocks.pop(i)
                    save_data(data)
                    st.rerun()
    else:
        st.info("No mock interviews logged yet.")
