import random

import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="Dental Treatment Assistant", page_icon="🦷", layout="centered")

# ---------------------------------------------------------------- Language
LANGS = {"العربية": "ar", "English": "en"}
_, _mid, _ = st.columns([1, 2, 1])
with _mid:
    choice = st.radio("Language / اللغة", list(LANGS), horizontal=True, key="lang_choice",
                      label_visibility="collapsed")
L = LANGS[choice]
RTL = L == "ar"

TXT = {
    "title": {"ar": "مساعد اختيار التركيبة", "en": "Dental Treatment Assistant"},
    "subtitle": {"ar": "املأ بيانات الحالة وهيقترح عليك أنسب نوع تركيبة أسنان.",
                 "en": "Fill in the case details and get the most suitable dental treatment."},
    "case": {"ar": "📋 بيانات الحالة", "en": "📋 Case details"},
    "missing": {"ar": "عدد الأسنان المفقودة", "en": "Number of missing teeth"},
    "age": {"ar": "السن", "en": "Age"},
    "location": {"ar": "مكان الفقد", "en": "Location of missing teeth"},
    "adjacent": {"ar": "الأسنان المجاورة سليمة؟", "en": "Adjacent teeth healthy?"},
    "budget": {"ar": "الميزانية", "en": "Budget"},
    "bone": {"ar": "حالة العظم", "en": "Bone condition"},
    "gums": {"ar": "حالة اللثة", "en": "Gum condition"},
    "smoker": {"ar": "مدخّن؟", "en": "Smoker?"},
    "diabetes": {"ar": "السكر متحكم فيه؟", "en": "Diabetes controlled?"},
    "go": {"ar": "اقترح التركيبة المناسبة", "en": "Suggest the right treatment"},
    "suggested": {"ar": "التركيبة المقترحة", "en": "Suggested treatment"},
    "confidence": {"ar": "نسبة الثقة لكل نوع", "en": "Confidence per option"},
    "factors": {"ar": "إيه أكتر العوامل تأثيرًا في القرار؟", "en": "Which factors matter most?"},
    "loading": {"ar": "جاري تجهيز النموذج...", "en": "Preparing the model..."},
    "note": {"ar": "⚠️ أداة استرشادية مبنية على بيانات تجريبية (دقة النموذج {a}) ومش بديل لتشخيص الدكتور.",
             "en": "⚠️ Guidance tool built on synthetic data (model accuracy {a}). Not a substitute for a dentist's diagnosis."},
}
OPT = {
    "anterior": {"ar": "أمامي", "en": "Front"}, "posterior": {"ar": "خلفي", "en": "Back"},
    "both": {"ar": "الاتنين", "en": "Both"},
    "yes": {"ar": "أيوه", "en": "Yes"}, "no": {"ar": "لا", "en": "No"},
    "low": {"ar": "قليلة", "en": "Low"}, "medium": {"ar": "متوسطة", "en": "Medium"},
    "high": {"ar": "عالية", "en": "High"},
    "good": {"ar": "كويسة", "en": "Good"}, "poor": {"ar": "ضعيفة", "en": "Poor"},
    "healthy": {"ar": "سليمة", "en": "Healthy"}, "inflamed": {"ar": "ملتهبة", "en": "Inflamed"},
}


def t(k):
    return TXT[k][L]


def o(k):
    return OPT[k][L]


# ---------------------------------------------------------------- Style (forced light colors)
direction = "rtl" if RTL else "ltr"
align = "right" if RTL else "left"
st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700;800&display=swap');
:root {{ --ink:#0f172a; --muted:#475569; --brand:#0284c7; --brand-dark:#0c4a6e; }}
html, body, .stApp, .stApp * {{ font-family: 'Cairo', sans-serif; }}
.stApp {{ direction:{direction}; background:linear-gradient(180deg,#e0f2fe 0%,#f8fafc 45%,#ffffff 100%) !important; }}
.block-container {{ max-width:760px; padding-top:1.5rem; }}
[data-testid="stSidebar"], [data-testid="stHeader"] {{ display:none; }}

/* every piece of normal text is dark, whatever the browser theme is */
.stApp p, .stApp label, .stApp span, .stApp li, .stApp h1, .stApp h2, .stApp h3,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stWidgetLabel"] p,
.stApp [data-testid="stWidgetLabel"] label, .stApp details summary p,
.stApp [data-testid="stRadio"] label p, .stApp [data-testid="stSelectbox"] div {{
    color: var(--ink) !important; text-align:{align};
}}
.stApp [data-testid="stWidgetLabel"] p {{ font-weight:600; }}

/* white cards for the inputs */
.stApp [data-baseweb="select"] > div, .stApp [data-testid="stExpander"] {{
    background:#ffffff !important; border-radius:12px; border:1px solid #cbd5e1;
}}
.stApp [data-testid="stExpander"] details {{ background:#ffffff !important; border-radius:12px; }}

.hero {{ text-align:center; padding:1.2rem 1rem .6rem; }}
.hero .tooth {{ font-size:3.2rem; }}
.stApp .hero h1 {{ font-weight:800; color:var(--brand-dark) !important; margin:.2rem 0; text-align:center; }}
.stApp .hero p {{ color:var(--muted) !important; text-align:center; font-size:1.05rem; }}

.card {{ background:#ffffff; border:1px solid #cbd5e1; border-radius:18px; padding:1.2rem 1.4rem;
        box-shadow:0 4px 18px rgba(14,116,144,.10); margin-bottom:1rem; }}
.card.result {{ border:2px solid var(--brand); background:linear-gradient(135deg,#ecfeff,#ffffff); text-align:center; }}
.card .emoji {{ font-size:2.6rem; }}
.stApp .card.result h2 {{ color:var(--brand-dark) !important; margin:.2rem 0; font-weight:800; text-align:center; }}
.stApp .card.result p {{ color:#334155 !important; text-align:center; }}
.stApp .card b {{ color:var(--brand-dark) !important; }}
.stApp span.badge {{ display:inline-block; background:var(--brand); color:#ffffff !important; border-radius:999px;
         padding:.15rem .9rem; font-weight:700; font-size:.95rem; }}

.bar-row {{ display:flex; align-items:center; gap:.7rem; margin:.5rem 0; direction:{direction}; }}
.stApp .bar-label {{ width:36%; font-weight:600; color:var(--ink) !important; font-size:.95rem; text-align:{align}; }}
.bar-track {{ flex:1; background:#e2e8f0; border-radius:999px; height:12px; overflow:hidden; }}
.bar-fill {{ height:100%; background:linear-gradient(90deg,#38bdf8,#0284c7); border-radius:999px; }}
.stApp .bar-pct {{ width:3rem; text-align:center; color:var(--muted) !important; font-weight:700; direction:ltr; }}
.stApp .note {{ color:var(--muted) !important; font-size:.85rem; text-align:center; margin-top:1.5rem; }}

.stApp div.stButton > button {{ width:100%; background:var(--brand) !important; border:0; border-radius:14px;
        padding:.7rem 1rem; font-size:1.1rem; font-weight:700; }}
.stApp div.stButton > button, .stApp div.stButton > button p {{ color:#ffffff !important; text-align:center; }}
.stApp div.stButton > button:hover {{ background:#0369a1!important; }}

.st-key-lang_choice [role="radiogroup"] {{ justify-content:center; }}
.stApp [data-testid="stVerticalBlockBorderWrapper"] {{
    background:#ffffff !important; border:1px solid #bae6fd !important; border-radius:22px !important;
    padding:1.2rem 1.6rem 1.4rem !important; box-shadow:0 10px 30px rgba(2,132,199,.12); margin-bottom:1rem; }}
.stApp [data-testid="stButton"], .stApp div.stButton {{ width:100% !important; }}
.stApp [data-testid="stButton"] > button {{ width:100% !important; }}
.stApp .form-title {{ text-align:center; font-weight:800; font-size:1.3rem; color:var(--brand-dark) !important; margin-bottom:.6rem; }}
.hero {{ padding:.4rem 1rem .8rem !important; }}
.hero .tooth {{ font-size:2.6rem !important; line-height:1.1; }}
.stApp .hero h1 {{ font-size:2.1rem !important; }}
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- Model (same logic as the notebook)
def decide_treatment(c):
    n = c["missing_teeth"]
    implant_ok = (c["bone"] == "good" and c["gums"] == "healthy"
                  and c["smoker"] == "no" and c["diabetes_controlled"] == "yes")
    if c["age"] < 21:
        implant_ok = False
    if n >= 12:
        if implant_ok and c["budget"] == "high":
            return "implant"
        return "complete_denture"
    if n >= 4:
        if implant_ok and c["budget"] == "high":
            return "implant"
        if (n <= 5 and c["location"] != "posterior"
                and c["adjacent_healthy"] == "yes"
                and c["gums"] == "healthy" and c["budget"] != "low"):
            return "fixed_bridge"
        return "partial_denture"
    if implant_ok and c["budget"] != "low":
        return "implant"
    if c["adjacent_healthy"] == "yes" and c["gums"] == "healthy":
        return "fixed_bridge"
    return "partial_denture"


def generate_case():
    return {
        "missing_teeth": random.choices(
            range(1, 15), weights=[22, 20, 16, 6, 4, 3, 2, 2, 1, 1, 1, 5, 5, 5])[0],
        "location": random.choice(["anterior", "posterior", "both"]),
        "adjacent_healthy": random.choice(["yes", "no"]),
        "bone": random.choices(["good", "poor"], weights=[0.65, 0.35])[0],
        "gums": random.choices(["healthy", "inflamed"], weights=[0.7, 0.3])[0],
        "smoker": random.choices(["yes", "no"], weights=[0.3, 0.7])[0],
        "diabetes_controlled": random.choices(["yes", "no"], weights=[0.8, 0.2])[0],
        "age": random.randint(18, 80),
        "budget": random.choices(["low", "medium", "high"], weights=[0.25, 0.45, 0.30])[0],
    }


@st.cache_resource(show_spinner=True)
def load_model():
    random.seed(42)
    rows = []
    for _ in range(500):
        case = generate_case()
        case["treatment"] = decide_treatment(case)
        if random.random() < 0.05:
            case["treatment"] = random.choice(
                ["implant", "fixed_bridge", "partial_denture", "complete_denture"])
        rows.append(case)
    df = pd.DataFrame(rows)
    X = pd.get_dummies(df.drop("treatment", axis=1), drop_first=True)
    y = df["treatment"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    model = DecisionTreeClassifier(max_depth=7, min_samples_leaf=3, random_state=42)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    return model, X, acc


model, X, accuracy = load_model()

TREATMENTS = {
    "implant": ("🦷", {"ar": "زراعة أسنان (Implant)", "en": "Dental Implant"},
                {"ar": "سن صناعي بجذر يتثبت في العظم، أقرب حاجة للسن الطبيعي وعمرها طويل.",
                 "en": "An artificial tooth root fixed in the jawbone. Closest to a natural tooth and long-lasting."}),
    "fixed_bridge": ("🌉", {"ar": "جسر ثابت (Fixed Bridge)", "en": "Fixed Bridge"},
                     {"ar": "تركيبة ثابتة بتتسند على الأسنان المجاورة للفراغ ومش بتتشال.",
                      "en": "A fixed restoration anchored to the teeth next to the gap. It is not removable."}),
    "partial_denture": ("😁", {"ar": "طقم جزئي (Partial Denture)", "en": "Partial Denture"},
                        {"ar": "تركيبة متحركة بتعوض عدد من الأسنان وبتتشال وتتركب بسهولة.",
                         "en": "A removable appliance that replaces several teeth and is easy to take out and put back."}),
    "complete_denture": ("👄", {"ar": "طقم كامل (Complete Denture)", "en": "Complete Denture"},
                         {"ar": "طقم كامل بيعوض كل الأسنان في الفك.",
                          "en": "A full set that replaces all the teeth in the jaw."}),
}

FEATURE = {
    "missing_teeth": {"ar": "عدد الأسنان المفقودة", "en": "Missing teeth"},
    "adjacent_healthy_yes": {"ar": "سلامة الأسنان المجاورة", "en": "Adjacent teeth"},
    "gums_inflamed": {"ar": "التهاب اللثة", "en": "Gum inflammation"},
    "budget_low": {"ar": "الميزانية", "en": "Budget"},
    "budget_medium": {"ar": "الميزانية", "en": "Budget"},
    "smoker_yes": {"ar": "التدخين", "en": "Smoking"},
    "bone_poor": {"ar": "حالة العظم", "en": "Bone condition"},
    "diabetes_controlled_yes": {"ar": "السكر", "en": "Diabetes"},
    "location_posterior": {"ar": "مكان الفقد", "en": "Location"},
    "location_both": {"ar": "مكان الفقد", "en": "Location"},
    "age": {"ar": "السن", "en": "Age"},
}

# ---------------------------------------------------------------- UI
st.markdown(
    f"""
<div class="hero">
  <div class="tooth">🦷</div>
  <h1>{t("title")}</h1>
  <p>{t("subtitle")}</p>
</div>
""",
    unsafe_allow_html=True,
)

with st.container(border=True):
    st.markdown(f'<div class="form-title">{t("case")}</div>', unsafe_allow_html=True)
    r1a, r1b = st.columns(2)
    missing = r1a.slider(t("missing"), 1, 14, 2, key="missing")
    age = r1b.slider(t("age"), 18, 80, 45, key="age")
    r2a, r2b = st.columns(2)
    location = r2a.selectbox(t("location"), ["anterior", "posterior", "both"],
                             format_func=o, key="location")
    budget = r2b.select_slider(t("budget"), ["low", "medium", "high"], value="medium",
                               format_func=o, key="budget")
    r3a, r3b = st.columns(2)
    adjacent = r3a.radio(t("adjacent"), ["yes", "no"], horizontal=True, format_func=o, key="adjacent")
    bone = r3b.radio(t("bone"), ["good", "poor"], horizontal=True, format_func=o, key="bone")
    r4a, r4b = st.columns(2)
    gums = r4a.radio(t("gums"), ["healthy", "inflamed"], horizontal=True, format_func=o, key="gums")
    smoker = r4b.radio(t("smoker"), ["no", "yes"], horizontal=True, format_func=o, key="smoker")
    r5a, r5b = st.columns(2)
    diabetes = r5a.radio(t("diabetes"), ["yes", "no"], horizontal=True, format_func=o, key="diabetes")
    st.write("")
    go = st.button(t("go"))

if go:
    case = pd.DataFrame([{
        "missing_teeth": missing, "location": location, "adjacent_healthy": adjacent,
        "bone": bone, "gums": gums, "smoker": smoker,
        "diabetes_controlled": diabetes, "age": age, "budget": budget,
    }])
    new_X = pd.get_dummies(case).reindex(columns=X.columns, fill_value=0)
    pred = model.predict(new_X)[0]
    proba = dict(zip(model.classes_, model.predict_proba(new_X)[0]))

    emoji, name, desc = TREATMENTS[pred]
    st.markdown(
        f"""
<div class="card result">
  <div class="emoji">{emoji}</div>
  <span class="badge">{t("suggested")}</span>
  <h2>{name[L]}</h2>
  <p>{desc[L]}</p>
</div>
""",
        unsafe_allow_html=True,
    )

    bars = ""
    for k, p in sorted(proba.items(), key=lambda kv: -kv[1]):
        label = TREATMENTS[k][1][L].split(" (")[0]
        bars += (f'<div class="bar-row"><div class="bar-label">{label}</div>'
                 f'<div class="bar-track"><div class="bar-fill" style="width:{p*100:.0f}%"></div></div>'
                 f'<div class="bar-pct">{p:.0%}</div></div>')
    st.markdown(f'<div class="card"><b>{t("confidence")}</b>{bars}</div>', unsafe_allow_html=True)

    with st.expander(t("factors")):
        imp = pd.Series(model.feature_importances_, index=X.columns)
        imp.index = [FEATURE.get(i, {"ar": i, "en": i})[L] for i in imp.index]
        imp = imp.groupby(level=0).sum().sort_values(ascending=False).head(6)
        st.bar_chart(imp)

st.markdown(f'<div class="note">{t("note").format(a=f"{accuracy:.0%}")}</div>',
            unsafe_allow_html=True)