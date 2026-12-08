import html as html_lib
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# -----------------------------------------------------
# 1. PATHS AND PROJECT IMPORTS
# -----------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
LOG_PATH = ROOT / "logs" / "predictions.csv"
REPORT_DIR = ROOT / "reports"
DATASET_RECORDS = "45,211"
INPUT_FEATURES = "16"

IMPORT_ERROR = None
try:
    from predict import load_model, predict
    from monitor_drift import run_drift_monitoring
except Exception as exc:
    IMPORT_ERROR = f"{type(exc).__name__}: {exc}"
    load_model = predict = run_drift_monitoring = None

st.set_page_config(
    page_title="Bank Marketing Analytics",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------
# 2. HELPERS
# -----------------------------------------------------
def esc(value):
    return html_lib.escape(str(value))


def show(block):
    st.markdown(block, unsafe_allow_html=True)


def note(kind, message):
    icons = {"info": "ℹ️", "success": "✅", "warning": "⚠️", "error": "❌"}
    st.markdown(
        f'<div class="note {kind}">{icons.get(kind, "")} {esc(message)}</div>',
        unsafe_allow_html=True,
    )


def render_table(df, flags=None):
    if df is None or df.empty:
        note("info", "No records are available to display.")
        return
    headers = "".join(f"<th>{esc(col.replace('_', ' ').title())}</th>" for col in df.columns)
    body = []
    for idx, (_, row) in enumerate(df.iterrows()):
        row_class = ' class="drift"' if flags is not None and bool(flags.iloc[idx]) else ""
        cells = "".join(f"<td>{esc(format_value(value))}</td>" for value in row)
        body.append(f"<tr{row_class}>{cells}</tr>")
    show(
        '<div class="tbl-wrap"><table class="tbl"><thead><tr>' + headers +
        '</tr></thead><tbody>' + "".join(body) + '</tbody></table></div>'
    )


def format_value(value):
    if pd.isna(value):
        return "—"
    if isinstance(value, float):
        return f"{value:.2%}" if 0 <= value <= 1 else f"{value:.4g}"
    return value


def safe(render_fn, label):
    try:
        render_fn()
    except Exception as exc:
        note("error", f"{label} failed: {type(exc).__name__}: {exc}")


def read_first_report(names):
    for name in names:
        path = REPORT_DIR / name
        if path.exists():
            try:
                df = pd.read_csv(path)
                if not df.empty:
                    return df, path
            except Exception:
                continue
    return pd.DataFrame(), None


# -----------------------------------------------------
# 3. ORIGINAL DASHBOARD DESIGN
# -----------------------------------------------------
show("""
<style>
#MainMenu, footer {visibility:hidden;}
.stAppDeployButton,[data-testid="stAppDeployButton"]{display:none!important;}
:root,html,body{color-scheme:light!important;}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:#f3f6fb!important;}
[data-testid="stHeader"]{background:transparent!important;}
.block-container{max-width:1250px;padding-top:1.35rem;padding-bottom:2rem;}
[data-testid="stMain"] *{color:#1e293b;}
.main-header{background:linear-gradient(120deg,#102f4c 0%,#176b87 100%);padding:48px 40px 42px;border-radius:0 0 18px 18px;margin-bottom:34px;box-shadow:0 5px 18px rgba(16,42,67,.12);}
.main-header .mh-title{color:#fff!important;font-size:38px;font-weight:750;line-height:1.2;margin:0 0 18px 0;}
.main-header .mh-sub{color:#e2f3fa!important;font-size:17px;line-height:1.65;margin:0;}
.section-title{font-size:25px;font-weight:750;margin:20px 0 18px;padding-left:10px;border-left:5px solid #087e8b;}
[data-testid="stSidebar"]{background:#102f4c!important;min-width:285px;}
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3,[data-testid="stSidebar"] p,[data-testid="stSidebar"] label,[data-testid="stSidebar"] [data-testid="stCaptionContainer"],[data-testid="stSidebar"] [data-testid="stCaptionContainer"] *{color:#fff!important;}
[data-testid="stSidebar"] hr{border-color:rgba(255,255,255,.2);}
.side-stat{background:rgba(255,255,255,.09);border:1px solid rgba(255,255,255,.18);border-radius:10px;padding:10px 14px;margin:9px 0;}
.side-stat .lbl{font-size:12px;color:#b9d1df!important;text-transform:uppercase;letter-spacing:.5px;}
.side-stat .val{font-size:19px;font-weight:700;color:#fff!important;}
[data-testid="stMetric"]{background:#fff;padding:18px 20px;border-radius:14px;border:1px solid #dce5ef;box-shadow:0 2px 7px rgba(16,42,67,.05);}
[data-testid="stMetricLabel"] *{color:#64748b!important;}
[data-testid="stMetricValue"]{overflow:visible!important;}
[data-testid="stMetricValue"] *{color:#102f4c!important;font-size:clamp(1.15rem,1.8vw,1.8rem)!important;line-height:1.2!important;white-space:normal!important;overflow-wrap:anywhere!important;word-break:normal!important;}
[data-testid="stMetric"]{min-height:112px;overflow:visible!important;}
.info-card{background:#fff;padding:22px;border-radius:13px;border:1px solid #dce5ef;margin:8px 0 14px;min-height:125px;}
.info-card .ic-title{font-size:18px;font-weight:700;color:#102f4c!important;margin-bottom:8px;}
.info-card .ic-text{color:#475569!important;line-height:1.6;}
.note{border-radius:10px;padding:12px 16px;margin:10px 0;border:1px solid;font-size:15px;}
.note.info{background:#e7f3fb;border-color:#a8d1ec;color:#0b4a6f!important;}
.note.success{background:#e8f7ee;border-color:#8fd4a8;color:#14532d!important;}
.note.warning{background:#fff4e5;border-color:#f2c37a;color:#7a4a00!important;}
.note.error{background:#fdecea;border-color:#f1a9a0;color:#7a1f16!important;}
.note *{color:inherit!important;}
.tbl-wrap{overflow-x:auto;background:#fff;border:1px solid #dce5ef;border-radius:10px;margin:12px 0 16px;}
table.tbl{width:100%;border-collapse:collapse;font-size:14px;}
table.tbl th{background:#102f4c;color:#fff!important;text-align:left;padding:11px 13px;white-space:nowrap;}
table.tbl td{background:#fff;color:#1e293b!important;padding:9px 13px;border-top:1px solid #e5ebf2;}
table.tbl tr.drift td{background:#fdecea;color:#7a1f16!important;}
.bar-card{background:#fff;border:1px solid #dce5ef;border-radius:12px;padding:18px 20px;margin:12px 0;}
.bar-row{display:flex;align-items:center;gap:12px;margin:11px 0;}
.bar-label{width:180px;font-weight:600;}.bar-track{flex:1;background:#e5ebf2;border-radius:8px;height:20px;overflow:hidden;}.bar-fill{height:100%;border-radius:8px;}.bar-val{width:90px;text-align:right;font-weight:650;}
.result-card{border-radius:14px;padding:22px 25px;margin:12px 0;}
.result-card.yes{background:#e8f7ee;border:1px solid #8fd4a8;}.result-card.no{background:#fff4e5;border:1px solid #f2c37a;}
.rc-title{font-size:25px;font-weight:750;color:#102f4c!important;margin:7px 0;}.rc-text{color:#334155!important;line-height:1.55;}
.tier{display:inline-block;padding:4px 12px;border-radius:20px;color:#fff!important;font-size:13px;font-weight:700;}.tier.high{background:#198754;}.tier.med{background:#c27b00;}.tier.low{background:#c0392b;}
.pbar{background:#dce5ef;border-radius:10px;height:15px;overflow:hidden;margin:7px 0 15px;}.pbar>div{height:100%;background:linear-gradient(90deg,#176b87,#087e8b);}
div.stButton>button,div.stFormSubmitButton>button,div.stDownloadButton>button{width:100%;min-height:43px;border-radius:9px;font-weight:650;background:#fff!important;border:1px solid #b8c7d9!important;color:#102f4c!important;}
div.stButton>button[kind="primary"],div.stFormSubmitButton>button[kind="primary"]{background:#087e8b!important;color:#fff!important;border:0!important;}
[data-testid="stForm"]{background:#fff;padding:20px;border:1px solid #dce5ef;border-radius:13px;}
[data-testid="stExpander"]{background:#fff;border:1px solid #dce5ef;border-radius:10px;}
[data-testid="stMain"] input,[data-testid="stMain"] textarea{background:#fff!important;color:#1e293b!important;}
[data-testid="stMain"] [data-baseweb="select"] *{background:#fff!important;color:#1e293b!important;}
</style>
""")

# -----------------------------------------------------
# 4. MODEL STATUS AND SIDEBAR
# -----------------------------------------------------
@st.cache_resource
def get_model():
    if load_model is None:
        raise RuntimeError(IMPORT_ERROR or "Prediction module is unavailable")
    return load_model()

model_status = False
model_error = IMPORT_ERROR
try:
    get_model()
    model_status = True
except Exception as exc:
    model_error = f"{type(exc).__name__}: {exc}"

with st.sidebar:
    st.title("🏦 Bank Analytics")
    st.caption("Campaign Intelligence Platform")
    st.divider()
    st.subheader("System Status")
    if model_status:
        show('<div style="background:#1f9d63;color:white;padding:10px 13px;border-radius:9px;font-weight:650">● Prediction Model Active</div>')
    else:
        show('<div style="background:#c0392b;color:white;padding:10px 13px;border-radius:9px;font-weight:650">● Prediction Model Unavailable</div>')
        st.caption(model_error or "Check model files and imports.")
    st.divider()
    st.subheader("Project Information")
    show('<div class="side-stat"><div class="lbl">Project</div><div class="val">Bank Marketing Campaign Prediction</div></div><div class="side-stat"><div class="lbl">ML Task</div><div class="val">Binary Classification</div></div><div class="side-stat"><div class="lbl">Target</div><div class="val">Term Deposit (Yes / No)</div></div>')
    st.divider()
    st.subheader("Dataset Overview")
    show(f'<div class="side-stat"><div class="lbl">Total Records</div><div class="val">{DATASET_RECORDS}</div></div><div class="side-stat"><div class="lbl">Input Features</div><div class="val">{INPUT_FEATURES}</div></div>')
    st.divider()
    st.subheader("Modules")
    st.caption("• Customer prediction\n\n• Prediction history\n\n• Drift monitoring\n\n• Model comparison")
    st.divider()
    st.caption("Machine Learning | Streamlit | Docker | MLOps")

# -----------------------------------------------------
# 5. ORIGINAL HEADER — subtitle is plain HTML text
# -----------------------------------------------------
show("""
<div class="main-header">
  <div class="mh-title">🏦 Bank Marketing Campaign MLOps Platform</div>
  <p class="mh-sub">End-to-end machine learning, live customer prediction, model evaluation and data drift monitoring.</p>
</div>
""")

# -----------------------------------------------------
# 6. TAB CONTENT
# -----------------------------------------------------
def render_overview():
    show('<div class="section-title">MLOps Platform Overview</div>')
    st.write("An end-to-end machine learning application for predicting bank term-deposit subscriptions, evaluating models and monitoring prediction data.")

    # Read actual evaluation outputs when available; never invent model metrics.
    evaluation, evaluation_path = read_first_report([
        "model_evaluation.csv", "evaluation_details.csv", "model_metrics.csv"
    ])
    model_count = len(evaluation) if not evaluation.empty else None
    best_model = "Not available"
    best_accuracy = None
    if not evaluation.empty:
        model_col = next((c for c in evaluation.columns if c.lower() == "model"), None)
        accuracy_col = next((c for c in evaluation.columns if c.lower() == "test_accuracy"), None)
        if model_col and accuracy_col:
            scores = pd.to_numeric(evaluation[accuracy_col], errors="coerce")
            if scores.notna().any():
                best_idx = scores.idxmax()
                best_model = str(evaluation.loc[best_idx, model_col])
                best_accuracy = float(scores.loc[best_idx])

    prediction_count = 0
    if LOG_PATH.exists():
        try:
            prediction_count = len(pd.read_csv(LOG_PATH))
        except Exception:
            prediction_count = 0

    st.divider()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dataset Records", DATASET_RECORDS)
    c2.metric("Input Features", INPUT_FEATURES)
    c3.metric("Models Evaluated", str(model_count) if model_count is not None else "Report pending")
    c4.metric("Prediction Model", "Active" if model_status else "Unavailable")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Best Model", best_model)
    c6.metric("Best Test Accuracy", f"{best_accuracy:.2%}" if best_accuracy is not None else "Not available")
    c7.metric("Predictions Logged", f"{prediction_count:,}")
    c8.metric("Deployment", "Streamlit App")

    st.divider()
    st.subheader("Machine Learning Lifecycle")
    stages = [
        ("01 · Data", "Bank Marketing dataset"),
        ("02 · Preprocessing", "Cleaning and feature engineering"),
        ("03 · Training", "Classification model experiments"),
        ("04 · Evaluation", "Metrics and model comparison"),
        ("05 · Deployment", "Streamlit application and Docker"),
        ("06 · Monitoring", "Prediction history and drift checks"),
    ]
    cols = st.columns(3)
    for i, (title, detail) in enumerate(stages):
        with cols[i % 3]:
            show(f'<div class="info-card"><div class="ic-title">{esc(title)}</div><div class="ic-text">{esc(detail)}</div></div>')

    st.divider()
    left, right = st.columns(2)
    with left:
        st.subheader("About this project")
        st.write("The model analyses customer profile, financial information and campaign interaction details to estimate the likelihood of term-deposit subscription.")
        st.write("**Target:** `y` — yes / no")
        st.write("**Task:** Binary classification")
        st.write("**Dataset:** 45,211 records with 16 input features")
    with right:
        st.subheader("MLOps Components")
        st.markdown("**Experimentation & Evaluation** — compare trained classification algorithms.")
        st.markdown("**Pipeline Management** — DVC pipeline configuration and parameters.")
        st.markdown("**Model Serving** — load the saved model for Streamlit predictions.")
        st.markdown("**Monitoring** — record predictions and run data drift analysis.")

    st.divider()
    st.subheader("Project Assets")
    asset_cols = st.columns(4)
    assets = [
        ("DVC Pipeline", ROOT / "dvc.yaml"),
        ("Pipeline Parameters", ROOT / "params.yaml"),
        ("Dockerfile", ROOT / "Dockerfile"),
        ("Evaluation Report", evaluation_path),
    ]
    for col, (label, path) in zip(asset_cols, assets):
        available = bool(path and Path(path).exists())
        col.metric(label, "Available" if available else "Not found")

    if model_status:
        note("success", "Prediction model loaded successfully and is ready to serve customer predictions.")
    else:
        note("error", "Prediction model could not be loaded. See the sidebar for details.")
    if evaluation.empty:
        note("info", "Model evaluation report was not found. Model-count and best-model metrics will appear when the report is available.")


JOBS = ["admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired", "self-employed", "services", "student", "technician", "unemployed", "unknown"]
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
DEFAULTS = {"age":40,"job":"management","marital":"married","education":"tertiary","default":"no","balance":1000,"housing":"yes","loan":"no","contact":"cellular","day":15,"month":"may","duration":200,"campaign":2,"pdays":-1,"previous":0,"poutcome":"unknown"}
LIKELY = {"age":58,"job":"retired","marital":"married","education":"tertiary","default":"no","balance":9500,"housing":"no","loan":"no","contact":"cellular","day":10,"month":"mar","duration":640,"campaign":1,"pdays":90,"previous":2,"poutcome":"success"}
UNLIKELY = {"age":31,"job":"blue-collar","marital":"single","education":"secondary","default":"yes","balance":-200,"housing":"yes","loan":"yes","contact":"unknown","day":20,"month":"may","duration":60,"campaign":6,"pdays":-1,"previous":0,"poutcome":"unknown"}
for key, value in DEFAULTS.items():
    st.session_state.setdefault(f"f_{key}", value)


def apply_values(values):
    for key, value in values.items():
        st.session_state[f"f_{key}"] = value


def tier_of(probability):
    if probability >= 0.60:
        return "high", "High Potential", "Prioritise this customer for a follow-up call."
    if probability >= 0.30:
        return "med", "Medium Potential", "Consider a targeted offer or a later follow-up."
    return "low", "Low Potential", "Focus campaign resources on higher-potential customers."


def render_prediction():
    show('<div class="section-title">Customer Subscription Prediction</div>')
    if not model_status:
        note("error", "The prediction model is unavailable.")
        return
    st.write("Enter customer details, or load a sample customer to try the model quickly.")
    b1, b2, b3, _ = st.columns([1, 1, 1, 2])
    b1.button("🟢 Likely subscriber", on_click=apply_values, args=(LIKELY,))
    b2.button("🔴 Unlikely subscriber", on_click=apply_values, args=(UNLIKELY,))
    b3.button("↺ Reset form", on_click=apply_values, args=(DEFAULTS,))
    with st.form("customer_prediction_form"):
        st.subheader("👤 Personal Information")
        c1,c2,c3 = st.columns(3)
        with c1:
            age=st.number_input("Customer Age",18,100,step=1,key="f_age")
            job=st.selectbox("Occupation",JOBS,key="f_job")
        with c2:
            marital=st.selectbox("Marital Status",["married","single","divorced"],key="f_marital")
            education=st.selectbox("Education Level",["primary","secondary","tertiary","unknown"],key="f_education")
        with c3:
            default=st.selectbox("Credit in Default?",["no","yes"],key="f_default")
            balance=st.number_input("Average Yearly Balance",-10000,120000,step=100,key="f_balance")
        st.divider(); st.subheader("💳 Financial Information")
        c1,c2=st.columns(2)
        with c1: housing=st.selectbox("Housing Loan",["yes","no"],key="f_housing")
        with c2: loan=st.selectbox("Personal Loan",["no","yes"],key="f_loan")
        st.divider(); st.subheader("📞 Campaign Information")
        c1,c2,c3=st.columns(3)
        with c1:
            contact=st.selectbox("Contact Type",["cellular","telephone","unknown"],key="f_contact")
            day=st.number_input("Last Contact Day",1,31,step=1,key="f_day")
            month=st.selectbox("Last Contact Month",MONTHS,key="f_month")
        with c2:
            duration=st.number_input("Call Duration (Seconds)",0,5000,step=10,key="f_duration")
            campaign=st.number_input("Contacts in Current Campaign",1,70,step=1,key="f_campaign")
        with c3:
            pdays=st.number_input("Days Since Previous Contact",-1,900,step=1,key="f_pdays",help="-1 means never contacted before.")
            previous=st.number_input("Previous Contacts",0,300,step=1,key="f_previous")
            poutcome=st.selectbox("Previous Campaign Outcome",["unknown","failure","other","success"],key="f_poutcome")
        submit=st.form_submit_button("🚀 Predict Subscription",type="primary")
    if not submit: return
    customer={"age":age,"job":job,"marital":marital,"education":education,"default":default,"balance":balance,"housing":housing,"loan":loan,"contact":contact,"day":day,"month":month,"duration":duration,"campaign":campaign,"pdays":pdays,"previous":previous,"poutcome":poutcome}
    try:
        with st.spinner("Analyzing customer information..."):
            label, probability = predict(customer)
        label=str(label).strip().lower(); probability=float(probability)
        if label not in ("yes","no") or not 0 <= probability <= 1:
            raise ValueError("The prediction returned an unexpected label or probability.")
    except Exception as exc:
        note("error",f"Prediction failed: {exc}"); return
    tier_class,tier_text,advice=tier_of(probability)
    st.divider(); show('<div class="section-title">Prediction Result</div>')
    r1,r2=st.columns([3,2])
    with r1:
        if label=="yes":
            show(f'<div class="result-card yes"><span class="tier {tier_class}">{tier_text}</span><div class="rc-title">✅ Likely to Subscribe</div><div class="rc-text">The model predicts this customer is likely to subscribe to a term deposit. {esc(advice)}</div></div>')
        else:
            show(f'<div class="result-card no"><span class="tier {tier_class}">{tier_text}</span><div class="rc-title">⚠️ Unlikely to Subscribe</div><div class="rc-text">The model predicts this customer is unlikely to subscribe. {esc(advice)}</div></div>')
    with r2:
        x,y=st.columns(2); x.metric("Subscribe",f"{probability:.1%}"); y.metric("Not Subscribe",f"{1-probability:.1%}")
    show(f'<b>Subscription Probability</b><div class="pbar"><div style="width:{probability*100:.1f}%"></div></div>')
    with st.expander("📄 View submitted customer details"):
        render_table(pd.DataFrame({"Field":list(customer),"Value":list(customer.values())}))
    st.caption("Call duration is only known after a call ends and strongly influences this model. Treat results as decision support, not a guarantee.")


def render_history():
    show('<div class="section-title">Prediction History</div>')
    if not LOG_PATH.exists():
        note("info","No prediction history is available yet. Make a customer prediction first."); return
    try: history=pd.read_csv(LOG_PATH)
    except Exception as exc:
        note("error",f"Could not read prediction history: {exc}"); return
    if history.empty:
        note("info","The prediction history file is currently empty."); return
    st.write("Review customer predictions recorded by the application.")
    labels=history.get("prediction",pd.Series(dtype=str)).astype(str).str.lower()
    yes_count=int((labels=="yes").sum()); no_count=int((labels=="no").sum())
    c1,c2,c3=st.columns(3); c1.metric("Total Predictions",len(history)); c2.metric("Likely to Subscribe",yes_count); c3.metric("Unlikely to Subscribe",no_count)
    if "prediction" in history.columns:
        st.subheader("Prediction Distribution")
        total=yes_count+no_count or 1
        for title,count,color in [("Likely to Subscribe",yes_count,"#198754"),("Unlikely to Subscribe",no_count,"#c27b00")]:
            pct=count/total*100
            show(f'<div style="margin:9px 0"><b>{title}</b> — {count} ({pct:.1f}%)<div style="height:13px;background:#e5ebf2;border-radius:8px"><div style="height:13px;width:{pct:.1f}%;background:{color};border-radius:8px"></div></div></div>')
    st.subheader("Recent Predictions"); render_table(history.tail(20).iloc[::-1].reset_index(drop=True))
    st.download_button("⬇️ Download Prediction History",history.to_csv(index=False).encode("utf-8"),"bank_prediction_history.csv","text/csv")


def render_monitoring():
    show('<div class="section-title">Data Drift Monitoring</div>')
    st.write("Compare customer data recorded during predictions with the original Bank Marketing dataset.")
    note("info","The monitoring module uses statistical tests to identify changes in numerical customer features.")
    if not st.button("🔍 Run Data Drift Analysis",type="primary"): return
    if run_drift_monitoring is None:
        note("error",f"Drift module could not be loaded: {IMPORT_ERROR}"); return
    try:
        with st.spinner("Analyzing customer data for drift..."):
            results, report_path=run_drift_monitoring()
    except Exception as exc:
        note("warning" if isinstance(exc,ValueError) else "error",str(exc)); return
    results=results if isinstance(results,pd.DataFrame) else pd.DataFrame(results)
    if results.empty:
        note("warning","No numerical features were available for analysis."); return
    if "drift_detected" not in results.columns:
        note("error","Drift results do not contain the drift_detected column."); return
    flags=results["drift_detected"].fillna(False).astype(bool).reset_index(drop=True)
    results=results.reset_index(drop=True); drift_count=int(flags.sum()); total=len(results)
    c1,c2,c3=st.columns(3); c1.metric("Features Checked",total); c2.metric("Features With Drift",drift_count); c3.metric("Drift Percentage",f"{drift_count/total*100:.1f}%")
    st.subheader("Feature-Level Drift Results"); render_table(results,flags)
    note("warning" if drift_count else "success","Data drift detected in one or more features." if drift_count else "No statistically significant drift detected.")
    if report_path and Path(report_path).exists():
        report=Path(report_path); st.download_button("⬇️ Download Drift Report",report.read_bytes(),"drift_report.json","application/json")


def render_model_comparison():
    show('<div class="section-title">Model Comparison & Evaluation</div>')
    st.write("Compare the machine-learning models evaluated by the project pipeline. Metrics below are read directly from the generated report files.")
    evaluation, eval_path=read_first_report(["model_evaluation.csv","evaluation_details.csv","model_metrics.csv"])
    experiments, exp_path=read_first_report(["model_comparison.csv","experiments.csv"])
    if not evaluation.empty:
        st.subheader("Training, Validation and Test Accuracy")
        accuracy_cols=[c for c in evaluation.columns if c.lower() in {"training_accuracy","train_accuracy","validation_accuracy","val_accuracy","test_accuracy"}]
        if accuracy_cols:
            display_cols=[c for c in ["model"]+accuracy_cols if c in evaluation.columns]
            display=evaluation[display_cols].copy()
            for col in accuracy_cols:
                display[col]=pd.to_numeric(display[col],errors="coerce").map(lambda v:f"{v:.2%}" if pd.notna(v) and 0<=v<=1 else (f"{v:.4g}" if pd.notna(v) else "—"))
            render_table(display)
            test_col=next((c for c in evaluation.columns if c.lower()=="test_accuracy"),None)
            model_col=next((c for c in evaluation.columns if c.lower()=="model"),None)
            if test_col and model_col:
                vals=pd.to_numeric(evaluation[test_col],errors="coerce")
                if vals.notna().any():
                    best_idx=vals.idxmax(); a,b=st.columns(2); a.metric("Best Test Accuracy",f"{vals.loc[best_idx]:.2%}"); b.metric("Best Performing Model",str(evaluation.loc[best_idx,model_col]))
        else:
            note("warning",f"{eval_path.name} exists, but expected accuracy columns were not found.")
            render_table(evaluation)
        st.caption(f"Source: reports/{eval_path.name}")
    else:
        note("warning","Training/validation/test evaluation report was not found. Run the ML pipeline to generate reports/model_evaluation.csv.")
    if not experiments.empty:
        st.subheader("Sprint Model Metrics")
        render_table(experiments)
        st.caption(f"Source: reports/{exp_path.name}")
    else:
        note("info","No separate Sprint comparison report was found. The evaluation report above can still be used on its own.")
    st.caption("Accuracy values are displayed from saved report data; this page does not calculate or fabricate model scores.")

# -----------------------------------------------------
# 7. NAVIGATION TABS
# -----------------------------------------------------
overview_tab, prediction_tab, history_tab, monitoring_tab, comparison_tab = st.tabs([
    "🏠 Overview", "🎯 Customer Prediction", "📋 Prediction History", "📊 Drift Monitoring", "⚖️ Model Comparison"
])
with overview_tab: safe(render_overview,"Overview")
with prediction_tab: safe(render_prediction,"Customer Prediction")
with history_tab: safe(render_history,"Prediction History")
with monitoring_tab: safe(render_monitoring,"Drift Monitoring")
with comparison_tab: safe(render_model_comparison,"Model Comparison")

st.divider()
show('<div style="text-align:center;padding:12px;font-size:14px"><b>Bank Marketing Campaign Prediction</b><br>Machine Learning | Streamlit | Docker | MLOps</div>')
