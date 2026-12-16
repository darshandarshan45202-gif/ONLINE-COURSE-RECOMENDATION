"""
Online Course Recommendation - Streamlit app
Model : SGDClassifier (from the modelling notebook), wrapped in the same
        preprocessing pipeline (median/scale numerics, one-hot categoricals).
Target: recommended = 1 if rating >= 4.0 else 0   (as in the notebook)

Run:  streamlit run app.py
"""
import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="Course Recommender", page_icon="🎓", layout="wide")

DATA_FILE = Path(__file__).parent / "online_course_recommendation_v2.xlsx"

NUM = [
    "course_duration_hours",
    "enrollment_numbers",
    "course_price",
    "feedback_score",
    "time_spent_hours",
    "previous_courses_taken",
]
CAT = [
    "course_name",
    "instructor",
    "certification_offered",
    "difficulty_level",
    "study_material_available",
]
FEATURES = NUM + CAT
THRESHOLD = 4.0  # rating >= 4.0  -> recommended


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Loading and cleaning dataset...")
def load_data(file_bytes: bytes | None) -> pd.DataFrame:
    """Same cleaning as the notebook: drop duplicates, IQR outlier capping, target."""
    src = io.BytesIO(file_bytes) if file_bytes else DATA_FILE
    df = pd.read_excel(src)
    df = df.drop_duplicates().reset_index(drop=True)

    for col in df.select_dtypes(include="number").columns:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        df[col] = df[col].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)

    df["recommended"] = (df["rating"] >= THRESHOLD).astype(int)
    return df


@st.cache_data
def build_catalog(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (course, instructor, level, cert, material) with typical numbers."""
    cat = df.groupby(CAT, as_index=False).agg(
        course_duration_hours=("course_duration_hours", "median"),
        enrollment_numbers=("enrollment_numbers", "median"),
        course_price=("course_price", "median"),
        feedback_score=("feedback_score", "median"),
        n=("course_name", "size"),
    )
    return cat[cat["n"] >= 5].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def make_pipeline(loss: str, penalty: str, alpha: float, max_iter: int) -> Pipeline:
    pre = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUM,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CAT,
            ),
        ]
    )
    sgd = SGDClassifier(
        loss=loss, penalty=penalty, alpha=alpha, max_iter=max_iter, random_state=42
    )
    return Pipeline([("preprocessing", pre), ("model", sgd)])


@st.cache_resource(show_spinner="Training SGD model...")
def train_model(_df: pd.DataFrame, data_key: str, loss, penalty, alpha, max_iter):
    X, y = _df[FEATURES], _df["recommended"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    pipe = make_pipeline(loss, penalty, alpha, max_iter).fit(X_train, y_train)

    pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)

    names = [n.split("__", 1)[1] for n in pipe[:-1].get_feature_names_out()]
    coefs = pd.DataFrame({"feature": names, "coef": pipe[-1].coef_[0]})

    return {
        "pipe": pipe,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "metrics": {
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1": f1_score(y_test, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, proba),
        },
        "baseline": max(y_test.mean(), 1 - y_test.mean()),
        "cm": confusion_matrix(y_test, pred),
        "roc": (fpr, tpr),
        "coefs": coefs,
    }


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
st.sidebar.title("🎓 Course Recommender")

uploaded = st.sidebar.file_uploader(
    "Dataset (.xlsx) - optional", type=["xlsx"],
    help="Leave empty to use online_course_recommendation_v2.xlsx next to app.py",
)
file_bytes = uploaded.getvalue() if uploaded else None

if file_bytes is None and not DATA_FILE.exists():
    st.error(
        f"Dataset not found. Put `{DATA_FILE.name}` next to `app.py` "
        "or upload it in the sidebar."
    )
    st.stop()

try:
    df = load_data(file_bytes)
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not read the dataset: {exc}")
    st.stop()

missing = [c for c in FEATURES + ["rating"] if c not in df.columns]
if missing:
    st.error(f"Dataset is missing required columns: {missing}")
    st.stop()

with st.sidebar.expander("SGD settings", expanded=False):
    loss = st.selectbox("loss", ["log_loss", "modified_huber"], help="Both give probabilities.")
    penalty = st.selectbox("penalty", ["l2", "l1", "elasticnet"])
    alpha = st.select_slider("alpha", [1e-6, 1e-5, 1e-4, 1e-3, 1e-2], value=1e-4,
                             format_func=lambda v: f"{v:g}")
    max_iter = st.slider("max_iter", 100, 3000, 1000, 100)

data_key = f"{uploaded.name if uploaded else DATA_FILE.name}-{len(df)}"
model = train_model(df, data_key, loss, penalty, alpha, max_iter)
pipe = model["pipe"]

st.sidebar.divider()
st.sidebar.metric("Rows", f"{len(df):,}")
st.sidebar.metric("Test accuracy", f"{model['metrics']['Accuracy']:.1%}")
st.sidebar.caption(f"Majority-class baseline: {model['baseline']:.1%}")

st.title("Online Course Recommendation")
st.caption("SGD classifier trained on your course dataset - predicts whether a course "
           f"will be rated {THRESHOLD:g}+ (recommended).")

tab_pred, tab_rec, tab_batch, tab_model, tab_data = st.tabs(
    ["🔮 Predict", "⭐ Recommend courses", "📂 Batch", "📊 Model", "🗂 Data"]
)

# --------------------------------------------------------------------------- #
# Predict
# --------------------------------------------------------------------------- #
with tab_pred:
    st.subheader("Will this course be recommended?")
    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)
        course = c1.selectbox("Course", sorted(df["course_name"].unique()))
        instructor = c2.selectbox("Instructor", sorted(df["instructor"].unique()))
        level = c3.selectbox("Difficulty", ["Beginner", "Intermediate", "Advanced"])

        c1, c2, c3 = st.columns(3)
        duration = c1.number_input("Duration (hours)", 1.0, 100.0,
                                   float(df["course_duration_hours"].median()))
        price = c2.number_input("Price", 0.0, 500.0, float(df["course_price"].median()))
        enroll = c3.number_input("Enrollments", 0, 50000,
                                 int(df["enrollment_numbers"].median()), step=100)

        c1, c2, c3 = st.columns(3)
        feedback = c1.slider("Feedback score", 0.0, 1.0,
                             float(round(df["feedback_score"].median(), 2)), 0.01)
        spent = c2.number_input("Time spent by learner (hours)", 0.0, 100.0,
                                float(df["time_spent_hours"].median()))
        prev = c3.number_input("Previous courses taken", 0, 30,
                               int(df["previous_courses_taken"].median()))

        c1, c2 = st.columns(2)
        cert = c1.radio("Certification offered", ["Yes", "No"], horizontal=True)
        material = c2.radio("Study material available", ["Yes", "No"], horizontal=True)
        go_btn = st.form_submit_button("Predict", type="primary")

    if go_btn:
        row = pd.DataFrame([{
            "course_duration_hours": duration, "enrollment_numbers": enroll,
            "course_price": price, "feedback_score": feedback,
            "time_spent_hours": spent, "previous_courses_taken": prev,
            "course_name": course, "instructor": instructor,
            "certification_offered": cert, "difficulty_level": level,
            "study_material_available": material,
        }])[FEATURES]
        p = float(pipe.predict_proba(row)[0, 1])

        left, right = st.columns([1, 1])
        with left:
            if p >= 0.5:
                st.success(f"✅ Recommended  ({p:.1%} probability of rating ≥ {THRESHOLD:g})")
            else:
                st.warning(f"❌ Not recommended  ({p:.1%} probability of rating ≥ {THRESHOLD:g})")
        with right:
            fig = go.Figure(go.Indicator(
                mode="gauge+number", value=p * 100,
                number={"suffix": "%"},
                gauge={"axis": {"range": [0, 100]},
                       "bar": {"color": "#4f46e5"},
                       "threshold": {"line": {"color": "red", "width": 3}, "value": 50}},
            ))
            fig.update_layout(height=230, margin=dict(l=20, r=20, t=20, b=10))
            st.plotly_chart(fig, width="stretch")

# --------------------------------------------------------------------------- #
# Recommend
# --------------------------------------------------------------------------- #
with tab_rec:
    st.subheader("Rank courses for a learner")
    catalog = build_catalog(df)

    c1, c2, c3 = st.columns(3)
    levels = c1.multiselect("Difficulty", ["Beginner", "Intermediate", "Advanced"],
                            default=["Beginner", "Intermediate", "Advanced"])
    budget = c2.slider("Max price", 0, 500, 500, 10)
    top_n = c3.slider("How many results", 3, 20, 10)

    c1, c2, c3, c4 = st.columns(4)
    r_prev = c1.number_input("Learner's previous courses", 0, 30,
                             int(df["previous_courses_taken"].median()), key="r_prev")
    r_spent = c2.number_input("Planned study hours", 0.0, 100.0,
                              float(df["time_spent_hours"].median()), key="r_spent")
    need_cert = c3.checkbox("Certification only")
    need_mat = c4.checkbox("Study material only")
    one_per_course = st.checkbox("Best option per course", value=True)

    pool = catalog[catalog["difficulty_level"].isin(levels) & (catalog["course_price"] <= budget)]
    if need_cert:
        pool = pool[pool["certification_offered"] == "Yes"]
    if need_mat:
        pool = pool[pool["study_material_available"] == "Yes"]

    if pool.empty:
        st.info("No courses match these filters - relax a filter.")
    else:
        pool = pool.copy()
        pool["time_spent_hours"] = r_spent
        pool["previous_courses_taken"] = r_prev
        pool["match_score"] = pipe.predict_proba(pool[FEATURES])[:, 1]
        pool = pool.sort_values("match_score", ascending=False)
        if one_per_course:
            pool = pool.drop_duplicates("course_name")
        out = pool.head(top_n)[[
            "course_name", "instructor", "difficulty_level", "course_price",
            "course_duration_hours", "certification_offered",
            "study_material_available", "match_score",
        ]].reset_index(drop=True)
        out.index += 1
        st.dataframe(
            out, width="stretch",
            column_config={
                "match_score": st.column_config.ProgressColumn(
                    "Match score", min_value=0.0, max_value=1.0, format="%.2f"),
                "course_price": st.column_config.NumberColumn("Price", format="%.0f"),
                "course_duration_hours": st.column_config.NumberColumn("Hours", format="%.0f"),
            },
        )
        st.caption("Course attributes are the typical (median) values seen in the dataset "
                   "for each course/instructor/level combination.")

# --------------------------------------------------------------------------- #
# Batch
# --------------------------------------------------------------------------- #
with tab_batch:
    st.subheader("Score many courses at once")
    st.write("Upload a CSV or Excel file with these columns:")
    st.code(", ".join(FEATURES))

    sample = df[FEATURES].head(20)
    st.download_button("Download sample input (CSV)", sample.to_csv(index=False).encode(),
                       "sample_input.csv", "text/csv")

    up = st.file_uploader("Your file", type=["csv", "xlsx"], key="batch_up")
    if up is not None:
        try:
            new = pd.read_csv(up) if up.name.lower().endswith(".csv") else pd.read_excel(up)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not read file: {exc}")
            new = None
        if new is not None:
            miss = [c for c in FEATURES if c not in new.columns]
            if miss:
                st.error(f"Missing columns: {miss}")
            else:
                res = new.copy()
                res["recommend_probability"] = pipe.predict_proba(new[FEATURES])[:, 1]
                res["recommended"] = np.where(res["recommend_probability"] >= 0.5, "Yes", "No")
                st.dataframe(res, width="stretch")
                st.download_button("Download predictions (CSV)",
                                   res.to_csv(index=False).encode(),
                                   "predictions.csv", "text/csv", type="primary")

# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
with tab_model:
    st.subheader("SGD model performance")
    st.caption(f"Train {model['n_train']:,} rows / test {model['n_test']:,} rows "
               "(80/20 stratified split, random_state=42)")

    cols = st.columns(5)
    for col, (name, val) in zip(cols, model["metrics"].items()):
        col.metric(name, f"{val:.3f}")

    acc, base = model["metrics"]["Accuracy"], model["baseline"]
    if acc <= base + 0.01:
        st.warning(
            f"Accuracy ({acc:.1%}) is about the same as always predicting the majority "
            f"class ({base:.1%}), and ROC-AUC is near 0.5. In this dataset the available "
            "features barely separate rating >= 4 from rating < 4, so predictions are "
            "close to a coin flip. Treat the scores as indicative only."
        )

    c1, c2 = st.columns(2)
    with c1:
        cm = model["cm"]
        fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                        x=["Not rec.", "Rec."], y=["Not rec.", "Rec."],
                        labels=dict(x="Predicted", y="Actual", color="Count"),
                        title="Confusion matrix")
        fig.update_layout(height=380)
        st.plotly_chart(fig, width="stretch")
    with c2:
        fpr, tpr = model["roc"]
        fig = go.Figure()
        fig.add_scatter(x=fpr, y=tpr, mode="lines", name="SGD")
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance",
                        line=dict(dash="dash"))
        fig.update_layout(title="ROC curve", xaxis_title="False positive rate",
                          yaxis_title="True positive rate", height=380)
        st.plotly_chart(fig, width="stretch")

    coefs = model["coefs"].reindex(model["coefs"]["coef"].abs().sort_values(ascending=False).index).head(15)
    fig = px.bar(coefs.iloc[::-1], x="coef", y="feature", orientation="h",
                 title="Largest SGD coefficients")
    fig.update_layout(height=450)
    st.plotly_chart(fig, width="stretch")

# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
with tab_data:
    st.subheader("Dataset")
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Columns", df.shape[1])
    c3.metric("Recommended share", f"{df['recommended'].mean():.1%}")

    st.dataframe(df.head(100), width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        col = st.selectbox("Distribution of", NUM + ["rating"])
        st.plotly_chart(px.histogram(df, x=col, nbins=40), width="stretch")
    with c2:
        avg = (df.groupby("course_name")["rating"].mean().sort_values()
               .rename("avg rating").reset_index())
        st.plotly_chart(
            px.bar(avg, x="avg rating", y="course_name", orientation="h",
                   title="Average rating by course"),
            width="stretch",
        )
