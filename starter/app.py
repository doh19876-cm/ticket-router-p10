"""Streamlit application — Project 10 (IT Helpdesk Ticket Router)."""

from __future__ import annotations
import matplotlib.pyplot as plt
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import learning_curve
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    log_loss,
    precision_recall_fscore_support,
)

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from starter import student_core  # noqa: E402
from starter.tokenizer import tokenize  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data"
LABELS = list(student_core.LABELS)

st.set_page_config(
    page_title="IT Helpdesk Ticket Router",
    page_icon="🎫",
    layout="wide",
)

st.title("🎫 IT Helpdesk Ticket Router")
st.caption(
    "Automated Supervised NLP Triage System — Routing incident reports into "
    "`Account`, `Network`, `Hardware`, `Software`, `Security`, and `Other`."
)


@st.cache_data
def load_split(name: str) -> pd.DataFrame:
    path = DATA_DIR / f"{name}.csv"
    if not path.exists():
        return pd.DataFrame(columns=["ticket_id", "text", "label"])
    return pd.read_csv(path)


@st.cache_resource
def get_trained_models(train_texts: tuple, train_labels: tuple):
    texts_list = list(train_texts)
    labels_list = list(train_labels)
    primary_model = student_core.train_model(
        texts_list, labels_list, pipeline_type="tfidf_svm"
    )
    baseline_model = student_core.train_model(
        texts_list, labels_list, pipeline_type="bow_nb"
    )
    return primary_model, baseline_model


train_df = load_split("train")
val_df = load_split("validation")
test_df = load_split("test")
hard_df = load_split("hard_cases")

if train_df.empty:
    st.error(
        "No training data found! Run `python3.11 scripts/generate_tickets.py --seed 42` first."
    )
    st.stop()

primary_model, baseline_model = get_trained_models(
    tuple(train_df["text"]), tuple(train_df["label"])
)

with st.sidebar:
    st.header("⚙️ Router Configuration")
    active_model_name = st.radio(
        "Active Classifier Pipeline",
        [
            "Hybrid TF-IDF + Calibrated Linear SVM (Primary)",
            "Bag-of-Words + Multinomial NB (Baseline)",
        ],
    )
    active_model = (
        primary_model
        if "Hybrid" in active_model_name
        else baseline_model
    )

    margin_threshold = st.slider(
        "Ambiguity Margin Threshold (Top-1 − Top-2)",
        min_value=0.05,
        max_value=0.40,
        value=0.20,
        step=0.05,
        help="Triggers a secondary human-triage alert when top two classes are within this probability margin.",
    )

    st.divider()
    st.header("📂 Dataset Explorer")
    split_name = st.selectbox(
        "Inspect Split", ["train", "validation", "test", "hard_cases","extra_test_heldout"], index=2
    )

tab_router, tab_browser, tab_eval = st.tabs([
    "🎯 Live Ticket Triage & Stress Demo",
    "🔍 Test & Hard-Cases Browser",
    "📊 Controlled Experiment & Evaluation Dashboard",
])

with tab_router:
    st.subheader("Stress & Edge Scenario Presets (1-Click Live Demo)")
    preset_col1, preset_col2, preset_col3, preset_col4 = st.columns(4)

    if "demo_ticket" not in st.session_state:
        st.session_state.demo_ticket = (
            "I cannot log into my account and the password reset email never arrives."
        )

    with preset_col1:
        if st.button("✅ 1. Clear Unambiguous", use_container_width=True):
            st.session_state.demo_ticket = (
                "Hi support team, I need to reset my password but the reset link never arrives. "
                "Please help as soon as possible."
            )
    with preset_col2:
        if st.button("⚠️ 2. Ambiguous Multi-Class", use_container_width=True):
            st.session_state.demo_ticket = (
                "Dear helpdesk, My account got locked after too many failed login attempts. "
                "It might also be related to i cannot connect to the vpn from home today."
            )
    with preset_col3:
        if st.button("🔤 3. Typo-Corrupted", use_container_width=True):
            st.session_state.demo_ticket = (
                "Hi support team, I cannot log into my acconut even though I am sure "
                "the passowrd is correct. Let me know what you need from me."
            )
    with preset_col4:
        if st.button("🚫 4. Degenerate Input", use_container_width=True):
            st.session_state.demo_ticket = "   ?  "

    col_input, col_result = st.columns([1.2, 1])

    with col_input:
        ticket_text = st.text_area(
            "Enter Free-Text Support Ticket:",
            value=st.session_state.demo_ticket,
            height=160,
        )
        tokens_preview = tokenize(ticket_text)
        st.caption(
            f"**Token Count:** `{len(tokens_preview)}` | "
            f"**Tokens Preview:** `{tokens_preview[:15]}`"
        )
        classify_clicked = st.button("🚀 Classify & Route Ticket", type="primary")

    with col_result:
        st.markdown("#### Routing Decision & Confidence Transparency")
        if classify_clicked or ticket_text is not None:
            is_degen = student_core._is_degenerate(ticket_text)
            pred_label, top_conf, prob_dict = student_core.predict_proba_single(
                active_model, ticket_text
            )

            sorted_probs = sorted(
                prob_dict.items(), key=lambda x: x[1], reverse=True
            )
            top1_label, top1_p = sorted_probs[0]
            top2_label, top2_p = sorted_probs[1]
            margin = top1_p - top2_p

            if is_degen:
                st.error(
                    "🛑 **Degenerate / Empty Input Detected:** Routed to fallback queue "
                    "**`Other`** (Confidence: `0.00`)."
                )
            else:
                st.success(
                    f"**Assigned Queue:** `{pred_label}`  |  **Confidence:** `{top_conf * 100:.1f}%`"
                )

                if margin <= margin_threshold:
                    st.warning(
                        f"⚠️ **Secondary Ambiguity Alert (Margin = {margin * 100:.1f}% ≤ {margin_threshold * 100:.0f}%):** "
                        f"Top queues **`{top1_label}`** ({top1_p * 100:.1f}%) and **`{top2_label}`** ({top2_p * 100:.1f}%) "
                        f"are closely contested."
                    )

            for queue_name, prob_val in sorted_probs:
                st.progress(
                    float(np.clip(prob_val, 0.0, 1.0)),
                    text=f"{queue_name}: {prob_val * 100:.1f}%",
                )

with tab_browser:
    split_df = load_split(split_name).copy()
    st.subheader(f"📂 Split Browser: `{split_name}.csv` ({len(split_df)} tickets)")

    if not split_df.empty:
        preds = student_core.predict(active_model, list(split_df["text"]))
        confs = [
            student_core.predict_proba_single(active_model, t)[1]
            for t in split_df["text"]
        ]
        split_df["predicted"] = preds
        split_df["confidence"] = [round(c, 3) for c in confs]
        split_df["correct"] = split_df["label"] == split_df["predicted"]

        status_filter = st.selectbox(
            "Filter by Prediction Outcome",
            ["All Tickets", "Misclassified Only (Errors)", "Correctly Classified Only"],
        )
        filtered = split_df
        if status_filter == "Misclassified Only (Errors)":
            filtered = split_df[~split_df["correct"]]
        elif status_filter == "Correctly Classified Only":
            filtered = split_df[split_df["correct"]]

        acc_split = accuracy_score(split_df["label"], split_df["predicted"])
        st.metric(
            label=f"Overall Accuracy on {split_name}.csv",
            value=f"{acc_split * 100:.2f}%",
            delta=f"{int((~split_df['correct']).sum())} errors out of {len(split_df)}",
            delta_color="inverse",
        )
        st.dataframe(filtered, use_container_width=True, height=420)

with tab_eval:
    st.subheader("📊 Controlled Experiment Benchmark")
    summary_rows = []
    for s_name in ["validation", "test", "hard_cases","extra_test_heldout"]:
        df_s = load_split(s_name)
        if df_s.empty:
            continue
        for m_name, m_obj in [
            ("1. BoW + Multinomial NB", baseline_model),
            ("2. Hybrid TF-IDF + Linear SVM", primary_model),
        ]:
            y_true = list(df_s["label"])
            y_pred = student_core.predict(m_obj, list(df_s["text"]))
            acc = accuracy_score(y_true, y_pred)
            prec, rec, f1, _ = precision_recall_fscore_support(
                y_true, y_pred, average="macro", zero_division=0
            )
            summary_rows.append({
                "Split": f"{s_name}.csv",
                "Pipeline": m_name,
                "Accuracy": round(acc, 4),
                "Macro Precision": round(prec, 4),
                "Macro Recall": round(rec, 4),
                "Macro F1-Score": round(f1, 4),
            })

    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)

    # =========================================================================
    # 🧩 CONFUSION MATRIX (PRECISION-ALIGNED IMPLEMENTATION)
    # =========================================================================
    st.divider()
    st.subheader("🧩 Confusion Matrix Explorer")
    st.caption(
        "Direct contingency matrix: **Rows = Ground Truth (Actual)** vs. "
        "**Columns = System Output (Predicted)**. Correct decisions lie strictly on the diagonal."
    )

    col_cm1, col_cm2 = st.columns(2)
    with col_cm1:
        cm_split = st.selectbox(
            "Select Evaluation Dataset:",
            ["extra_test_heldout","hard_cases", "test", "validation"],
            index=0,
            key="cm_split_selector",
        )
    with col_cm2:
        cm_pipeline = st.selectbox(
            "Select Evaluation Pipeline:",
            [
                "1. BoW + Multinomial NB (Baseline)",
                "2. Hybrid TF-IDF + Linear SVM (Primary)",
            ],
            index=0,
            key="cm_pipeline_selector",
        )

    eval_df = load_split(cm_split)
    if not eval_df.empty:
        selected_model = (
            primary_model if "Hybrid" in cm_pipeline else baseline_model
        )

        # 1. Extract the true labels and compute the predictions
        y_true = list(eval_df["label"])
        y_pred = student_core.predict(selected_model, list(eval_df["text"]))

        # 2. Compute the confusion matrix using the fixed LABELS list from student_core
        cm_array = confusion_matrix(y_true, y_pred, labels=LABELS)

        # 3. Build a standardized DataFrame that clearly shows the Actual vs Predicted axes
        cm_df = pd.DataFrame(
            cm_array,
            index=[f"Actual: {lbl}" for lbl in LABELS],
            columns=[f"Pred: {lbl}" for lbl in LABELS],
        )

        # 4. Display the table with a heatmap for a clear visualization
        st.markdown(
            f"**Evaluation Target:** `{cm_split}.csv` ({len(eval_df)} tickets)  |  "
            f"**Pipeline:** `{cm_pipeline}`"
        )


        st.dataframe(
            cm_df.style.background_gradient(cmap="Blues", axis=None)
            .format("{:d}"),
            use_container_width=True,
            )


        total_samples = int(np.sum(cm_array))
        correct_samples = int(np.trace(cm_array))
        error_samples = total_samples - correct_samples

        if error_samples == 0:
            st.success(
                f"✅ **Perfect Classification:** All {total_samples}/{total_samples} samples "
                f"lie squarely on the diagonal (Accuracy: 100.00%)."
            )
        else:
            st.warning(
                f"⚠️ **Misclassifications Detected:** {error_samples}/{total_samples} samples "
                f"fall outside the diagonal (Accuracy: {(correct_samples / total_samples) * 100:.2f}%)."
            )


st.markdown("---")
st.subheader("⚠️ Detailed Error Analysis (Automated)")

# Get the selected dataset (prefer custom_test if available, otherwise use the current split)
eval_split_name = st.selectbox(
    "Select the dataset to analyze errors on:",
    ["extra_test_heldout", "hard_cases", "test", "validation"],
    index=0,
    key="error_analysis_split_selector"
)

df_eval = load_split(eval_split_name)

if not df_eval.empty:
    texts = list(df_eval["text"])
    y_true = list(df_eval["label"])

    # Predict labels with the model active in the sidebar
    y_pred = student_core.predict(active_model, texts)

    # Compute prediction confidence if the model supports predict_proba or decision_function
    confidences = []
    if hasattr(active_model, "predict_proba"):
        probs = active_model.predict_proba(texts)
        confidences = [round(float(p.max()) * 100, 2) for p in probs]
    else:
        confidences = ["N/A"] * len(texts)

    # Filter out the misclassified samples
    error_indices = [i for i, (t, p) in enumerate(zip(y_true, y_pred)) if t != p]

    if len(error_indices) == 0:
        st.success(f"🎉 Excellent! The model made no errors on the `{eval_split_name}` split.")
    else:
        st.warning(f"Found **{len(error_indices)}** misclassified samples out of {len(texts)} total (Error rate: {len(error_indices)/len(texts)*100:.2f}%).")

        error_records = []
        for idx in error_indices:
            error_records.append({
                "ID": df_eval.iloc[idx].get("ticket_id", idx),
                "Ticket Text": texts[idx],
                "True Label": y_true[idx],
                "Predicted Label": y_pred[idx],
                "Confidence (%)": confidences[idx]
            })

        error_df = pd.DataFrame(error_records)

        # Show the error table in Streamlit
        st.dataframe(error_df, use_container_width=True)


else:
    st.info(f"No data found for the `{eval_split_name}` split. Please check the files in the data/ folder.")
