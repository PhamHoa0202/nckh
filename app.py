# app.py
# -*- coding: utf-8 -*-

import os
from datetime import datetime
from typing import Dict

import streamlit as st

from feedback_store import (
    export_feedback_dataset,
    get_feedback_stats,
    init_feedback_store,
    save_feedback,
)
from inference import SpamDetector


FEEDBACK_DB_PATH = "data/feedback.db"
FEEDBACK_EXPORT_PATH = "data/user_feedback_dataset.csv"

MODE_LABELS = {
    "Compare both": "Compare both",
    "TF-IDF only": "TF-IDF",
    "PhoBERT only": "PhoBERT",
}


def inject_global_styles():
    st.markdown(
        """
        <style>
        .block-container {
            max-width: 1100px;
            padding-top: 2rem;
            padding-bottom: 2.5rem;
        }

        .intro-copy {
            text-align: justify;
            line-height: 1.65;
            max-width: 920px;
            color: #4b5563;
            margin-bottom: 0.8rem;
        }

        .stTextArea textarea {
            line-height: 1.6;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _first_existing(paths):
    for path in paths:
        if os.path.exists(path):
            return path
    return paths[0]


def _format_timestamp(value: str) -> str:
    if not value:
        return "--"
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed.strftime("%d/%m %H:%M")
    except ValueError:
        return value


def _model_ready(mode: str, tfidf_path: str, phobert_dir: str) -> Dict:
    tfidf_exists = os.path.isfile(tfidf_path)
    phobert_exists = os.path.isdir(phobert_dir)

    missing = []
    if mode in {"Compare both", "TF-IDF"} and not tfidf_exists:
        missing.append("TF-IDF")
    if mode in {"Compare both", "PhoBERT"} and not phobert_exists:
        missing.append("PhoBERT")

    return {
        "ready": len(missing) == 0,
        "tfidf_exists": tfidf_exists,
        "phobert_exists": phobert_exists,
        "missing": missing,
    }


@st.cache_resource(show_spinner=False)
def load_detector(
    backend: str,
    tfidf_path: str,
    phobert_dir: str,
    max_length: int,
):
    return SpamDetector(
        backend=backend,
        tfidf_path=tfidf_path,
        phobert_dir=phobert_dir,
        max_length=max_length,
    )


def _render_result(title: str, out: Dict):
    st.markdown(f"**{title}**")
    label = out["label"]
    prob = out["probability_spam"]
    threshold = out["threshold"]

    metric_col1, metric_col2 = st.columns(2)
    metric_col1.metric("Spam probability", f"{prob:.2%}")
    metric_col2.metric("Threshold", f"{threshold:.2f}")

    if label == "spam":
        st.error(f"Label: SPAM | P(spam): {prob:.4f}")
    else:
        st.success(f"Label: HAM | P(spam): {prob:.4f}")


def _predict_outputs(
    mode: str,
    text: str,
    tfidf_path: str,
    phobert_dir: str,
    max_length: int,
    tfidf_threshold: float,
    phobert_threshold: float,
) -> Dict:
    outputs = {}

    if mode in {"Compare both", "TF-IDF"}:
        det_tfidf = load_detector("tfidf", tfidf_path, phobert_dir, max_length)
        outputs["tfidf"] = det_tfidf.predict(text, threshold=tfidf_threshold)

    if mode in {"Compare both", "PhoBERT"}:
        det_phobert = load_detector("phobert", tfidf_path, phobert_dir, max_length)
        outputs["phobert"] = det_phobert.predict(text, threshold=phobert_threshold)

    first_output = next(iter(outputs.values()))
    return {
        "text": text,
        "mode": mode,
        "cleaned_text": first_output["cleaned_text"],
        "outputs": outputs,
    }


def _render_prediction_state(prediction_state: Dict):
    outputs = prediction_state["outputs"]

    st.subheader("Prediction result")
    if len(outputs) == 2:
        labels = {output["label"] for output in outputs.values()}
        if len(labels) == 1:
            st.success(f"Both models agree on: {next(iter(labels)).upper()}")
        else:
            st.warning("The two models disagree. Review the message carefully before relabeling.")

    if prediction_state["mode"] == "Compare both":
        col1, col2 = st.columns(2)
        with col1:
            _render_result("TF-IDF", outputs["tfidf"])
        with col2:
            _render_result("PhoBERT", outputs["phobert"])
    elif prediction_state["mode"] == "TF-IDF":
        _render_result("TF-IDF", outputs["tfidf"])
    else:
        _render_result("PhoBERT", outputs["phobert"])

    with st.expander("Technical details"):
        st.write("Cleaned text")
        st.code(prediction_state["cleaned_text"], language="text")
        st.write("Raw text")
        st.code(prediction_state["text"], language="text")


def _suggest_feedback_label(outputs: Dict) -> str:
    labels = [out["label"] for out in outputs.values()]
    spam_votes = labels.count("spam")
    ham_votes = labels.count("ham")
    if spam_votes > ham_votes:
        return "spam"
    if ham_votes > spam_votes:
        return "ham"
    strongest = max(outputs.values(), key=lambda item: abs(item["probability_spam"] - 0.5))
    return strongest["label"]


def _feedback_label_text(label: str) -> str:
    return "SPAM" if label == "spam" else "HAM"


@st.dialog("Relabel prediction")
def _open_relabel_dialog(prediction_state: Dict):
    outputs = prediction_state["outputs"]
    suggested_label = _suggest_feedback_label(outputs)
    default_index = 0 if suggested_label == "spam" else 1

    st.write("If the prediction is incorrect, select the correct label below.")
    st.caption("Message")
    st.code(prediction_state["text"], language="text")

    st.caption("Current model outputs")
    for model_name, output in outputs.items():
        st.write(
            f"- **{model_name.upper()}**: `{output['label'].upper()}` | "
            f"`P(spam)={output['probability_spam']:.4f}` | threshold `{output['threshold']:.2f}`"
        )

    with st.form("relabel_dialog_form", clear_on_submit=False):
        corrected_label = st.radio(
            "Correct label",
            options=["spam", "ham"],
            index=default_index,
            horizontal=True,
            format_func=_feedback_label_text,
        )
        note = st.text_input(
            "Note",
            placeholder="Official website, real OTP, suspicious link, fake urgency, ...",
        )
        submitted = st.form_submit_button("Save feedback", use_container_width=True)

    if submitted:
        saved = save_feedback(
            db_path=FEEDBACK_DB_PATH,
            text=prediction_state["text"],
            cleaned_text=prediction_state["cleaned_text"],
            user_label=corrected_label,
            mode=prediction_state["mode"],
            predictions=prediction_state["outputs"],
            note=note,
        )
        total_rows = export_feedback_dataset(FEEDBACK_DB_PATH, FEEDBACK_EXPORT_PATH)
        st.session_state["feedback_notice"] = (
            f"Feedback #{saved['id']} saved as {_feedback_label_text(corrected_label)}. "
            f"Feedback dataset now contains {total_rows} samples."
        )
        st.rerun()


def main():
    st.set_page_config(page_title="Vietnamese SMS Spam Detector", layout="wide")
    inject_global_styles()
    init_feedback_store(FEEDBACK_DB_PATH)

    default_tfidf = _first_existing(
        [
            "models/tfidf_updated_6k.pkl",
            "models/tfidf_model_v2.pkl",
            "models/tfidf_model.pkl",
        ]
    )
    default_phobert = _first_existing(
        [
            "models/phobert_updated_6k",
            "models/phobert_model_v2",
            "models/phobert_model",
        ]
    )

    if "prediction_state" not in st.session_state:
        st.session_state["prediction_state"] = None
    if "input_text" not in st.session_state:
        st.session_state["input_text"] = ""

    feedback_notice = st.session_state.pop("feedback_notice", None)
    feedback_stats = get_feedback_stats(FEEDBACK_DB_PATH)

    st.title("Vietnamese SMS Spam Detector")
    st.markdown(
        """
        <div class="intro-copy">
            Compare TF-IDF and PhoBERT on the same message, then correct the label if the prediction is wrong.
            User feedback is stored locally and exported to a feedback dataset for future retraining.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.header("Config")
    selected_mode_label = st.sidebar.selectbox("Mode", options=list(MODE_LABELS.keys()), index=0)
    mode = MODE_LABELS[selected_mode_label]
    tfidf_path = st.sidebar.text_input("TF-IDF path", value=default_tfidf)
    phobert_dir = st.sidebar.text_input("PhoBERT directory", value=default_phobert)
    max_length = st.sidebar.slider("PhoBERT max length", min_value=64, max_value=512, value=256, step=32)
    tfidf_threshold = st.sidebar.slider("TF-IDF threshold", min_value=0.0, max_value=1.0, value=0.5, step=0.01)
    phobert_threshold = st.sidebar.slider("PhoBERT threshold", min_value=0.0, max_value=1.0, value=0.5, step=0.01)

    st.sidebar.markdown("**Model status**")
    run_status = _model_ready(mode, tfidf_path, phobert_dir)
    st.sidebar.write(f"TF-IDF exists: `{run_status['tfidf_exists']}`")
    st.sidebar.write(f"PhoBERT exists: `{run_status['phobert_exists']}`")

    st.sidebar.markdown("**Feedback store**")
    st.sidebar.write(f"Saved samples: `{feedback_stats['total']}`")
    st.sidebar.write(f"Spam: `{feedback_stats['spam']}` | Ham: `{feedback_stats['ham']}`")
    st.sidebar.caption(f"Last updated: { _format_timestamp(feedback_stats['last_updated']) }")

    if feedback_notice:
        st.success(feedback_notice)

    text = st.text_area(
        "Message",
        key="input_text",
        height=180,
        placeholder="Example: university website, banking alert, OTP, suspicious delivery message...",
    )

    button_col1, button_col2 = st.columns([1, 1])
    with button_col1:
        predict_clicked = st.button(
            "Predict",
            type="primary",
            use_container_width=True,
            disabled=not run_status["ready"],
        )
    with button_col2:
        relabel_placeholder = st.empty()

    if not run_status["ready"]:
        st.warning(f"Prediction is unavailable because these models are missing: {', '.join(run_status['missing'])}.")

    if predict_clicked:
        if not text.strip():
            st.warning("Please enter a message before running prediction.")
        else:
            try:
                with st.spinner("Running prediction..."):
                    st.session_state["prediction_state"] = _predict_outputs(
                        mode=mode,
                        text=text.strip(),
                        tfidf_path=tfidf_path,
                        phobert_dir=phobert_dir,
                        max_length=max_length,
                        tfidf_threshold=tfidf_threshold,
                        phobert_threshold=phobert_threshold,
                    )
            except Exception as exc:
                st.session_state["prediction_state"] = None
                st.exception(exc)

    prediction_state = st.session_state.get("prediction_state")
    relabel_clicked = False
    with relabel_placeholder:
        if prediction_state:
            relabel_clicked = st.button("Relabel result", use_container_width=True)

    if prediction_state:
        if text.strip() and text.strip() != prediction_state["text"]:
            st.info("The results below belong to the latest completed prediction. Click Predict again to refresh them for the current text.")
        _render_prediction_state(prediction_state)

    if relabel_clicked and prediction_state:
        _open_relabel_dialog(prediction_state)


if __name__ == "__main__":
    main()
