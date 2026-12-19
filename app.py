import tensorflow as tf

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.preprocessing import extract_single_image_features
from theme import (
    card,
    inject_theme,
    kpi_card,
    prob_bars,
    render_brand,
    render_hero,
    render_nav,
    render_pipeline,
    raw_row_html,
    table_html,
)

FEATURES_CSV_PATH = Path("data/cleaned/extracted_features.csv")
PREPROCESSOR_PATH = Path("models/preprocessor.pkl")
MODEL_PATH = Path("models/best_model.keras")
DATASET_SUMMARY_PATH = Path("reports/dataset_summary.json")
BENCHMARK_CSV_PATH = Path("reports/benchmark_results.csv")
FIGURES_DIR = Path("reports/figures")
SAMPLES_DIR = Path("assets/samples")

FEATURE_COLS = [f"feat_{i}" for i in range(118)]
DEFAULT_CLASS_NAMES = ["BG", "BG_WSSV", "Healthy", "WSSV"]
VALID_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

SCENARIO_LABELS = {
    "skenario_1_baseline": "Skenario 1 — Baseline",
    "skenario_2_pca": "Skenario 2 — PCA",
    "skenario_3_smote_enn": "Skenario 3 — SMOTE-ENN",
    "skenario_4_ros": "Skenario 4 — ROS",
    "skenario_5_pca_smote_enn": "Skenario 5 — PCA + SMOTE-ENN",
    "skenario_6_pca_ros": "Skenario 6 — PCA + ROS",
}

FIGURE_TYPE_LABELS = {
    "cm": "Confusion Matrix",
    "history": "Training History",
    "roc": "ROC Curve",
}


@st.cache_resource
def load_preprocessor(path: str = str(PREPROCESSOR_PATH)) -> dict[str, Any]:
    """Load the saved preprocessing bundle from disk."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Preprocessor file not found: {file_path}")
    return joblib.load(file_path)


@st.cache_resource
def load_cnn_model(path: str = str(MODEL_PATH)) -> tf.keras.Model:
    """Load the trained Keras 1D-CNN model from disk."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Model file not found: {file_path}")
    return tf.keras.models.load_model(file_path)


@st.cache_data
def load_features_dataset(path: str = str(FEATURES_CSV_PATH)) -> pd.DataFrame:
    """Load the extracted tabular shrimp feature dataset."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")
    return pd.read_csv(file_path)


@st.cache_data
def load_dataset_summary(path: str = str(DATASET_SUMMARY_PATH)) -> dict[str, Any] | None:
    """Load dataset summary JSON if available."""
    file_path = Path(path)
    if not file_path.exists():
        return None
    return json.loads(file_path.read_text(encoding="utf-8"))


@st.cache_data
def load_benchmark_results(path: str = str(BENCHMARK_CSV_PATH)) -> pd.DataFrame | None:
    """Load benchmark results CSV if available."""
    file_path = Path(path)
    if not file_path.exists():
        return None
    return pd.read_csv(file_path)


def resolve_true_label(
    raw_label: Any,
    class_names: list[str],
    class_mapping: dict[str, int] | None = None,
) -> str:
    """Safely map an integer, numeric string, or string label to a display class name."""
    if pd.isna(raw_label):
        return "Unknown"

    idx_to_name = {int(idx): str(name) for name, idx in (class_mapping or {}).items()}

    if isinstance(raw_label, (int, np.integer)):
        idx = int(raw_label)
        if idx in idx_to_name:
            return idx_to_name[idx]
        if 0 <= idx < len(class_names):
            return class_names[idx]
        return str(raw_label)

    if isinstance(raw_label, (float, np.floating)) and float(raw_label).is_integer():
        idx = int(raw_label)
        if idx in idx_to_name:
            return idx_to_name[idx]
        if 0 <= idx < len(class_names):
            return class_names[idx]
        return str(raw_label)

    text_label = str(raw_label).strip()
    if text_label.isdigit():
        idx = int(text_label)
        if idx in idx_to_name:
            return idx_to_name[idx]
        if 0 <= idx < len(class_names):
            return class_names[idx]
    return text_label


def extract_row_features(df: pd.DataFrame, row_idx: int) -> np.ndarray:
    """Extract feat_0..feat_117 as a (1, 118) float32 array after dropping label."""
    row_df = df.iloc[[row_idx]].drop(columns=["label"], errors="ignore")
    missing_cols = [col for col in FEATURE_COLS if col not in row_df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected feature columns: {missing_cols[:5]}")
    return row_df[FEATURE_COLS].to_numpy(dtype=np.float32)


def predict_sample(
    features_1d: np.ndarray,
    preprocessor: dict[str, Any],
    model: tf.keras.Model,
) -> tuple[str, np.ndarray, tuple[int, ...]]:
    """Run scaler -> PCA -> (1, 32, 1) reshape -> 1D-CNN inference."""
    scaled = preprocessor["scaler"].transform(features_1d)
    pca = preprocessor.get("pca")
    transformed = pca.transform(scaled) if pca is not None else scaled

    expected_steps = model.input_shape[1] or transformed.shape[1]
    if transformed.shape[1] != expected_steps:
        raise ValueError(
            f"Transformed feature count ({transformed.shape[1]}) does not match model input ({expected_steps})."
        )

    cnn_input = np.expand_dims(transformed.astype(np.float32), axis=-1)
    probs = np.asarray(model.predict(cnn_input, verbose=0)[0], dtype=np.float32)

    class_names = list(preprocessor.get("class_names") or DEFAULT_CLASS_NAMES)
    pred_idx = int(np.argmax(probs))
    pred_label = class_names[pred_idx] if pred_idx < len(class_names) else str(pred_idx)
    return pred_label, probs, cnn_input.shape


def _list_sample_images(samples_dir: Path = SAMPLES_DIR) -> list[Path]:
    """Return sorted sample image paths from assets/samples/ if available."""
    if not samples_dir.exists():
        return []
    return sorted(
        p for p in samples_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTENSIONS
    )


def _extract_features_from_upload(uploaded_file) -> np.ndarray:
    """Persist uploaded bytes to a temp file and extract 118 features."""
    suffix = Path(uploaded_file.name).suffix or ".png"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name
        feats = extract_single_image_features(tmp_path)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)
    return np.asarray(feats, dtype=np.float32).reshape(1, -1)


def _render_upload_predict_subtab(
    pre: dict[str, Any],
    model: tf.keras.Model,
    class_names: list[str],
) -> None:
    """Render live shrimp image upload and optional sample-image prediction."""
    sample_images = _list_sample_images()
    selected_sample: Path | None = None

    with card("upload-input"):
        uploaded_file = st.file_uploader(
            "Upload Shrimp Image",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            help="Supported formats: JPG, JPEG, PNG, BMP, WEBP",
        )
        if sample_images:
            sample_options: list[Path | None] = [None, *sample_images]
            selected_sample = st.selectbox(
                "Or select a sample image from assets/samples/",
                options=sample_options,
                format_func=lambda p: "-- None (use uploaded image) --"
                if p is None
                else str(p.relative_to(SAMPLES_DIR)),
            )
        if pre.get("best_scenario"):
            st.caption(f"Active model pipeline: {pre['best_scenario']}")

    if uploaded_file is not None:
        image_bytes = uploaded_file.getvalue()
        image_caption = f"Uploaded: {uploaded_file.name}"
        try:
            features = _extract_features_from_upload(uploaded_file)
        except Exception as exc:
            st.error(f"Feature extraction failed for `{uploaded_file.name}`: {exc}")
            return
    elif selected_sample is not None:
        image_bytes = selected_sample.read_bytes()
        image_caption = f"Sample: {selected_sample.relative_to(SAMPLES_DIR)}"
        try:
            feats = extract_single_image_features(str(selected_sample))
            features = np.asarray(feats, dtype=np.float32).reshape(1, -1)
        except Exception as exc:
            st.error(f"Feature extraction failed for `{selected_sample.name}`: {exc}")
            return
    else:
        st.info("Upload a shrimp image (`jpg`, `jpeg`, `png`, `bmp`, `webp`) to run 1D-CNN prediction.")
        return

    try:
        pred_label, probs, cnn_shape = predict_sample(features, pre, model)
    except Exception as exc:
        st.error(f"Inference failed: {exc}")
        return

    confidence = float(np.max(probs)) * 100.0
    m1, m2, m3 = st.columns(3)
    m1.markdown(kpi_card("Predicted Class", pred_label, "target", accent=True), unsafe_allow_html=True)
    m2.markdown(kpi_card("Confidence", f"{confidence:.2f}%", "gauge", progress=confidence), unsafe_allow_html=True)
    m3.markdown(kpi_card("CNN Input Shape", str(cnn_shape), "layers"), unsafe_allow_html=True)

    prob_df = pd.DataFrame(
        {
            "Class": class_names[: len(probs)],
            "Probability": probs.astype(float),
        }
    )
    prob_df["Probability (%)"] = (prob_df["Probability"] * 100.0).round(2)

    col_prob, col_preview = st.columns([3, 2])
    with col_prob:
        with card("upload-probs"):
            st.markdown("#### Softmax Class Probabilities")
            st.markdown(
                prob_bars(prob_df["Class"].tolist(), prob_df["Probability"].tolist()),
                unsafe_allow_html=True,
            )
            with st.expander("Probability table"):
                st.markdown(table_html(prob_df, pill_cols=("Class",)), unsafe_allow_html=True)
    with col_preview:
        with card("upload-preview"):
            st.markdown("#### Image Preview")
            st.image(image_bytes, caption=image_caption, use_column_width=True)


def _render_csv_predict_subtab(
    pre: dict[str, Any],
    model: tf.keras.Model,
    summary: dict[str, Any] | None,
    class_names: list[str],
) -> None:
    """Render row-based prediction from data/cleaned/extracted_features.csv."""
    st.caption(f"Source dataset: `{FEATURES_CSV_PATH}` (118 features: `feat_0`–`feat_117`)")

    try:
        df = load_features_dataset()
    except FileNotFoundError as exc:
        st.error(str(exc))
        return

    if df.empty:
        st.warning("Dataset is empty.")
        return

    class_mapping = summary.get("class_mapping") if isinstance(summary, dict) else None

    with card("sample"):
        col_sel, col_info = st.columns([2, 3])
        with col_sel:
            row_idx = int(
                st.number_input(
                    "Select row index",
                    min_value=0,
                    max_value=len(df) - 1,
                    value=0,
                    step=1,
                    help=f"Valid range: 0 to {len(df) - 1}",
                )
            )

        raw_true_label = df.iloc[row_idx]["label"] if "label" in df.columns else None
        true_label = resolve_true_label(raw_true_label, class_names, class_mapping)

        with col_info:
            st.markdown(f"**Selected Row:** `{row_idx}` of `{len(df) - 1}` &nbsp;|&nbsp; **True Label:** `{true_label}`")
            if pre.get("best_scenario"):
                st.caption(f"Active model pipeline: {pre['best_scenario']}")

    try:
        features = extract_row_features(df, row_idx)
        pred_label, probs, cnn_shape = predict_sample(features, pre, model)
    except Exception as exc:
        st.error(f"Inference failed for row {row_idx}: {exc}")
        return

    confidence = float(np.max(probs)) * 100.0
    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(kpi_card("Predicted Class", pred_label, "target", accent=True), unsafe_allow_html=True)
    m2.markdown(kpi_card("Confidence", f"{confidence:.2f}%", "gauge", progress=confidence), unsafe_allow_html=True)
    m3.markdown(kpi_card("True Label", true_label, "tag"), unsafe_allow_html=True)
    m4.markdown(kpi_card("CNN Input Shape", str(cnn_shape), "layers"), unsafe_allow_html=True)

    prob_df = pd.DataFrame(
        {
            "Class": class_names[: len(probs)],
            "Probability": probs.astype(float),
        }
    )
    prob_df["Probability (%)"] = (prob_df["Probability"] * 100.0).round(2)

    col_prob, col_check = st.columns([3, 2])
    with col_prob:
        with card("probs"):
            st.markdown("#### Softmax Class Probabilities")
            st.markdown(
                prob_bars(prob_df["Class"].tolist(), prob_df["Probability"].tolist()),
                unsafe_allow_html=True,
            )
            with st.expander("Probability table"):
                st.markdown(table_html(prob_df, pill_cols=("Class",)), unsafe_allow_html=True)
    with col_check:
        with card("check"):
            st.markdown("#### Prediction Check")
            if true_label != "Unknown":
                if pred_label == true_label:
                    st.success(f"Prediction matches true label (`{true_label}`).")
                else:
                    st.warning(f"Prediction (`{pred_label}`) differs from true label (`{true_label}`).")
            else:
                st.info("This row has no ground-truth label.")

        with card("raw"):
            st.markdown("#### Inspect Raw Feature Row")
            st.caption(f"feat_0 – feat_117 · row `{row_idx}`")
            st.markdown(raw_row_html(df.iloc[row_idx]), unsafe_allow_html=True)


def render_predict_tab(summary: dict[str, Any] | None) -> None:
    """Render the prediction page with image-upload and CSV-row inspection sub-tabs."""
    st.subheader("Shrimp Disease Prediction")

    try:
        pre = load_preprocessor()
        model = load_cnn_model()
    except FileNotFoundError as exc:
        st.error(str(exc))
        return

    class_names = list(pre.get("class_names") or DEFAULT_CLASS_NAMES)
    tab_upload, tab_csv = st.tabs(["Upload Shrimp Image", "Inspect CSV Row"])
    with tab_upload:
        _render_upload_predict_subtab(pre, model, class_names)
    with tab_csv:
        _render_csv_predict_subtab(pre, model, summary, class_names)


def _plot_class_distribution(dist_df: pd.DataFrame) -> plt.Figure:
    """Build a Matplotlib bar chart for raw class counts."""
    fig, ax = plt.subplots(figsize=(6, 3.6))
    classes = dist_df["Class"].astype(str).tolist()
    counts = dist_df["Raw Samples"].astype(int).tolist()
    bars = ax.bar(classes, counts, color="#1E78C8", width=0.58)
    ax.set_ylabel("Samples", color="#12304A", fontsize=9)
    ax.set_title("Raw Class Distribution", color="#12304A", fontsize=10, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4, color="#B9D5EC")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(colors="#12304A", labelsize=9)
    for bar, val in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(counts) * 0.02,
            str(val),
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#12304A",
            fontweight="bold",
        )
    ax.set_ylim(0, max(counts) * 1.15 if counts else 1)
    fig.tight_layout()
    return fig


def _plot_benchmark_comparison(bench_df: pd.DataFrame, chart_cols: list[str]) -> plt.Figure:
    """Build a Matplotlib grouped bar chart for Accuracy & F1 across scenarios."""
    fig, ax = plt.subplots(figsize=(9, 4.0))
    labels = [
        str(s).split(" (")[0] if " (" in str(s) else str(s)
        for s in bench_df["Skenario"]
    ]
    x = np.arange(len(labels))
    n_cols = len(chart_cols)
    width = 0.72 / max(n_cols, 1)
    palette = ["#1E78C8", "#5CCBB0"]

    for idx, col in enumerate(chart_cols):
        vals = bench_df[col].astype(float).to_numpy()
        offset = (idx - (n_cols - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width=width, label=col, color=palette[idx % len(palette)])
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 1.5,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#12304A",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9, color="#12304A")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Score (%)", color="#12304A", fontsize=9)
    ax.set_title("Benchmark Comparison Across Scenarios", color="#12304A", fontsize=10, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4, color="#B9D5EC")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", colors="#12304A", labelsize=8.5)
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    return fig


def render_summary_benchmark_tab(
    summary: dict[str, Any] | None,
    pre: dict[str, Any] | None,
) -> None:
    """Render dataset summary, saved best-scenario metrics, and benchmark table."""
    st.subheader("Dataset Summary & Model Benchmark")

    if pre and (pre.get("best_scenario") or pre.get("metrics")):
        with card("best"):
            st.markdown("#### Saved Best Model (`models/preprocessor.pkl`)")
            if pre.get("best_scenario"):
                st.info(f"**Best Scenario:** {pre['best_scenario']}")
            metrics = pre.get("metrics")
            if isinstance(metrics, dict) and metrics:
                k1, k2, k3, k4, k5 = st.columns(5)
                k1.metric("Accuracy (%)", metrics.get("Accuracy (%)", "-"))
                k2.metric("Precision (%)", metrics.get("Precision (%)", "-"))
                k3.metric("Recall (%)", metrics.get("Recall (%)", "-"))
                k4.metric("F1 Score (%)", metrics.get("F1_Score (%)", "-"))
                k5.metric("ROC AUC", metrics.get("ROC_AUC", "-"))
                with st.expander("Full Saved Metrics Metadata"):
                    st.json(metrics)

    with card("dataset"):
        st.markdown("#### Dataset Summary (`reports/dataset_summary.json`)")
        if summary is None:
            st.warning(f"Missing summary file: `{DATASET_SUMMARY_PATH}`")
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Samples", summary.get("total_samples", "-"))
            c2.metric("Num Features", summary.get("num_features", "-"))
            c3.metric("Missing Before / After", f"{summary.get('missing_before', 0)} / {summary.get('missing_after', 0)}")
            c4.metric("Skipped Corrupt Files", len(summary.get("skipped_corrupt_files", [])))

            raw_dist = summary.get("class_distribution_raw", {})
            class_mapping = summary.get("class_mapping", {})
            if raw_dist:
                dist_df = pd.DataFrame(
                    [
                        {
                            "Class": cls,
                            "Index": class_mapping.get(cls, "-"),
                            "Raw Samples": count,
                        }
                        for cls, count in raw_dist.items()
                    ]
                )
                col_chart, col_tbl = st.columns([3, 2])
                with col_chart:
                    fig_dist = _plot_class_distribution(dist_df)
                    st.pyplot(fig_dist, use_container_width=True)
                    plt.close(fig_dist)
                with col_tbl:
                    st.markdown(table_html(dist_df, pill_cols=("Class",)), unsafe_allow_html=True)

            scenario_dist = summary.get("scenario_distributions")
            if isinstance(scenario_dist, dict) and scenario_dist:
                with st.expander("Scenario Split & Resampling Distributions"):
                    rows = []
                    for scen_name, info in scenario_dist.items():
                        rows.append(
                            {
                                "Scenario": scen_name,
                                "Train Before": sum(info.get("train_before", {}).values()),
                                "Train After": sum(info.get("train_after", {}).values()),
                                "Val Samples": info.get("val_samples"),
                                "Test Samples": info.get("test_samples"),
                                "PCA Explained Var": (
                                    round(float(info["pca_explained_var"]), 4)
                                    if info.get("pca_explained_var") is not None
                                    else None
                                ),
                            }
                        )
                    st.markdown(table_html(pd.DataFrame(rows)), unsafe_allow_html=True)

    with card("bench"):
        st.markdown("#### Benchmark Results (`reports/benchmark_results.csv`)")
        bench_df = load_benchmark_results()
        if bench_df is None:
            st.warning(f"Missing benchmark file: `{BENCHMARK_CSV_PATH}`")
        else:
            st.markdown(table_html(bench_df, highlight_best=True), unsafe_allow_html=True)
            chart_cols = [col for col in ["Accuracy (%)", "F1_Score (%)"] if col in bench_df.columns]
            if "Skenario" in bench_df.columns and chart_cols:
                fig_bench = _plot_benchmark_comparison(bench_df, chart_cols)
                st.pyplot(fig_bench, use_container_width=True)
                plt.close(fig_bench)


def render_figures_tab() -> None:
    """Render scenario and figure-type selector for reports/figures/*.png."""
    st.subheader("Evaluation Figures")
    if not FIGURES_DIR.exists():
        st.warning(f"Figures directory not found: `{FIGURES_DIR}`")
        return

    available_pngs = sorted(FIGURES_DIR.glob("*.png"))
    if not available_pngs:
        st.warning(f"No PNG figures found in `{FIGURES_DIR}`.")
        return

    with card("figures"):
        col1, col2 = st.columns(2)
        with col1:
            scenario_key = st.selectbox(
                "Select Scenario",
                options=list(SCENARIO_LABELS.keys()),
                format_func=lambda k: SCENARIO_LABELS[k],
                index=len(SCENARIO_LABELS) - 1,
            )
        with col2:
            type_options = ["all", *FIGURE_TYPE_LABELS.keys()]
            fig_type = st.selectbox(
                "Select Figure Type",
                options=type_options,
                format_func=lambda k: "All Types (CM, History, ROC)" if k == "all" else FIGURE_TYPE_LABELS[k],
            )

        selected_types = list(FIGURE_TYPE_LABELS.keys()) if fig_type == "all" else [fig_type]
        if len(selected_types) == 1:
            t = selected_types[0]
            fig_path = FIGURES_DIR / f"{scenario_key}_{t}.png"
            if fig_path.exists():
                st.image(str(fig_path), caption=f"{SCENARIO_LABELS[scenario_key]} — {FIGURE_TYPE_LABELS[t]}", use_column_width=True)
            else:
                st.warning(f"Missing figure file: `{fig_path}`")
        else:
            cols = st.columns(len(selected_types))
            for col, t in zip(cols, selected_types):
                fig_path = FIGURES_DIR / f"{scenario_key}_{t}.png"
                with col:
                    if fig_path.exists():
                        st.image(str(fig_path), caption=FIGURE_TYPE_LABELS[t], use_column_width=True)
                    else:
                        st.warning(f"Missing figure file: `{fig_path}`")


PAGES = ["Predict", "Summary & Benchmark", "Figures"]


def main() -> None:
    st.set_page_config(
        page_title="1D-CNN Shrimp Disease Classifier",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_theme()

    summary = load_dataset_summary()
    try:
        pre = load_preprocessor()
    except FileNotFoundError:
        pre = None

    with st.sidebar:
        render_brand()
        page = render_nav(PAGES)
        render_pipeline(pre)

    render_hero(
        "1D-CNN Shrimp Disease Classifier",
        "Tabular feature inference (<code>data/cleaned/extracted_features.csv</code>), "
        "benchmark summary, and evaluation figures.",
    )

    if page == PAGES[0]:
        render_predict_tab(summary)
    elif page == PAGES[1]:
        render_summary_benchmark_tab(summary, pre)
    else:
        render_figures_tab()


if __name__ == "__main__":
    main()