"""Public MLServe playground. Run: streamlit run demo/app.py."""
import json
import statistics
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import streamlit as st
from sklearn.datasets import load_breast_cancer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.api.schemas import PredictRequest
from app.models.registry import ModelRegistry
from app.services.inference_service import predict
from app.services.metrics_service import Metrics
from ml.export_onnx import export
from ml.train import load_split, train

st.set_page_config(page_title="MLServe | Inference Studio", page_icon="⚡", layout="wide")

st.markdown("""
<style>
.block-container {max-width: 1180px; padding-top: 1.4rem; padding-bottom: 2.5rem;}
.hero {padding: 1.8rem 1.9rem 1.6rem; background: #18165A; color: #FFF2DF;
 border-radius: 18px; border-top: 6px solid #E9A72E; margin-bottom: 1.1rem;}
.hero h1 {font-size: clamp(2rem, 5vw, 3rem); font-weight: 800; margin: .35rem 0;
 color: #FFF2DF; letter-spacing: -.035em; line-height: 1.15;}
.hero p {font-size: 1.06rem; color: #E8E6F8; margin: .6rem 0 .25rem;}
.eyebrow {font-size: .76rem; letter-spacing: .17em; font-weight: 800; color: #FFCB61;}
.tag {display: inline-block; font-size: .75rem; background: #33317D;
 color: #FFF2DF; border: 1px solid #7978AF; border-radius: 999px;
 padding: .25rem .65rem; margin: .4rem .35rem 0 0;}
[data-testid="stMetric"] {border: 1px solid #D9CDBE; border-radius: 12px;
 padding: .7rem .9rem; background: #FFFAF1;}
[data-testid="stMetricLabel"] p {font-size: .82rem; font-weight: 700;}
[data-testid="stMetricValue"] {font-size: 1.55rem;}
.stButton button, .stFormSubmitButton button {border-radius: 9px; font-weight: 700;}
[data-testid="stExpander"] {border-radius: 10px; background: #FFFAF1;}
.banner {border-left: 4px solid #C77813; background: #F2DFB9; color: #302C4E;
 border-radius: 8px; padding: .65rem .95rem; font-size: .86rem; margin-bottom: 1rem;}
.footnote {color: #59566C; font-size: .85rem; margin: 1rem 0}
</style>
<div class="hero"><div class="eyebrow">ML SERVING  ·  INTERACTIVE PORTFOLIO DEMO</div>
<h1>MLServe Inference Studio</h1>
<p>Serve a versioned model. Switch runtime. Compare the result — all on CPU.</p>
<span class="tag">scikit-learn</span><span class="tag">ONNX Runtime</span>
<span class="tag">Model registry</span><span class="tag">Live inference</span></div>
<div class="banner"><b>Educational sandbox, not a medical application.</b>
 Uses the bundled scikit-learn breast cancer dataset. Select test examples or adjust numbers
 to explore serving behavior; never enter patient data or use the result for diagnosis.</div>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Preparing the two demo models and validating the ONNX export…")
def prepare_artifacts():
    # Own temporary directory: never read user artifacts and never overwrite local models.
    workspace = tempfile.TemporaryDirectory(prefix="mlserve-demo-")
    directory = Path(workspace.name)
    train(directory)
    export(directory)
    return workspace


@st.cache_data
def demo_data():
    _, samples, _, labels = load_split()
    return samples, labels, load_breast_cancer().feature_names.tolist()


def registry_for(choice):
    """Each browser session owns independent activation state and counters."""
    mode = "auto" if choice == "v2 · ONNX Runtime" else "sklearn"
    registries = st.session_state.setdefault("registries", {})
    if mode not in registries:
        registry = ModelRegistry(Path(prepare_artifacts().name), mode)
        registry.load_initial("v1")
        registries[mode] = registry
    registry = registries[mode]
    version = choice[:2]
    if registry.active is None or registry.active.version != version:
        registry.activate(version)
    return registry


def measured_prediction(choice, features):
    registry = registry_for(choice)
    metrics = st.session_state.setdefault("metrics", Metrics())
    started = time.perf_counter()
    try:
        checked = PredictRequest(features=features)
        result = predict(registry, checked.features)
        st.session_state["registry_status"] = registry.describe()
    except Exception:
        metrics.record(False, (time.perf_counter() - started) * 1000)
        raise
    metrics.record(True, (time.perf_counter() - started) * 1000)
    return asdict(result)


samples, labels, names = demo_data()
choices = ["v1 · scikit-learn", "v2 · scikit-learn", "v2 · ONNX Runtime"]
tab_predict, tab_bench, tab_details = st.tabs(["01  Prediction lab", "02  Runtime comparison", "03  How it works"])

with tab_predict:
    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("Input workspace")
        choice = st.selectbox("Model & backend", choices, index=2, key="choice")
        st.caption("v1 = logistic regression · v2 = random forest · switches are isolated to your session.")
        example = st.selectbox("Held-out example", range(len(samples)), format_func=lambda i: f"Test row {i + 1:03d}", key="example")
        st.caption("Use a preloaded row, or edit any of the 30 features. Only the selected row is sent to the predictor.")
        with st.form("predict"):
            values = []
            for group, title in enumerate(("Mean measurements", "Measurement errors", "Worst measurements")):
                with st.expander(title, expanded=group == 0):
                    columns = st.columns(2)
                    for j in range(10):
                        i = group * 10 + j
                        with columns[j % 2]:
                            values.append(st.number_input(names[i].capitalize(), value=float(samples[example][i]),
                                format="%.6f", step=0.001, min_value=-1e12, max_value=1e12,
                                key=f"row-{example}-feature-{i}"))
            run = st.form_submit_button("Run prediction", type="primary", use_container_width=True)
        if run:
            try:
                st.session_state["prediction"] = measured_prediction(choice, values)
                st.session_state["prediction_choice"] = choice
                st.session_state["prediction_example"] = int(example)
            except Exception as exc:
                st.error(f"Prediction failed: {type(exc).__name__}. Try another model.")
    with right:
        st.subheader("Prediction result")
        result = st.session_state.get("prediction")
        if result:
            st.caption(f"Last request · {st.session_state['prediction_choice']} · row {st.session_state['prediction_example']+1:03d} (possibly edited)")
            if result["fallback_used"]:
                st.warning("The active model failed. The existing inference service used its previous validated model.")
            st.success(f"Predicted dataset class: {result['class_name']} (class {result['prediction']})")
            a, b = st.columns(2)
            a.metric("Model-call latency", f"{result['inference_ms']:.3f} ms")
            b.metric("Max probability", f"{max(result['probabilities']):.1%}")
            st.caption(f"Served by {result['model_version']} · {result['backend']}. This is a model-call timing, not API latency.")
            classes = load_breast_cancer().target_names
            for name, value in zip(classes, result["probabilities"]):
                st.progress(min(1.0, max(0.0, value)), text=f"{name.capitalize()}: {value:.2%}")
            with st.expander("Raw model response (JSON)"):
                st.json(result)
            with st.expander("Model registry state at last request"):
                st.dataframe(st.session_state.get("registry_status", []), hide_index=True, use_container_width=True)
        else:
            st.info("Pick a model and run a held-out example to see prediction probabilities, latency and runtime.")
        st.subheader("Session counters")
        snapshot = st.session_state.setdefault("metrics", Metrics()).snapshot()
        cols = st.columns(2)
        cols[0].metric("Prediction requests", snapshot["total_requests"])
        cols[1].metric("Successful", snapshot["successful_predictions"])
        cols[0].metric("Failed", snapshot["failed_requests"])
        cols[1].metric("Mean request", f"{snapshot['average_latency_ms']:.2f} ms")
        st.caption("Session-local metrics: includes validation and prediction dispatch, excludes model activation, HTTP and the page. Runtime comparisons do not increment these counters.")

with tab_bench:
    st.subheader("Same random forest, different runtimes")
    st.write("The project saves a reproducible benchmark, and you can compare the two exported v2 runtimes on the current demo machine.")
    report = json.loads((ROOT / "reports" / "benchmark_results.json").read_text(encoding="utf-8"))
    saved = report["results"]["batch_1"]
    a, b, c = st.columns(3)
    a.metric("Saved scikit-learn mean", f"{saved['sklearn']['average_ms']:.2f} ms")
    b.metric("Saved ONNX mean", f"{saved['onnx']['average_ms']:.3f} ms")
    c.metric("Saved label agreement", f"{report['consistency']['label_match_rate']:.0%}")
    st.caption("Saved local Windows benchmark · 1,000 timed one-row calls after 100 warm-ups · 1 thread each. Not a cloud measurement or API latency.")
    st.divider()
    st.subheader("Live comparison")
    row = st.selectbox("Example for comparison", range(len(samples)), key="bench_row", format_func=lambda i: f"Test row {i+1:03d}")
    repeats = st.slider("Timed calls per runtime", 5, 25, 10, step=5)
    if st.button("Measure both runtimes", type="primary"):
        try:
            first = registry_for(choices[1])
            second = registry_for(choices[2])
            features = samples[row].tolist()
            predict(first, features)
            predict(second, features)
            timings = [[], []]
            for i in range(repeats):
                for index in (range(2) if i % 2 == 0 else range(1, -1, -1)):
                    output = predict((first, second)[index], features)
                    if output.model_version != "v2" or output.backend != ("sklearn", "onnx")[index] or output.fallback_used:
                        raise RuntimeError("Selected runtime unavailable")
                    timings[index].append(output.inference_ms)
            p, q = (predict(reg, features) for reg in (first, second))
            st.session_state["comparison"] = dict(sklearn=statistics.mean(timings[0]),
                onnx=statistics.mean(timings[1]), difference=max(abs(x-y) for x,y in zip(p.probabilities, q.probabilities)),
                match=p.prediction == q.prediction, row=int(row), calls=repeats)
        except Exception as exc:
            st.error(f"Comparison could not run: {type(exc).__name__}.")
    comparison = st.session_state.get("comparison")
    if comparison:
        a, b, c = st.columns(3)
        a.metric("Live scikit-learn", f"{comparison['sklearn']:.3f} ms")
        b.metric("Live ONNX", f"{comparison['onnx']:.3f} ms")
        c.metric("Same class", "Yes" if comparison["match"] else "No")
        st.caption(f"Measured row {comparison['row']+1:03d}, {comparison['calls']} calls/runtime. Maximum absolute probability difference: {comparison['difference']:.2e}. Timing reflects current shared CPU load.")
        st.bar_chart({"Runtime": ["scikit-learn", "ONNX Runtime"], "Mean latency (ms)": [comparison["sklearn"], comparison["onnx"]]}, x="Runtime", y="Mean latency (ms)", color="#C77813")

with tab_details:
    st.subheader("A real serving path")
    st.markdown("**Input validation → ModelRegistry → inference service → probabilities & timing.**")
    st.write("This UI directly imports the same registry, validation schema, prediction and metrics classes used by the FastAPI service. It does not launch a server or simulate API responses.")
    st.write("On first prediction, the original training and ONNX export scripts train the two CPU models in a temporary directory. Model loading validates the generated checksums and smoke-test probabilities. No credentials or uploaded model binaries are used.")
    st.markdown("- **v1 · Logistic regression:** StandardScaler and LogisticRegression.\n- **v2 · Random forest:** 100 trees, depth 6; sklearn or ONNX Runtime.\n- **Dataset:** deterministic stratified 80/20 split (seed 42), 455 train and 114 test rows.")
    st.markdown("[View source on GitHub](https://github.com/Ayush-Pathakk/mlserve) · [Model-serving benchmark report](https://github.com/Ayush-Pathakk/mlserve/blob/main/reports/benchmark_results.json)")
    st.caption("The API's actual request metrics are documented in the repository; browser demo counters are in-process and session-specific.")
