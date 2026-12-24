"""Streamlit dashboard for local face analysis."""

import time

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image, UnidentifiedImageError

from config import MODEL_DIR, SFACE_MODEL_PATH, YUNET_MODEL_PATH
from database.db_manager import Database
from detection.face_detector import FaceDetector
from detection.inference import FacePipeline, annotate_frame
from models.face_recognition import FaceRecognitionModel


st.set_page_config(page_title="Face Analysis CNN", page_icon="◉", layout="wide")
st.markdown("""
<style>
  .stApp { background: #f4f7fb; }
  [data-testid="stSidebar"] { background: #10233f; }
  [data-testid="stSidebar"] * { color: #eef4ff; }
  .hero { padding: 1.5rem 1.8rem; border-radius: 16px; color: white;
          background: linear-gradient(120deg,#10233f,#176b87); margin-bottom: 1rem; }
  .disclaimer { padding: .8rem 1rem; background: #fff6db; border-left: 4px solid #e6a700;
          border-radius: 5px; color: #614a00; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def database():
    return Database()


@st.cache_resource
def pipeline():
    return FacePipeline(database())


def pipeline_or_error():
    try:
        return pipeline(), None
    except (FileNotFoundError, RuntimeError, cv2.error, ImportError, OSError, ValueError) as error:
        return None, str(error)


def render_disclaimer():
    st.markdown(
        '<div class="disclaimer"><b>Important:</b> Age is approximate; expression labels are '
        'not a reliable measure of someone’s internal state. Identity matches are thresholded '
        'similarities, not certainty. Models may perform unevenly across people and conditions. '
        'This demo stores identity embeddings and non-image detection events locally; webcam '
        'frames are not saved.</div>',
        unsafe_allow_html=True,
    )


def read_uploaded_image(upload):
    try:
        image = Image.open(upload).convert("RGB")
        return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise ValueError("The uploaded file is not a readable image.") from error


def record_results(db, results):
    for result in results:
        db.record_detection(
            result["identity"], result["similarity"], result["age"],
            result["expression"], result["expression_confidence"],
        )


def render_header():
    st.markdown(
        '<div class="hero"><h1>◉ Face Analysis CNN</h1>'
        '<p>Local face detection, opt-in identity matching, approximate age and expression analysis.</p></div>',
        unsafe_allow_html=True,
    )
    render_disclaimer()


def dashboard(db):
    render_header()
    identities = db.identities()
    history = db.detection_history()
    engine, error = pipeline_or_error()
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Faces logged", db.detection_count())
    col2.metric("Registered identities", len(identities))
    col3.metric("Model weights", f"{sum(p.is_file() for p in (YUNET_MODEL_PATH, SFACE_MODEL_PATH))}/2 core")
    col4.metric("Webcam pipeline", "Ready" if engine else "Not ready")
    st.subheader("Project overview")
    st.write(
        "This application uses OpenCV Zoo YuNet for face detection and SFace embeddings for "
        "opt-in local identity matching. Separate Keras CNNs estimate age and classify seven "
        "facial-expression categories once you train them on the documented datasets."
    )
    st.caption("No webcam video or uploaded face image is retained. Only enrolled embeddings and detection metadata are stored in SQLite.")
    st.subheader("Current runtime status")
    if engine:
        st.dataframe(pd.DataFrame([{"Component": key, "Status": value}
                                   for key, value in engine.model_status.items()]), hide_index=True)
    else:
        st.warning(f"Analysis engine not ready: {error}")
    if history:
        st.subheader("Recent events")
        st.dataframe(pd.DataFrame(history[:10]), hide_index=True, use_container_width=True)


def live_detection(db):
    render_header()
    st.header("Live detection")
    st.caption("Allow camera access in your browser. Select START in the video control to begin; frames are processed locally and not saved.")
    engine, error = pipeline_or_error()
    if engine is None:
        st.error(f"Cannot start live detection: {error}")
        return
    try:
        from streamlit_webrtc import RTCConfiguration, WebRtcMode, VideoProcessorBase, webrtc_streamer
    except ImportError as error:
        st.error(f"Live video dependency is unavailable: {error}")
        return

    class Processor(VideoProcessorBase):
        def __init__(self):
            self.last_event = 0.0
            self.frame_count = 0
            self.started_at = time.monotonic()

        def recv(self, frame):
            image = frame.to_ndarray(format="bgr24")
            results, _ = engine.analyze(image)
            self.frame_count += 1
            now = time.monotonic()
            if now - self.last_event >= 5:
                record_results(db, results)
                self.last_event = now
            annotated = annotate_frame(image, results)
            fps = self.frame_count / max(now - self.started_at, 1e-6)
            cv2.putText(annotated, f"FPS {fps:.1f}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 255, 255), 2, cv2.LINE_AA)
            return frame.from_ndarray(annotated, format="bgr24")

    webrtc_streamer(
        key="live-face-analysis",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}),
        video_processor_factory=Processor,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )


def registration(db):
    render_header()
    st.header("Face registration")
    st.warning("Only register people who have explicitly consented. Enrolled face embeddings are biometric data; delete records when no longer needed.")
    name = st.text_input("Person's name", max_chars=100)
    uploads = st.file_uploader("Upload one or more face images", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
    capture = st.camera_input("Or capture a registration image")
    if st.button("Register face samples", type="primary"):
        files = list(uploads or [])
        if capture:
            files.append(capture)
        if not name.strip():
            st.error("Enter a name before registering.")
        elif not files:
            st.error("Upload or capture at least one image.")
        else:
            try:
                detector = FaceDetector(YUNET_MODEL_PATH)
                recognizer = FaceRecognitionModel(SFACE_MODEL_PATH)
                count = 0
                for file in files:
                    image = read_uploaded_image(file)
                    faces = detector.detect(image)
                    if len(faces) != 1:
                        st.warning(f"{file.name}: expected one visible face, found {len(faces)}; skipped.")
                        continue
                    db.register_embedding(name, recognizer.embedding(image, faces[0]))
                    count += 1
                if count:
                    st.success(f"Registered {count} face sample(s) for {name.strip()}.")
                else:
                    st.error("No valid single-face images were registered.")
            except (FileNotFoundError, ValueError, cv2.error) as error:
                st.error(str(error))
    st.subheader("Registered identities")
    identities = db.identities()
    if identities:
        for identity in identities:
            col1, col2, col3 = st.columns([3, 2, 1])
            col1.write(identity["name"])
            col2.caption(f'{identity["samples"]} embedding(s)')
            if col3.button("Delete", key=f'delete-{identity["id"]}'):
                db.delete_identity(identity["id"])
                st.rerun()
    else:
        st.info("No identities registered yet.")


def image_analysis(db):
    render_header()
    st.header("Image analysis")
    upload = st.file_uploader("Choose a JPG or PNG image", type=["jpg", "jpeg", "png"])
    if upload is None:
        return
    try:
        image = read_uploaded_image(upload)
    except ValueError as error:
        st.error(str(error))
        return
    st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption="Uploaded image", use_container_width=True)
    if st.button("Analyze image", type="primary"):
        engine, error = pipeline_or_error()
        if engine is None:
            st.error(error)
            return
        try:
            results, elapsed = engine.analyze(image)
            if not results:
                st.info("No faces detected. Try a clear, front-facing image with good lighting.")
                return
            record_results(db, results)
            st.image(cv2.cvtColor(annotate_frame(image, results), cv2.COLOR_BGR2RGB),
                     caption=f"{len(results)} face(s) · {elapsed:.1f} ms", use_container_width=True)
            rows = []
            for result in results:
                rows.append({
                    "Identity": result["identity"],
                    "Identity similarity": f'{result["similarity"]:.1%}',
                    "Approximate age": f'~{result["age"]:.0f}' if result["age"] is not None else "Unavailable (train age model)",
                    "Expression": result["expression"] or "Unavailable (train expression model)",
                    "Expression score": f'{result["expression_confidence"]:.1%}' if result["expression_confidence"] is not None else "—",
                })
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            st.caption("Identity percentages are cosine similarities; expression scores are softmax outputs and are not calibrated probabilities. No age-confidence score is available.")
        except (ValueError, cv2.error) as error:
            st.error(f"Analysis failed: {error}")


def analytics(db):
    render_header()
    st.header("Analytics")
    rows = db.detection_history()
    identities = db.identities()
    col1, col2 = st.columns(2)
    col1.metric("Events recorded", len(rows))
    col2.metric("Enrolled identities", len(identities))
    if not rows:
        st.info("Analytics will appear after image analyses or live detections. No imagery is stored.")
        return
    frame = pd.DataFrame(rows)
    frame["detected_at"] = pd.to_datetime(frame["detected_at"], errors="coerce")
    expressions = frame.dropna(subset=["expression"])
    if not expressions.empty:
        st.plotly_chart(px.histogram(expressions, x="expression", title="Expression label counts"), use_container_width=True)
    ages = frame.dropna(subset=["age_estimate"])
    if not ages.empty:
        st.plotly_chart(px.histogram(ages, x="age_estimate", nbins=20, title="Approximate age estimates"), use_container_width=True)
    st.plotly_chart(px.histogram(frame, x="identity_name", title="Recognition outcomes"), use_container_width=True)
    st.caption("These are counts of recorded model outputs, not population-level measurements or validated demographics.")
    st.dataframe(frame, hide_index=True, use_container_width=True)


def model_performance():
    render_header()
    st.header("Model performance")
    st.info("Scores are shown only after running training/evaluation on your local datasets. No example or fabricated scores are supplied.")
    for name in ("emotion_evaluation.json", "age_evaluation.json", "face_recognition_evaluation.json"):
        path = MODEL_DIR / name
        st.subheader(name.replace("_", " ").removesuffix(".json").title())
        if not path.is_file():
            st.caption("Not measured yet. See README for the evaluation command.")
            continue
        try:
            import json
            with path.open(encoding="utf-8") as file:
                report = json.load(file)
            st.json({key: value for key, value in report.items() if key != "history"})
            history = report.get("history")
            if history:
                history_frame = pd.DataFrame(history).rename_axis("epoch").reset_index()
                available = [column for column in ("loss", "val_loss", "accuracy", "val_accuracy", "mae", "val_mae")
                             if column in history_frame]
                if available:
                    st.plotly_chart(px.line(history_frame, x="epoch", y=available,
                                            title="Training and validation curves"), use_container_width=True)
        except (ValueError, OSError) as error:
            st.error(f"Could not read report {path.name}: {error}")
    confusion = MODEL_DIR / "emotion_confusion_matrix.png"
    if confusion.is_file():
        st.image(str(confusion), caption="Held-out expression confusion matrix")
    for curve in ("emotion_training_curves.png", "age_training_curves.png"):
        path = MODEL_DIR / curve
        if path.is_file():
            st.image(str(path), caption=curve.replace("_", " ").removesuffix(".png").title())


db = database()
page = st.sidebar.radio("Navigation", [
    "Dashboard", "Live Detection", "Face Registration", "Image Analysis", "Analytics", "Model Performance",
])
if page == "Dashboard":
    dashboard(db)
elif page == "Live Detection":
    live_detection(db)
elif page == "Face Registration":
    registration(db)
elif page == "Image Analysis":
    image_analysis(db)
elif page == "Analytics":
    analytics(db)
else:
    model_performance()
