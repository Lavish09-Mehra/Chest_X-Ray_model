from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

# ---------------------------------------------------------------------------
# Configuration — must match how the model was trained
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "chest_xray_cnn(1).keras"
DEFAULT_LABELS = ["NORMAL", "PNEUMONIA"]
IMG_SIZE = (180, 180)  # model input: (180, 180, 1) grayscale

st.set_page_config(page_title="Chest X-ray Classifier", page_icon="🫁", layout="wide")


# ---------------------------------------------------------------------------
# Model loading (cached so it is loaded only once)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model…")
def load_model(model_path: str):
    import keras

    return keras.models.load_model(model_path)


def preprocess(image: Image.Image) -> tuple[np.ndarray, Image.Image]:
    """Convert an uploaded image to the model's expected input tensor."""
    gray = image.convert("L").resize(IMG_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.float32)  # 0–255; model has Rescaling(1/255)
    tensor = arr.reshape(1, IMG_SIZE[1], IMG_SIZE[0], 1)
    return tensor, gray


# ---------------------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------------------
model_path = str(DEFAULT_MODEL_PATH)
labels = DEFAULT_LABELS

st.title("🫁 Chest X-ray Classifier")
st.write("Upload a chest X-ray image to get a prediction from the CNN model.")

if not Path(model_path).is_file():
    st.error(f"Model file not found: `{model_path}`")
    st.stop()

uploaded = st.file_uploader(
    "Upload a chest X-ray (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"]
)

if uploaded is not None:
    try:
        image = Image.open(uploaded)
        image.load()
    except (UnidentifiedImageError, OSError):
        st.error("Could not read that file. Please upload a valid image.")
        st.stop()

    tensor, gray = preprocess(image)

    left, right = st.columns([1, 1], gap="large")

    with left:
        st.subheader("Input image")
        tab_orig, tab_proc = st.tabs(["Original", "Model input (180×180 gray)"])
        with tab_orig:
            st.image(image, use_container_width=True)
        with tab_proc:
            st.image(gray, caption="Preprocessed", width=280)

    with right:
        st.subheader("Prediction")
        try:
            model = load_model(model_path)
        except Exception as exc:  # e.g. missing TensorFlow/Keras, corrupt model
            st.error(
                "Failed to load the model. Make sure `tensorflow` (or `keras` "
                f"with a backend) is installed.\n\nDetails: {exc}"
            )
            st.stop()

        if model.input_shape[-1] != 1:
            st.error(
                f"Unexpected model input shape {model.input_shape}; expected "
                "(*, 180, 180, 1)."
            )
            st.stop()

        with st.spinner("Running prediction…"):
            probs = model.predict(tensor, verbose=0)[0]

        if len(probs) != len(labels):
            st.error(
                f"Model returned {len(probs)} outputs but {len(labels)} labels "
                "were provided."
            )
            st.stop()

        top_idx = int(np.argmax(probs))
        confidence = float(probs[top_idx]) * 100

        st.metric("Predicted class", labels[top_idx])
        st.metric("Confidence", f"{confidence:.1f}%")

        st.write("**Class probabilities**")
        for i in np.argsort(probs)[::-1]:
            pct = float(probs[i]) * 100
            st.progress(min(max(float(probs[i]), 0.0), 1.0), text=f"{labels[i]}: {pct:.2f}%")

        st.divider()
        st.caption(
            "⚠️ For educational / demo purposes only. This tool is not a "
            "medical device and must not be used for clinical diagnosis."
        )
else:
    st.info("Upload an image above to get started.")
