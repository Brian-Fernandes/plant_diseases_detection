import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from huggingface_hub import hf_hub_download

st.set_page_config(page_title="Plant Disease Detector", page_icon="🌿", layout="wide")

MODEL_REPO = "BrianFerns/plant-disease-resnet50"
MODEL_FILE = "resnet.keras"

CLASS_NAMES = [
    'Pepper__bell___Bacterial_spot', 'Pepper__bell___healthy', 'Potato___Early_blight',
    'Potato___Late_blight', 'Potato___healthy', 'Tomato_Bacterial_spot',
    'Tomato_Early_blight', 'Tomato_Late_blight', 'Tomato_Leaf_Mold',
    'Tomato_Septoria_leaf_spot', 'Tomato_Spider_mites_Two_spotted_spider_mite',
    'Tomato__Target_Spot', 'Tomato__Tomato_YellowLeaf__Curl_Virus',
    'Tomato__Tomato_mosaic_virus', 'Tomato_healthy',
]

RECOMMENDATIONS = {
    # Pepper
    "Pepper__bell___Bacterial_spot": "Remove and destroy infected leaves and plant debris. Avoid overhead watering, use disease-free seed, and rotate crops. Ask a local agronomist about a bactericide labeled for pepper.",
    "Pepper__bell___healthy": "No disease detected. Space plants for airflow, water at the base, and inspect leaves regularly.",

    # Potato
    "Potato___Early_blight": "Remove lower infected leaves, mulch to reduce soil splash, and water at the base. Ask a local agronomist about a fungicide labeled for early blight on potato, and follow the label.",
    "Potato___Late_blight": "Act quickly. Late blight spreads fast in cool, wet weather. Remove and destroy infected plants, avoid waterlogging, and contact a local agronomist promptly about a fungicide labeled for late blight.",
    "Potato___healthy": "No disease detected. Use certified seed potatoes, rotate crops, and keep monitoring, especially during wet weather.",

    # Tomato
    "Tomato_Bacterial_spot": "Remove infected leaves, avoid working among wet plants, and use disease-free seed. Ask a local agronomist about a bactericide labeled for tomato, and rotate crops.",
    "Tomato_Early_blight": "Remove affected lower leaves, improve airflow, and mulch to reduce soil splash. Ask a local agronomist about a fungicide labeled for early blight on tomato.",
    "Tomato_Late_blight": "Act quickly. Remove and destroy infected plants promptly, since late blight spreads fast in cool, wet weather. Ask a local agronomist about a fungicide labeled for late blight on tomato.",
    "Tomato_Leaf_Mold": "Improve airflow and reduce humidity, especially in greenhouses. Remove affected leaves and avoid wetting foliage. If it keeps spreading, ask a local agronomist about a fungicide labeled for leaf mold.",
    "Tomato_Septoria_leaf_spot": "Remove infected lower leaves, mulch, and water at the base. Rotate crops and ask a local agronomist about a fungicide labeled for Septoria leaf spot.",
    "Tomato_Spider_mites_Two_spotted_spider_mite": "Spray plants with water to dislodge mites and check leaf undersides. Remove heavily infested leaves. If numbers keep rising, ask a local agronomist about a miticide labeled for tomato. Natural predators also help.",
    "Tomato__Target_Spot": "Remove infected leaves, improve airflow, and avoid overhead watering. Ask a local agronomist about a fungicide labeled for target spot on tomato.",
    "Tomato__Tomato_YellowLeaf__Curl_Virus": "This is a virus, so fungicides will not help. Control whiteflies, which spread it, using insect-proof netting, yellow sticky traps, and approved insecticides. Remove severely infected plants.",
    "Tomato__Tomato_mosaic_virus": "This is a virus with no cure. Remove and destroy infected plants, wash hands and tools after handling, and avoid tobacco products near plants. Choose resistant varieties next season.",
    "Tomato_healthy": "No disease detected. Keep watering at the base, maintain good airflow, and check leaves routinely.",
}

DEFAULT_ADVICE = "No specific advice available. Consult a local agricultural extension office."

CAUTION_NOTE = (
    "**Confirm the crop first.** The model identifies the disease but does not confirm the crop, "
    "so check that the plant matches the crop named in the result before acting on the advice.\n\n"
    "**This is a guide, not a diagnosis.** Confirm with a local agricultural extension office or "
    "agronomist before spraying or removing plants.\n\n"
    "**Use treatments carefully.** Apply only products labeled for the crop and disease, follow the "
    "label directions, and follow local regulations."
)
# ---------- Styling ----------
st.markdown("""
<style>
    .hero {
        background: linear-gradient(135deg, #1b5e20 0%, #43a047 100%);
        padding: 2rem; border-radius: 16px; color: white; margin-bottom: 1.5rem;
    }
    .hero h1 { margin: 0; font-size: 2.2rem; }
    .hero p { margin: 0.5rem 0 0 0; opacity: 0.9; }
    .card {
        background: #262730; border: 1px solid #3a3b45; border-radius: 12px;
        padding: 1.25rem; box-shadow: 0 2px 8px rgba(0,0,0,0.3); color: #fafafa;
    }
    .badge {
        display: inline-block; padding: 0.25rem 0.75rem; border-radius: 999px;
        font-size: 0.85rem; font-weight: 600; color: white;
    }
    .healthy { background: #2e7d32; }
    .diseased { background: #c62828; }
</style>
""", unsafe_allow_html=True)

# ---------- Model ----------
@st.cache_resource(show_spinner="Loading model...")
def load_model():
    path = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE)
    return tf.keras.models.load_model(path)

model = load_model()

@st.cache_resource
def build_gradcam_models(_model):
    base = _model.get_layer("resnet50")
    conv_model = tf.keras.Model(base.input,
                                [base.get_layer("conv5_block3_out").output, base.output])
    return conv_model, _model.layers[2:]

conv_model, head_layers = build_gradcam_models(model)

def preprocess(image):
    arr = np.array(image.resize((224, 224)), dtype=np.float32)
    return np.expand_dims(arr, 0)

def predict(arr, model):
    probs = model.predict(arr, verbose=0)[0]
    idx = int(np.argmax(probs))
    return idx, float(probs[idx])

def gradcam(arr, class_idx):
    x_in = tf.keras.applications.resnet50.preprocess_input(tf.constant(arr))
    with tf.GradientTape() as tape:
        conv_out, feat = conv_model(x_in)
        x = feat
        for layer in head_layers:
            x = layer(x, training=False)
        loss = x[:, class_idx]
    grads = tape.gradient(loss, conv_out)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.reduce_sum(conv_out[0] * weights, axis=-1)
    cam = tf.maximum(cam, 0) / (tf.reduce_max(cam) + 1e-8)
    return tf.image.resize(cam[..., None], (224, 224))[..., 0].numpy()

def overlay(image, cam):
    import matplotlib.cm as cm
    base = np.array(image.resize((224, 224)), dtype=np.float32) / 255.0
    heat = cm.jet(cam)[..., :3]
    return np.clip(0.6 * base + 0.4 * heat, 0, 1)

def pretty(name):
    return name.replace("__", " — ").replace("_", " ")

# ---------- Header ----------
st.markdown("""
<div class="hero">
    <h1>🌿 Plant Disease Detector</h1>
    <p>Upload a leaf photo and get an instant diagnosis with suggested next steps.</p>
</div>
""", unsafe_allow_html=True)

# ---------- Layout ----------
st.markdown("""
<style>
    .block-container { padding-top: 2rem; max-width: 1100px; }
    .fixed-img img { max-height: 320px; object-fit: contain; }
</style>
""", unsafe_allow_html=True)

upload_col, result_col = st.columns([1, 1], gap="large")

with upload_col:
    st.subheader("1. Upload")
    file = st.file_uploader("Choose a leaf image", type=["jpg", "jpeg", "png"],
                            label_visibility="collapsed")
    if file:
        img = Image.open(file).convert("RGB")
        st.image(img, caption="Your leaf", width=320)

with result_col:
    st.subheader("2. Diagnosis")
    if file is None:
        st.markdown('<div class="card">Upload a leaf image to see the result here.</div>',
                    unsafe_allow_html=True)
    else:
        arr = preprocess(img)
        with st.spinner("Analyzing leaf..."):
            idx, confidence = predict(arr, model)
        label = CLASS_NAMES[idx]

        is_healthy = "healthy" in label.lower()
        badge = "healthy" if is_healthy else "diseased"
        text = "Healthy" if is_healthy else "Disease detected"

        st.markdown(f"""
        <div class="card">
            <span class="badge {badge}">{text}</span>
            <h3 style="margin: 0.75rem 0 0.25rem 0;">{pretty(label)}</h3>
        </div>
        """, unsafe_allow_html=True)

        st.progress(confidence, text=f"Confidence: {confidence:.1%}")
        st.info(RECOMMENDATIONS.get(label, DEFAULT_ADVICE))

# Grad-CAM 
if file is not None:
    st.subheader("3. Where the model looked")
    gc_col, _ = st.columns([1, 1], gap="large")
    with gc_col:
        with st.spinner("Generating heatmap... this can take a few seconds."):
            cam = gradcam(arr, idx)
        st.image(overlay(img, cam), caption="Highlighted regions drove the prediction",
                 width=320)

# ---------- Sidebar ----------
with st.sidebar:
    st.header("About")
    st.write("Identifies 15 disease and healthy classes across tomato, potato, and pepper leaves.")
    st.markdown("**Tips for best results**")
    st.write("- Use a single, well-lit leaf\n- Fill most of the frame\n- Avoid heavy blur")
    st.caption("Results are a guide. Confirm with a local expert before treating crops.")
    st.divider()
    st.subheader("Caution")
    st.warning(CAUTION_NOTE)
