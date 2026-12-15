"""PlantCare AI - Streamlit dashboard.   Run:  streamlit run app.py"""
import os, logging, sys, contextlib, io

# Suppress TensorFlow console logs before any TF import.
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"          # fatal only
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
logging.getLogger("tensorflow").setLevel(logging.FATAL)
logging.getLogger("absl").setLevel(logging.FATAL)

import streamlit as st
from PIL import Image

from src.config import CONFIDENCE_WARNING, MAX_UPLOAD_MB
from src.disease_information import DISCLAIMER
from src.predict import (ImageValidationError, ModelNotAvailableError, get_predictor, model_available,
                         validate_image)
from src.chatbot import PlantCareAssistant

st.set_page_config(page_title="PlantCare AI", page_icon="🌿", layout="wide")

GREEN, RED, ORANGE = "#2e7d32", "#c62828", "#ef6c00"
st.markdown("""
<style>
.result-card{border-radius:14px;padding:18px 22px;color:white;margin-bottom:14px}
.result-card h2{margin:0 0 4px 0;color:white}
.pill{display:inline-block;padding:2px 12px;border-radius:999px;background:rgba(255,255,255,.22);
      font-weight:600;margin-right:8px}

/* Buttons - green */
.stButton > button {
  background: #2e7d32 !important;
  color: #ffffff !important;
  border: none !important;
  border-radius: 8px !important;
  font-weight: 600 !important;
  padding: 6px 16px !important;
}
.stButton > button:hover { background: #1b5e20 !important; }

/* Section cards - clean original look */
.section-card{
  background: #ffffff; border: 1px solid #e3e8e3; border-radius: 16px;
  padding: 20px 22px 18px 22px; margin-bottom: 24px;
  box-shadow: 0 2px 10px rgba(0,0,0,.06);
}
.section-title{
  font-size: 1.1rem; font-weight: 700; color: #2e7d32;
  margin: 0 0 12px 0; display:flex; align-items:center; gap:8px;
}

/* Chat section - clean original look */
.chat-section{
  border:1px solid #e0e0e0;border-radius:14px;padding:16px 18px;
  margin-top:24px;background:#fafafa;
}
.chat-title{
  font-size: 1.1rem; font-weight: 700; color: #2e7d32; margin: 20px 0 10px 0;
  display:flex; align-items:center; gap:8px;
}
.chat-hint{ font-size: .82rem; color: #6b7b6b; margin: 6px 0 4px 0; }

/* Chat messages - clean, high contrast */
.stChatMessage { background: #fafafa !important; color: #111111 !important; }
.stChatMessage > div { background: transparent !important; }
.stChatMessage p, .stChatMessage span, .stChatMessage .stMarkdown,
.stChatMessage .stMarkdown p, .stChatMessage [data-testid="stMarkdownContainer"] p {
  color: #111111 !important;
}
.stChatMessage .stAvatarContainer, .stChatMessage [data-testid="stAvatar"] {
  background: transparent !important;
}

/* Divider - thinner, less spacing */
hr, .stDivider, div[data-testid="stDivider"] {
  border: none !important;
  height: 1px !important;
  background: #e0e0e0 !important;
  margin: 10px 0 !important;
}

/* Hide Streamlit default menu/footer and help section for cleaner look */
#MainMenu {{visibility: hidden;}}
footer {{visibility: hidden;}}
header {{visibility: hidden;}}
.stHelp, .st-emotion-cache-15n0i4w, .e1xlgy2u4 { display: none !important; }
</style>
""", unsafe_allow_html=True)

ss = st.session_state
ss.setdefault("uploader_key", 0)
ss.setdefault("result", None)
ss.setdefault("file_sig", None)
ss.setdefault("chatbot", None)
ss.setdefault("chat_last_result_sig", None)


def reset():
    ss.uploader_key += 1
    ss.result = None
    ss.file_sig = None


def get_chatbot():
    if ss.chatbot is None:
        ss.chatbot = PlantCareAssistant()
    return ss.chatbot


@st.cache_resource(show_spinner=False)
def load_model():
    return get_predictor()


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("🌿 PlantCare AI")
    st.caption("CNN-based leaf disease detection")
    st.markdown("**Supported plants**\n- Tomato\n- Potato\n- Corn (Maize)")
    st.markdown("**Tips**\n- One leaf, in focus, good light\n- Plain background works best\n"
                f"- JPG / JPEG / PNG, up to {MAX_UPLOAD_MB} MB")
    st.divider()
    ready = model_available()
    st.success("Model loaded") if ready else st.error("Model not available")

st.title("🌿 PlantCare AI - Plant Disease Detection")
st.write("Upload a **Tomato, Potato or Corn** leaf photo to detect disease with the trained CNN.")

if not model_available():
    st.error("The trained model is not available, so no predictions can be made.")
    st.markdown("Train it first (see the README):\n```bash\n"
                "python -m src.data_preprocessing\npython -m src.train_cnn\n```")
    st.stop()

try:
    # Suppress TensorFlow C++ console output during model loading.
    _null = io.StringIO()
    with contextlib.redirect_stderr(_null), contextlib.redirect_stdout(_null):
        predictor = load_model()
except ModelNotAvailableError as exc:
    st.error(str(exc)); st.stop()
except Exception as exc:  # noqa: BLE001
    st.error(f"The model could not be loaded: {exc}"); st.stop()

# ------------------------------------------------------------------ main: upload (left) | result (right)
st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.markdown('<div class="section-title">📷 Leaf Image Analysis</div>', unsafe_allow_html=True)

left, right = st.columns([1, 1.15], gap="large")

with left:
    st.subheader("1. Upload leaf image")
    uploaded = st.file_uploader("Drag and drop a leaf image here", type=["jpg", "jpeg", "png"],
                                key=f"uploader_{ss.uploader_key}")
    image, error = None, None
    if uploaded is not None:
        sig = (uploaded.name, uploaded.size)
        if sig != ss.file_sig:           # a new/replaced file invalidates the previous result
            ss.file_sig, ss.result = sig, None
        try:
            image = validate_image(uploaded)
        except ImageValidationError as exc:
            error = str(exc)
    if error:
        st.error(error)
    if image is not None:
        st.image(image, caption=uploaded.name, use_container_width=True)
        b1, b2 = st.columns(2)
        detect = b1.button("🔍 Detect Disease", type="primary", use_container_width=True)
        b2.button("🗑️ Remove image", on_click=reset, use_container_width=True)
        st.caption("To replace the image, remove it or simply drop a new file.")
        if detect:
            with st.spinner("Analysing leaf with the CNN model..."):
                try:
                    ss.result = predictor.predict(uploaded)
                    # Share the CNN detection with the chatbot as conversation context.
                    cb = get_chatbot()
                    cb.set_detection_context(ss.result)
                    ss.chat_last_result_sig = ss.file_sig
                except (ImageValidationError, ModelNotAvailableError) as exc:
                    ss.result = None; st.error(str(exc))
                except Exception as exc:  # noqa: BLE001
                    ss.result = None; st.error(f"Prediction failed: {exc}")

with right:
    st.subheader("2. Diagnosis Result")
    r = ss.result
    if r is None:
        st.info("Upload an image and press **Detect Disease** to see the diagnosis here.")
    else:
        info = r["info"]
        healthy = r["healthy"]
        color = GREEN if healthy else RED
        status = "Healthy" if healthy else "Diseased"
        st.markdown(
            f"""<div class="result-card" style="background:{color}">
            <span class="pill">{'✅' if healthy else '⚠️'} {status}</span>
            <h2>{r['plant']} - {r['disease']}</h2>
            <div class="sub">Confidence: <b>{r['confidence']:.1f}%</b></div></div>""", unsafe_allow_html=True)
        st.progress(min(max(r["confidence"] / 100, 0.0), 1.0))
        if not r["reliable"]:
            st.warning(f"Low confidence (below {CONFIDENCE_WARNING:.0f}%). The image may be blurry, show "
                       "an unsupported plant or a non-leaf object. Try a clearer photo of a single leaf.")
        c1, c2, c3 = st.columns(3)
        c1.metric("Plant", r["plant"])
        c2.metric("Health status", status)
        c3.metric("Disease", r["disease"])

        tabs = st.tabs(["Symptoms", "Causes", "Prevention", "Management"])
        for tab, key in zip(tabs, ("symptoms", "causes", "prevention", "management")):
            with tab:
                for line in info[key]:
                    st.markdown(f"- {line}")
        with st.expander("Other possibilities (top 3)"):
            for t in r["top_predictions"]:
                st.write(f"{t['confidence']:.1f}% - {t['plant']}: {t['disease']}")
        st.caption(DISCLAIMER)
        st.button("🍃 Detect Another Leaf", on_click=reset, type="primary")

st.markdown('</div>', unsafe_allow_html=True)

# ------------------------------------------------------------------ chatbot section (always at bottom of page)
cb = get_chatbot()

# Sync the latest CNN detection as context (without re-sending on every rerun).
if ss.result is not None and ss.chat_last_result_sig != ss.file_sig:
    cb.set_detection_context(ss.result)
    ss.chat_last_result_sig = ss.file_sig

# Seed welcome message on first load.
if not cb.conversation.messages:
    cb.welcome()

# Light spacing before chatbox
st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

st.markdown('<div class="chat-section">', unsafe_allow_html=True)
st.markdown('<div class="chat-title">💬 PlantCare AI Assistant</div>', unsafe_allow_html=True)

# Render conversation history using native chat messages.
for m in cb.conversation.history():
    role = m["role"]
    with st.chat_message("user" if role == "user" else "assistant",
                         avatar="👨‍🌾" if role == "user" else "🌿"):
        st.markdown(m["content"])

# Suggested quick questions.
det = cb.get_detection_context()
suggs = cb.suggestions_for(det)
if suggs:
    st.markdown('<div class="chat-hint">Suggested questions:</div>', unsafe_allow_html=True)
    sg_cols = st.columns(min(3, len(suggs)))
    for i, s in enumerate(suggs):
        if sg_cols[i % len(sg_cols)].button(s, key=f"sugg_{i}", use_container_width=True):
            ss.pending_user_msg = s

# Message input.
user_msg = st.chat_input("Ask about plant health...", key="chat_input")
pending = ss.pop("pending_user_msg", None)
text_to_send = pending or (user_msg if user_msg and user_msg.strip() else None)

if text_to_send:
    with st.chat_message("user", avatar="👨‍🌾"):
        st.markdown(text_to_send)
    cb.conversation.add("user", text_to_send)

    with st.chat_message("assistant", avatar="🌿"):
        response_placeholder = st.empty()
        full = []
        for chunk in cb.stream_response(text_to_send):
            full.append(chunk)
            response_placeholder.markdown("".join(full))
        assistant_text = "".join(full)
    cb.conversation.add("assistant", assistant_text)

if not cb.available:
    st.info("To enable chat, add your NVIDIA API key to .env (see .env.example) and restart.")
elif det is None:
    st.caption("Tip: upload a leaf image and run Detect Disease so the assistant knows your "
               "plant's diagnosis.")

st.markdown('</div>', unsafe_allow_html=True)
