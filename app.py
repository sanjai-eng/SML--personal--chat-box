
import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ------------------------------------------------------------
# MPD-AI | Personal AI Assistant
# ------------------------------------------------------------
MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"

st.set_page_config(
    page_title="MPD-AI | Personal AI",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

# High-contrast theme: bright white text, dark surfaces, clear accents.
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

    :root {
        --mpd-bg: #0b1120;
        --mpd-panel: #121d32;
        --mpd-panel-2: #172640;
        --mpd-border: #344767;
        --mpd-text: #ffffff;
        --mpd-muted: #d1dced;
        --mpd-cyan: #45d6e8;
        --mpd-violet: #a78bfa;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', Arial, sans-serif !important;
    }

    .stApp {
        background:
            radial-gradient(ellipse at 15% 0%, rgba(69, 214, 232, 0.12), transparent 34%),
            radial-gradient(ellipse at 90% 10%, rgba(167, 139, 250, 0.13), transparent 30%),
            var(--mpd-bg);
        color: var(--mpd-text) !important;
    }

    /* Main content width and top spacing */
    .block-container {
        max-width: 1180px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* Make ordinary Streamlit text highly readable */
    p, li, label, .stMarkdown, .stText, [data-testid="stCaptionContainer"],
    [data-testid="stMetricLabel"], [data-testid="stMetricValue"] {
        color: var(--mpd-text) !important;
    }

    h1, h2, h3, h4, h5, h6 {
        color: #ffffff !important;
        font-weight: 800 !important;
        letter-spacing: -0.025em;
    }

    [data-testid="stCaptionContainer"] p,
    .stCaption, small {
        color: var(--mpd-muted) !important;
        font-weight: 500 !important;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #111c30 0%, #0d1728 100%);
        border-right: 1px solid var(--mpd-border);
    }
    [data-testid="stSidebar"] * {
        color: #ffffff !important;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #e7eef9 !important;
    }

    /* Hero header */
    .mpd-hero {
        background: linear-gradient(120deg, #172b49 0%, #20284b 55%, #30265b 100%);
        border: 1px solid #52668c;
        border-radius: 24px;
        padding: 1.7rem 1.8rem;
        margin-bottom: 1.4rem;
        box-shadow: 0 18px 50px rgba(0, 0, 0, 0.24);
    }
    .mpd-kicker {
        color: #8feaf3 !important;
        font-size: 0.78rem;
        font-weight: 900;
        letter-spacing: 0.18em;
        text-transform: uppercase;
        margin-bottom: 0.55rem;
    }
    .mpd-title {
        color: #ffffff !important;
        font-size: clamp(2.4rem, 5vw, 4rem);
        line-height: 1.05;
        font-weight: 900;
        letter-spacing: -0.055em;
        margin: 0;
    }
    .mpd-subtitle {
        color: #e5edfa !important;
        font-size: 1.05rem;
        font-weight: 600;
        line-height: 1.65;
        margin-top: 0.7rem;
        max-width: 720px;
    }
    .mpd-status {
        display: inline-block;
        margin-top: 1.1rem;
        background: #123d3b;
        border: 1px solid #39c9ad;
        color: #cafff2 !important;
        padding: 0.42rem 0.8rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 800;
        letter-spacing: 0.04em;
    }

    /* Section heading and info panels */
    .mpd-section-title {
        color: #ffffff !important;
        font-size: 1.2rem;
        font-weight: 900;
        margin: 1.1rem 0 0.65rem 0;
    }
    .mpd-info-card {
        background: #14223a;
        border: 1px solid #3a5074;
        border-radius: 16px;
        padding: 1rem 1.1rem;
        min-height: 104px;
    }
    .mpd-info-label {
        color: #bcd0eb !important;
        font-size: 0.75rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.1em;
    }
    .mpd-info-value {
        color: #ffffff !important;
        font-size: 1.05rem;
        font-weight: 800;
        margin-top: 0.35rem;
    }

    /* Chat messages: readable text on distinct surfaces */
    [data-testid="stChatMessage"] {
        border: 1px solid #405576 !important;
        border-radius: 18px !important;
        padding: 1rem 1.1rem !important;
        margin-bottom: 0.9rem !important;
        background: #15233a !important;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.16);
    }
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li,
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] strong {
        color: #ffffff !important;
        font-size: 1rem !important;
        line-height: 1.75 !important;
    }
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] strong {
        font-weight: 800 !important;
    }

    /* Text input and chat input */
    [data-testid="stChatInput"] {
        background: #14223a !important;
        border: 1px solid #526b92 !important;
        border-radius: 18px !important;
    }
    [data-testid="stChatInput"] textarea,
    .stTextInput input,
    .stTextArea textarea {
        color: #ffffff !important;
        background: #101c30 !important;
        caret-color: #45d6e8 !important;
        font-weight: 600 !important;
    }
    [data-testid="stChatInput"] textarea::placeholder,
    .stTextInput input::placeholder,
    .stTextArea textarea::placeholder {
        color: #c2cee0 !important;
        opacity: 1 !important;
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(100deg, #20b8cc 0%, #7165dd 100%) !important;
        color: #ffffff !important;
        border: 1px solid #8cebf2 !important;
        border-radius: 12px !important;
        min-height: 2.8rem;
        font-weight: 800 !important;
        letter-spacing: 0.01em;
        box-shadow: 0 7px 18px rgba(32, 184, 204, 0.16);
    }
    .stButton > button:hover {
        border-color: #ffffff !important;
        filter: brightness(1.12);
    }
    .stButton > button p {
        color: #ffffff !important;
        font-weight: 800 !important;
    }

    /* Slider, select and other controls */
    [data-testid="stSlider"] label,
    [data-testid="stSelectbox"] label,
    [data-testid="stNumberInput"] label {
        color: #ffffff !important;
        font-weight: 800 !important;
    }
    [data-baseweb="select"] > div {
        background: #101c30 !important;
        border-color: #526b92 !important;
        color: #ffffff !important;
    }
    [data-baseweb="select"] * {
        color: #ffffff !important;
    }
    [data-testid="stAlert"] {
        border-radius: 14px !important;
        font-weight: 600 !important;
    }

    /* Dividers and focus visibility */
    hr {
        border-color: #344767 !important;
    }
    *:focus-visible {
        outline: 2px solid #45d6e8 !important;
        outline-offset: 2px !important;
    }

    /* Remove excess Streamlit header gap */
    header[data-testid="stHeader"] {
        background: transparent;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def load_model():
    """Download the small instruction model once and reuse it."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID)
    model.to(device)
    model.eval()
    return tokenizer, model, device


def generate_reply(tokenizer, model, device, conversation, max_new_tokens):
    """Generate an answer from the last few chat messages."""
    messages = [
        {
            "role": "system",
            "content": (
                "You are MPD-AI, a"
                " helpful personal AI assistant. "
                "Give clear, accurate, beginner-friendly answers. "
                "Use short headings and bullet points when useful. "
                "When unsure, say so. Never claim to know personal information "
                "unless the user has provided it in this conversation."
            ),
        }
    ]
    messages.extend(conversation[-8:])

    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(device)

    input_length = inputs["input_ids"].shape[-1]

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id,
        )

    new_tokens = output[0][input_length:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


# ------------------------------------------------------------
# Header
# ------------------------------------------------------------
st.markdown(
    """
    <section class="mpd-hero">
        <div class="mpd-kicker">PERSONAL AI WORKSPACE</div>
        <div class="mpd-title">MPD-AI</div>
        <div class="mpd-subtitle">
            Your personal AI assistant. Ask questions, explore ideas,
            and build your own AI workspace.
        </div>
        <div class="mpd-status">SYSTEM READY · LOCAL INFERENCE</div>
    </section>
    """,
    unsafe_allow_html=True,
)

# Session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar settings
with st.sidebar:
    st.markdown("## MPD-AI CONTROL PANEL")
    st.markdown("---")
    st.markdown("### MODEL INFORMATION")
    st.write("**Model:** SmolLM2 135M Instruct")
    st.write(
        "**Runtime:** "
        + ("CUDA GPU" if torch.cuda.is_available() else "CPU")
    )
    st.write("**Framework:** PyTorch + Transformers")
    st.markdown("---")
    st.markdown("### RESPONSE SETTINGS")
    max_new_tokens = st.slider(
        "Response length",
        min_value=40,
        max_value=220,
        value=120,
        step=20,
        help="Higher values allow longer answers but may take more time on a CPU.",
    )
    st.markdown("---")
    if st.button("CLEAR CHAT HISTORY", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.caption(
        "First launch requires an internet connection to download the model. "
        "After it is cached, the model can be loaded from the local cache."
    )

# Quick status cards
col1, col2, col3 = st.columns(3)
with col1:
    st.markdown(
        """
        <div class="mpd-info-card">
            <div class="mpd-info-label">AI MODEL</div>
            <div class="mpd-info-value">SmolLM2 · 135M</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col2:
    st.markdown(
        """
        <div class="mpd-info-card">
            <div class="mpd-info-label">PROCESSING</div>
            <div class="mpd-info-value">CPU / GPU Auto</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col3:
    st.markdown(
        f"""
        <div class="mpd-info-card">
            <div class="mpd-info-label">CHAT MESSAGES</div>
            <div class="mpd-info-value">{len(st.session_state.messages)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown('<div class="mpd-section-title">CHAT WITH MPD-AI</div>', unsafe_allow_html=True)
st.write("Type a question below. Your conversation will appear in this area.")

# Welcome panel when no messages exist
if not st.session_state.messages:
    st.markdown(
        """
        <div class="mpd-info-card">
            <div class="mpd-info-value">Welcome to MPD-AI</div>
            <p style="color:#e3edf9 !important; font-weight:600; line-height:1.7;">
                Your assistant is ready. Start with a question, ask for an
                explanation, or use one of the example prompts below.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    example_cols = st.columns(3)
    examples = [
        "Explain artificial intelligence in simple words.",
        "Give me a beginner Python learning plan.",
        "What is a large language model?",
    ]
    for index, example in enumerate(examples):
        with example_cols[index]:
            if st.button(
                ["LEARN ABOUT AI", "LEARN PYTHON", "EXPLORE LLMs"][index],
                use_container_width=True,
                key=f"example_{index}",
            ):
                st.session_state.pending_prompt = example
                st.rerun()

# Render chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Handle either a quick example or typed chat prompt
typed_prompt = st.chat_input("TYPE YOUR QUESTION TO MPD-AI...")
prompt = typed_prompt or st.session_state.pop("pending_prompt", None)

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Loading MPD-AI model..."):
                tokenizer, model, device = load_model()
            with st.spinner("MPD-AI is preparing your answer..."):
                answer = generate_reply(
                    tokenizer,
                    model,
                    device,
                    st.session_state.messages,
                    max_new_tokens,
                )

            if not answer:
                answer = (
                    "I could not prepare a response this time. "
                    "Please try asking your question in a different way."
                )

            st.markdown(answer)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer}
            )
            st.rerun()

        except Exception as exc:
            st.error(
                "MPD-AI could not load or run the model. "
                "Check your internet connection on the first launch, "
                "then review the error details below."
            )
            st.exception(exc)
