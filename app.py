import streamlit as st
from rag_utils import ingest_url, answer_query

st.set_page_config(page_title="ChatWebsite AI", page_icon="🤖", layout="wide")

# ------------------ CSS ------------------
st.markdown("""
<style>
body { background-color: #0f1117; color: white; font-family: Arial, sans-serif; }
.chat-container { max-height: 70vh; overflow-y: auto; padding: 1rem; border-radius: 12px; background-color: #1a1c24; display: flex; flex-direction: column; }
.stChatMessage { padding: 0.8rem 1rem; border-radius: 1rem; margin-bottom: 0.5rem; max-width: 70%; word-wrap: break-word; }
.user { background-color: #2563eb; color: white; text-align: right; margin-left: auto; }
.bot { background-color: #374151; color: white; text-align: left; margin-right: auto; }
.stFileUploader > div, .stTextInput > div > div > input { background-color: #1f2937; color: white; border-radius: 8px; padding: 0.5rem; }
.stButton>button { background-color: #2563eb; color: white; border-radius: 8px; padding: 0.5rem 1rem; margin-top: 4px;}
.stButton>button:hover { background-color: #1e40af; }
.info-panel { background-color: #1f2937; padding: 1rem; border-radius: 12px; max-height: 70vh; overflow-y: auto; }
.chat-input-container { position: sticky; bottom: 0; width: 100%; padding-top: 0.5rem; background-color: #0f1117; }
</style>
""", unsafe_allow_html=True)

# ------------------ Session State ------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "db" not in st.session_state:
    st.session_state.db = None
if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []
if "urls" not in st.session_state:
    st.session_state.urls = []

# ------------------ Layout ------------------
left_col, right_col = st.columns([3, 1])

# ---------- Left Chat Panel ----------
with left_col:
    st.markdown("### 💬 ChatWebsite AI")
    chat_container = st.container()

    # Display messages
    with chat_container:
        for msg in st.session_state.messages:
            css_class = "user" if msg["role"] == "user" else "bot"
            st.markdown(f"<div class='stChatMessage {css_class}'>{msg['content']}</div>", unsafe_allow_html=True)

    # ---------- Input Section ----------
    st.markdown("<div class='chat-input-container'>", unsafe_allow_html=True)
    api_key = st.text_input("Enter you OpenAI API key", type="password")
    url_input = st.text_input("Enter a website URL")
    user_input = st.text_input("Type in your question here...")
    process_clicked = st.button("Send / Process")
    st.markdown("</div>", unsafe_allow_html=True)

    # ---------- Handle URL ----------
    if url_input and api_key and process_clicked:
        with st.spinner("Processing URL..."):
            db = ingest_url(url_input, api_key)
            st.session_state.db = db
            st.session_state.urls.append(url_input)
            st.session_state.messages.append({
                "role": "assistant",
                "content": f"✅ URL processed: {url_input}"
            })

    # ---------- Handle Query ----------
    if user_input and api_key and process_clicked:
        if st.session_state.db is None:
            st.warning("⚠️ Please enter a URL first.")
        else:
            st.session_state.messages.append({"role": "user", "content": user_input})
            with st.spinner("💭 Thinking..."):
                try:
                    response = answer_query(st.session_state.db, user_input, api_key)
                except Exception as e:
                    response = f"❌ Error: {e}"
            st.session_state.messages.append({"role": "assistant", "content": response})

    # Refresh chat
    with chat_container:
        for msg in st.session_state.messages:
            css_class = "user" if msg["role"] == "user" else "bot"
            st.markdown(f"<div class='stChatMessage {css_class}'>{msg['content']}</div>", unsafe_allow_html=True)
