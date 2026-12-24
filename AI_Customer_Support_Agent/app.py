import streamlit as st
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.workflow import CustomerSupportWorkflow


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Customer Support",
    page_icon="🤖",
    layout="wide"
)


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #f5f7fb;
}

.main-title {
    font-size: 35px;
    font-weight: 700;
    color: #172554;
}

.subtitle {
    color: #64748b;
    font-size: 16px;
}

[data-testid="stChatMessage"] {
    background-color: white;
    border-radius: 12px;
    padding: 15px;
    margin-bottom: 12px;
}

[data-testid="stSidebar"] {
    background-color: #172554;
}

[data-testid="stSidebar"] * {
    color: white;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# SESSION STATE
# ==========================================

if "agent" not in st.session_state:
    st.session_state.agent = CustomerSupportWorkflow()

if "messages" not in st.session_state:
    st.session_state.messages = []


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🤖 Support AI")

    st.write("Your intelligent customer support assistant.")

    st.divider()

    st.subheader("Support Topics")

    st.markdown("""
    - 📦 Order Tracking
    - 💰 Refund Requests
    - 🚚 Delivery Information
    - 💳 Payment Issues
    - 🔄 Returns
    """)

    st.divider()

    st.subheader("AI Information")

    st.write("Model: Llama 3.2 1B")
    st.write("Framework: LangChain + LangGraph")
    st.write("Knowledge Base: FAISS")
    st.write("Embeddings: Sentence Transformers")
    st.write("Interface: Streamlit")

    st.divider()

    if st.button("🗑️ Clear Conversation", use_container_width=True):

        st.session_state.messages = []
        st.session_state.agent = CustomerSupportWorkflow()

        st.rerun()


# ==========================================
# MAIN HEADER
# ==========================================

st.markdown(
    '<div class="main-title">Customer Support Assistant</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Ask questions about orders, payments, refunds and deliveries.</div>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# WELCOME MESSAGE
# ==========================================

if not st.session_state.messages:

    st.info(
        "👋 Welcome! I'm your AI customer support assistant. "
        "How can I help you today?"
    )

    st.markdown("### Suggested Questions")

    col1, col2 = st.columns(2)

    with col1:

        if st.button("How many days for a refund?"):
            st.session_state.pending_question = (
                "How many days do I have to request a refund?"
            )

        if st.button("What happens if payment fails?"):
            st.session_state.pending_question = (
                "What happens if my payment fails?"
            )

    with col2:

        if st.button("How long does delivery take?"):
            st.session_state.pending_question = (
                "How long does standard delivery take?"
            )

        if st.button("Do you offer international shipping?"):
            st.session_state.pending_question = (
                "Do you provide free international shipping?"
            )


# ==========================================
# DISPLAY CHAT HISTORY
# ==========================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ==========================================
# CHAT INPUT
# ==========================================

question = st.chat_input("Type your message here...")

if "pending_question" in st.session_state:

    question = st.session_state.pending_question

    del st.session_state.pending_question


if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("AI is thinking..."):

            try:

                answer = st.session_state.agent.chat(question)

                st.markdown(answer)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as error:

                st.error(f"Something went wrong: {error}")


# ==========================================
# TEXT VISIBILITY FIX
# ==========================================

st.markdown("""
<style>

h1, h2, h3, h4 {
    color: #172554 !important;
}

[data-testid="stChatMessage"] {
    background-color: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
}

[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li,
[data-testid="stChatMessage"] span,
[data-testid="stChatMessage"] .stMarkdown {
    color: #1E293B !important;
}

.stMarkdown p {
    color: #334155;
}

[data-testid="stChatInput"] textarea {
    color: #172554 !important;
    background-color: #FFFFFF !important;
}

[data-testid="stSidebar"] {
    background-color: #172554 !important;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #64748B !important;
    opacity: 1 !important;
}

</style>
""", unsafe_allow_html=True)
