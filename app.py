
import streamlit as st
import os
import io
import hashlib
import numpy as np
import PyPDF2

from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from google import genai


# ==========================================================
# 1. PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Chat Your PDFs",
    page_icon="📚",
    layout="wide"
)

load_dotenv()

API_KEY = os.getenv("GOOGLE_API_KEY")
CHAT_MODEL = "gemini-3.5-flash-lite"


# ==========================================================
# 2. SESSION STATE INITIALIZATION
# ==========================================================

defaults = {
    "messages": [],
    "chunks": [],
    "embeddings": None,
    "processed_signature": None,
    "processed_files": [],
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==========================================================
# 3. API KEY VALIDATION
# ==========================================================

st.title("📚 Chat Your PDFs")

st.markdown(
    "Upload multiple PDF documents and have an interactive "
    "conversation with their contents."
)

if not API_KEY:
    st.error(
        "Google API key not found. Please add GOOGLE_API_KEY "
        "to your .env file."
    )
    st.stop()


# ==========================================================
# 4. INITIALIZE GEMINI MODELS
# ==========================================================

@st.cache_resource
def get_embedding_model(api_key):
    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key
    )


@st.cache_resource
def get_chat_client(api_key):
    return genai.Client(api_key=api_key)


embedding_model = get_embedding_model(API_KEY)
chat_client = get_chat_client(API_KEY)


# ==========================================================
# 5. HELPER FUNCTIONS
# ==========================================================

def calculate_file_signature(files):
    """Generate a signature for the currently uploaded PDFs."""

    file_details = []

    for file in files:
        file_hash = hashlib.sha256(
            file.getvalue()
        ).hexdigest()

        file_details.append(
            f"{file.name}:{file_hash}"
        )

    combined = "|".join(file_details)

    return hashlib.sha256(
        combined.encode("utf-8")
    ).hexdigest()


def extract_pdf_text(file):
    """Extract text from a PDF file."""

    pdf_reader = PyPDF2.PdfReader(
        io.BytesIO(file.getvalue())
    )

    extracted_text = ""

    for page in pdf_reader.pages:
        page_text = page.extract_text()

        if page_text:
            extracted_text += page_text + "\n"

    return extracted_text, len(pdf_reader.pages)


def split_text(text, source_name):
    """Split PDF text into smaller chunks."""

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    text_chunks = splitter.split_text(text)

    return [
        {
            "text": chunk,
            "source": source_name
        }
        for chunk in text_chunks
    ]


def generate_embeddings(chunks):
    """Generate embeddings in batches."""

    all_vectors = []

    batch_size = 64

    for start in range(0, len(chunks), batch_size):

        batch = chunks[start:start + batch_size]

        batch_texts = [
            chunk["text"] for chunk in batch
        ]

        vectors = embedding_model.embed_documents(
            batch_texts
        )

        all_vectors.extend(vectors)

    return np.asarray(
        all_vectors,
        dtype=np.float32
    )


def retrieve_relevant_chunks(question, previous_messages, top_k=5):
    """Retrieve relevant PDF chunks using cosine similarity."""

    # Include recent user questions to understand follow-ups.
    recent_questions = [
        message["content"]
        for message in previous_messages[-6:]
        if message["role"] == "user"
    ]

    retrieval_query = "\n".join(
        recent_questions + [question]
    )

    question_vector = np.asarray(
        embedding_model.embed_query(retrieval_query),
        dtype=np.float32
    )

    document_vectors = st.session_state.embeddings

    question_norm = np.linalg.norm(question_vector)

    if question_norm == 0:
        raise ValueError("Could not generate a valid question embedding.")

    document_norms = np.linalg.norm(
        document_vectors,
        axis=1
    )

    similarities = np.dot(
        document_vectors,
        question_vector
    ) / (
        document_norms * question_norm + 1e-10
    )

    top_indices = np.argsort(similarities)[-top_k:][::-1]

    results = []

    for index in top_indices:
        results.append(
            st.session_state.chunks[index]
        )

    return results


def build_conversation_history(messages):
    """Format recent chat history for the Gemini prompt."""

    recent_messages = messages[-6:]

    if not recent_messages:
        return "No previous conversation."

    history = []

    for message in recent_messages:

        role = (
            "User"
            if message["role"] == "user"
            else "Assistant"
        )

        history.append(
            f"{role}: {message['content']}"
        )

    return "\n".join(history)


def generate_answer(question, relevant_chunks, previous_messages):
    """Generate an answer using PDF context and chat history."""

    context_parts = []

    for index, chunk in enumerate(relevant_chunks, start=1):

        context_parts.append(
            f"""
SOURCE {index}: {chunk['source']}

CONTENT:
{chunk['text']}
"""
        )

    context = "\n\n".join(context_parts)

    history = build_conversation_history(
        previous_messages
    )

    prompt = f"""
You are an intelligent PDF assistant.

Your task is to answer the user's questions using the
provided PDF context and conversation history.

CONVERSATION HISTORY:
{history}

RELEVANT PDF CONTENT:
{context}

CURRENT USER QUESTION:
{question}

INSTRUCTIONS:

1. Use the PDF content as the primary source of information.
2. Use conversation history to understand follow-up questions.
3. If the user refers to something previously discussed,
   resolve that reference using the conversation history.
4. Do not invent facts that are not supported by the PDFs.
5. If the answer is not available in the provided context,
   clearly say that the uploaded documents do not contain
   enough information to answer.
6. When possible, mention the PDF filename that supports
   your answer.
7. Give clear, structured and easy-to-understand answers.
8. Avoid unnecessarily repeating previous answers.

ANSWER:
"""

    response = chat_client.models.generate_content(
        model=CHAT_MODEL,
        contents=prompt,
        config={
            "temperature": 0.2,
            "max_output_tokens": 1024
        }
    )

    return response.text or "No response was generated."


# ==========================================================
# 6. PDF UPLOAD SECTION
# ==========================================================

st.sidebar.title("📁 Document Manager")

uploaded_files = st.sidebar.file_uploader(
    "Upload PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)

current_signature = None

if uploaded_files:
    current_signature = calculate_file_signature(
        uploaded_files
    )

    st.sidebar.write(
        f"**Selected PDFs:** {len(uploaded_files)}"
    )

    for file in uploaded_files:
        st.sidebar.write(f"📄 {file.name}")

    if (
        current_signature
        != st.session_state.processed_signature
    ):
        st.sidebar.warning(
            "New or changed documents detected. "
            "Process them before asking questions."
        )

    if st.sidebar.button(
        "⚙️ Process PDFs",
        use_container_width=True
    ):

        all_chunks = []
        processed_files = []

        progress = st.sidebar.progress(0)

        try:
            for file_index, file in enumerate(uploaded_files):

                with st.spinner(
                    f"Processing {file.name}..."
                ):

                    extracted_text, page_count = extract_pdf_text(
                        file
                    )

                    if not extracted_text.strip():
                        st.sidebar.warning(
                            f"No readable text found in {file.name}. "
                            "It may be a scanned PDF."
                        )
                        continue

                    file_chunks = split_text(
                        extracted_text,
                        file.name
                    )

                    all_chunks.extend(file_chunks)

                    processed_files.append(
                        {
                            "name": file.name,
                            "pages": page_count,
                            "chunks": len(file_chunks)
                        }
                    )

                progress.progress(
                    (file_index + 1) / len(uploaded_files)
                )

            if not all_chunks:
                raise ValueError(
                    "No readable text chunks were found "
                    "in the uploaded PDFs."
                )

            with st.spinner(
                "Generating embeddings for all documents..."
            ):

                vectors = generate_embeddings(
                    all_chunks
                )

            # Save only after all processing succeeds.
            st.session_state.chunks = all_chunks
            st.session_state.embeddings = vectors
            st.session_state.processed_files = processed_files
            st.session_state.processed_signature = current_signature

            # Start a fresh conversation for a new document set.
            st.session_state.messages = []

            st.sidebar.success(
                "All readable PDFs processed successfully!"
            )

            st.rerun()

        except Exception as e:

            st.sidebar.error(
                f"PDF processing failed: {str(e)}"
            )


# ==========================================================
# 7. DOCUMENT STATUS
# ==========================================================

documents_ready = (
    current_signature is not None
    and current_signature == st.session_state.processed_signature
    and st.session_state.embeddings is not None
)

if documents_ready:

    st.success(
        f"Ready to chat with "
        f"{len(st.session_state.processed_files)} PDF document(s)."
    )

    with st.expander("View processed documents"):

        for file in st.session_state.processed_files:

            st.write(
                f"📄 **{file['name']}**"
                f" | Pages: {file['pages']}"
                f" | Chunks: {file['chunks']}"
            )

    st.caption(
        f"Total searchable chunks: {len(st.session_state.chunks)}"
    )

elif uploaded_files:

    st.info(
        "Click 'Process PDFs' in the sidebar to prepare "
        "your documents before starting the conversation."
    )

else:

    st.info(
        "Upload one or more PDF files from the sidebar "
        "to get started."
    )


# ==========================================================
# 8. CHAT HISTORY CONTROLS
# ==========================================================

st.divider()

header_col, button_col = st.columns([5, 1])

with header_col:
    st.subheader("💬 Chat History")

with button_col:

    if st.button(
        "🗑️ Clear Chat",
        use_container_width=True
    ):
        st.session_state.messages = []
        st.rerun()


# ==========================================================
# 9. DISPLAY PREVIOUS MESSAGES
# ==========================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# ==========================================================
# 10. ASK QUESTIONS AND HANDLE FOLLOW-UPS
# ==========================================================

if documents_ready:

    question = st.chat_input(
        "Ask a question or continue the conversation..."
    )

    if question:

        # Keep previous conversation before adding the new question.
        previous_messages = list(
            st.session_state.messages
        )

        # Display and store the new user message.
        st.session_state.messages.append(
            {
                "role": "user",
                "content": question
            }
        )

        try:

            with st.spinner(
                "Searching your PDFs and generating an answer..."
            ):

                relevant_chunks = retrieve_relevant_chunks(
                    question,
                    previous_messages,
                    top_k=5
                )

                answer = generate_answer(
                    question,
                    relevant_chunks,
                    previous_messages
                )

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer
                }
            )

        except Exception as e:

            error_message = (
                f"Sorry, I encountered an error while "
                f"generating the answer: {str(e)}"
            )

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": error_message
                }
            )

        st.rerun()

else:

    st.chat_input(
        "Process your PDFs to start chatting...",
        disabled=True
    )


# ==========================================================
# 11. SIDEBAR INFORMATION
# ==========================================================

st.sidebar.divider()

st.sidebar.subheader("About This Application")

st.sidebar.markdown(
    """
    **Chat Your PDFs** uses Retrieval-Augmented Generation
    (RAG) to answer questions from your documents.

    **Technologies:**
    - Python
    - Streamlit
    - Google Gemini
    - LangChain
    - NumPy
    - PyPDF2

    **Features:**
    - Multiple PDF uploads
    - Document-based question answering
    - Conversation history
    - Context-aware follow-up questions
    - Semantic search using embeddings
    """
)
