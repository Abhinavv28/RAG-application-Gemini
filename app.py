import streamlit as st
import os
import io
import hashlib
import re
import time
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
    page_title="DocuMind",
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
    "document_summaries": [],
    "suggested_questions": [],
    "selected_question": None,
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==========================================================
# 3. API KEY VALIDATION
# ==========================================================

st.title("📚 DocuMind")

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

def retry_api_call(api_function, max_retries=3):
    """
    Retry temporary Gemini API failures using exponential backoff.

    Maximum attempts: 4
    Wait intervals: 2, 4 and 8 seconds.
    """

    temporary_errors = [
        "408",
        "429",
        "500",
        "502",
        "503",
        "504",
        "RESOURCE_EXHAUSTED",
        "UNAVAILABLE",
        "INTERNAL",
        "DEADLINE_EXCEEDED",
        "TOO MANY REQUESTS",
        "SERVICE UNAVAILABLE",
    ]

    for attempt in range(max_retries + 1):

        try:
            return api_function()

        except Exception as e:

            error_message = str(e).upper()

            is_temporary = any(
                error in error_message
                for error in temporary_errors
            )

            if not is_temporary or attempt == max_retries:
                raise

            wait_time = 2 ** (attempt + 1)

            print(
                f"Temporary Gemini API error: {e}. "
                f"Retrying in {wait_time} seconds "
                f"(attempt {attempt + 1}/{max_retries})."
            )

            time.sleep(wait_time)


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


# ==========================================================
# 6. GEMINI TEXT GENERATION
# ==========================================================

def generate_text_response(prompt, max_output_tokens=1500):
    """Generate text using Gemini with retry handling."""

    response = retry_api_call(
        lambda: chat_client.models.generate_content(
            model=CHAT_MODEL,
            contents=prompt,
            config={
                "temperature": 0.2,
                "max_output_tokens": max_output_tokens
            }
        )
    )

    result = response.text

    if not result or not result.strip():
        raise ValueError(
            "Gemini returned an empty response."
        )

    return result.strip()


# ==========================================================
# 7. AUTOMATIC PDF SUMMARY
# ==========================================================

def generate_pdf_summary(text, filename):
    """
    Generate an individual summary for each PDF.

    Long documents are summarized section by section,
    followed by a consolidated document summary.
    """

    section_size = 12000

    sections = [
        text[start:start + section_size]
        for start in range(0, len(text), section_size)
    ]

    partial_summaries = []

    for index, section in enumerate(sections, start=1):

        prompt = f"""
You are an expert document summarizer.

Summarize the following section of a PDF document.

DOCUMENT: {filename}

SECTION: {index}/{len(sections)}

DOCUMENT CONTENT:
{section}

Instructions:
1. Identify important concepts and facts.
2. Preserve important names, numbers and definitions.
3. Do not introduce information not present in the text.
4. Write in clear, structured language.
5. Focus on useful information rather than filler.

SECTION SUMMARY:
"""

        summary = generate_text_response(
            prompt,
            max_output_tokens=700
        )

        partial_summaries.append(summary)

    # Consolidate section summaries in batches.

    while len(partial_summaries) > 1:

        consolidated = []

        for start in range(0, len(partial_summaries), 8):

            batch = partial_summaries[start:start + 8]

            batch_text = "\n\n".join(batch)

            prompt = f"""
Combine the following section summaries into
one concise and accurate document summary.

DOCUMENT: {filename}

SECTION SUMMARIES:
{batch_text}

Preserve important facts and do not invent information.
"""

            consolidated.append(
                generate_text_response(
                    prompt,
                    max_output_tokens=1000
                )
            )

        partial_summaries = consolidated

    final_prompt = f"""
Create a comprehensive but concise summary of this PDF.

DOCUMENT: {filename}

SUMMARY NOTES:
{partial_summaries[0]}

Return your response using these headings:

### Overview
Briefly explain what the document is about.

### Key Points
List the most important information.

### Important Takeaways
Explain the main conclusions or lessons.

Do not introduce facts that are not supported
by the summary notes.
"""

    return generate_text_response(
        final_prompt,
        max_output_tokens=1200
    )


# ==========================================================
# 8. AI-GENERATED SUGGESTED QUESTIONS
# ==========================================================

def generate_suggested_questions(text):
    """Generate four relevant questions from a PDF."""

    sample_limit = 30000

    # Sample beginning, middle and end for long documents.

    if len(text) > sample_limit:

        middle = len(text) // 2

        sample = "\n\n".join([
            text[:10000],
            text[middle - 5000:middle + 5000],
            text[-10000:]
        ])

    else:
        sample = text

    prompt = f"""
You are an intelligent PDF assistant.

Read the following document and generate
exactly FOUR useful questions.

DOCUMENT CONTENT:
{sample}

Requirements:

1. Questions must be based on the actual document.
2. Cover different important topics.
3. Include conceptual and analytical questions.
4. Avoid duplicate or generic questions.
5. Questions must be answerable using the document.

Return ONLY four questions, one per line.
Do not add introductions or explanations.
"""

    response = generate_text_response(
        prompt,
        max_output_tokens=400
    )

    questions = []

    for line in response.splitlines():

        cleaned = re.sub(
            r"^\s*(?:[-*•]|\d+[.)])\s*",
            "",
            line
        ).strip()

        cleaned = cleaned.strip('"\'` ')

        if cleaned and "?" in cleaned:

            question = cleaned[
                :cleaned.find("?") + 1
            ].strip()

            if question and question not in questions:
                questions.append(question)

    if len(questions) < 4:

        raise ValueError(
            "Gemini did not generate four valid questions. "
            "Please process the PDF again."
        )

    return questions[:4]


# ==========================================================
# 9. GENERATE DOCUMENT EMBEDDINGS
# ==========================================================

def generate_embeddings(chunks):
    """Generate document embeddings in batches with retry handling."""

    all_vectors = []

    batch_size = 32

    total_batches = (
        len(chunks) + batch_size - 1
    ) // batch_size

    for start in range(0, len(chunks), batch_size):

        batch = chunks[start:start + batch_size]

        batch_texts = [
            chunk["text"] for chunk in batch
        ]

        batch_number = start // batch_size + 1

        print(
            f"Generating embeddings: "
            f"Batch {batch_number}/{total_batches}"
        )

        vectors = retry_api_call(
            lambda: embedding_model.embed_documents(
                batch_texts
            )
        )

        all_vectors.extend(vectors)

    return np.asarray(
        all_vectors,
        dtype=np.float32
    )


# ==========================================================
# 10. RETRIEVE RELEVANT CHUNKS
# ==========================================================

def retrieve_relevant_chunks(
    question,
    previous_messages,
    top_k=5
):
    """Retrieve relevant PDF chunks using cosine similarity."""

    recent_questions = [
        message["content"]
        for message in previous_messages[-6:]
        if message["role"] == "user"
    ]

    retrieval_query = "\n".join(
        recent_questions + [question]
    )

    question_vector = np.asarray(
        retry_api_call(
            lambda: embedding_model.embed_query(
                retrieval_query
            )
        ),
        dtype=np.float32
    )

    document_vectors = st.session_state.embeddings

    question_norm = np.linalg.norm(question_vector)

    if question_norm == 0:
        raise ValueError(
            "Could not generate a valid question embedding."
        )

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

    top_indices = np.argsort(
        similarities
    )[-top_k:][::-1]

    results = []

    for index in top_indices:
        results.append(
            st.session_state.chunks[index]
        )

    return results


# ==========================================================
# 11. CONVERSATION HISTORY
# ==========================================================

def build_conversation_history(messages):
    """Format recent chat history for Gemini."""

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


# ==========================================================
# 12. GENERATE ANSWERS
# ==========================================================

def generate_answer(
    question,
    relevant_chunks,
    previous_messages
):
    """Generate an answer using PDF context and chat history."""

    context_parts = []

    for index, chunk in enumerate(
        relevant_chunks,
        start=1
    ):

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
3. Resolve references using conversation history.
4. Do not invent facts not supported by the PDFs.
5. If information is unavailable, clearly say so.
6. Mention the PDF filename when possible.
7. Give clear, structured and understandable answers.
8. Avoid unnecessarily repeating previous answers.

ANSWER:
"""

    return generate_text_response(
        prompt,
        max_output_tokens=1024
    )


# ==========================================================
# 13. PDF UPLOAD SECTION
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

    if current_signature != st.session_state.processed_signature:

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
        document_summaries = []
        suggested_questions = []

        progress = st.sidebar.progress(0)

        current_stage = "Starting PDF processing"

        try:

            for file_index, file in enumerate(uploaded_files):

                with st.spinner(
                    f"Processing {file.name}..."
                ):

                    # STEP 1: Extract PDF text.

                    current_stage = (
                        f"Extracting text from {file.name}"
                    )

                    extracted_text, page_count = extract_pdf_text(
                        file
                    )

                    if not extracted_text.strip():

                        st.sidebar.warning(
                            f"No readable text found in {file.name}. "
                            "It may be a scanned PDF."
                        )

                        progress.progress(
                            (file_index + 1) / len(uploaded_files)
                        )

                        continue

                    # STEP 2: Split text into chunks.

                    current_stage = (
                        f"Splitting text from {file.name}"
                    )

                    file_chunks = split_text(
                        extracted_text,
                        file.name
                    )

                    all_chunks.extend(file_chunks)

                    # STEP 3: Generate automatic summary (optional).

                    current_stage = (
                        f"Generating summary for {file.name}"
                    )

                    try:
                        summary = generate_pdf_summary(
                            extracted_text,
                            file.name
                        )

                    except Exception as e:

                        print(
                            f"Summary generation failed "
                            f"for {file.name}: {e}"
                        )

                        summary = (
                            "Automatic summary is temporarily "
                            "unavailable because the Gemini API "
                            "could not complete the request. "
                            "You can still ask questions "
                            "about this document."
                        )

                    document_summaries.append({
                        "name": file.name,
                        "summary": summary
                    })

                    # STEP 4: Generate suggested questions (optional).

                    current_stage = (
                        f"Generating suggested questions "
                        f"for {file.name}"
                    )

                    try:
                        questions = generate_suggested_questions(
                            extracted_text
                        )

                    except Exception as e:

                        print(
                            f"Suggested question generation failed "
                            f"for {file.name}: {e}"
                        )

                        questions = []

                    suggested_questions.extend([
                        {
                            "source": file.name,
                            "question": question
                        }
                        for question in questions
                    ])

                    processed_files.append({
                        "name": file.name,
                        "pages": page_count,
                        "chunks": len(file_chunks)
                    })

                progress.progress(
                    (file_index + 1) / len(uploaded_files)
                )

            # STEP 5: Generate embeddings.

            current_stage = "Generating document embeddings"

            with st.spinner(
                "Generating embeddings for all documents..."
            ):

                vectors = generate_embeddings(
                    all_chunks
                )

            # Save results only after successful processing.

            st.session_state.chunks = all_chunks
            st.session_state.embeddings = vectors
            st.session_state.processed_files = processed_files
            st.session_state.document_summaries = document_summaries
            st.session_state.suggested_questions = suggested_questions
            st.session_state.processed_signature = current_signature

            # Reset conversation for new documents.

            st.session_state.messages = []
            st.session_state.selected_question = None

            st.sidebar.success(
                "All readable PDFs processed successfully!"
            )

            st.rerun()

        except Exception as e:

            st.sidebar.error(
                f"PDF processing failed during: {current_stage}"
            )

            st.sidebar.error(
                f"Error details: {str(e)}"
            )

            if any(
                error in str(e).upper()
                for error in ["503", "UNAVAILABLE"]
            ):

                st.sidebar.info(
                    "Gemini is temporarily unavailable. "
                    "Please wait a little and try processing again."
                )

            elif any(
                error in str(e).upper()
                for error in ["429", "RESOURCE_EXHAUSTED"]
            ):

                st.sidebar.info(
                    "Gemini API rate limit or quota may have been "
                    "reached. Check your API usage and try again later."
                )


# ==========================================================
# 14. DOCUMENT STATUS AND SUMMARIES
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

    # Display document summaries.

    st.subheader("📖 Document Summaries")

    for document in st.session_state.document_summaries:

        with st.expander(
            f"📄 {document['name']}",
            expanded=True
        ):

            st.markdown(document["summary"])

    # Display suggested questions.

    st.subheader("💡 Suggested Questions")

    st.caption(
        "Select a question to explore your uploaded documents."
    )

    for index, item in enumerate(
        st.session_state.suggested_questions
    ):

        button_label = (
            f"{item['question']}  ·  {item['source']}"
        )

        if st.button(
            button_label,
            key=f"suggested_question_{index}",
            use_container_width=True
        ):

            st.session_state.selected_question = item["question"]
            st.rerun()

    with st.expander("View processed documents"):

        for file in st.session_state.processed_files:

            st.write(
                f"📄 **{file['name']}**"
                f" | Pages: {file['pages']}"
                f" | Chunks: {file['chunks']}"
            )

    st.caption(
        f"Total searchable chunks: "
        f"{len(st.session_state.chunks)}"
    )

elif uploaded_files:

    st.info(
        "Click 'Process PDFs' in the sidebar to prepare "
        "your documents before starting the conversation."
    )

else:

    st.info(
        "Upload one or more PDF documents from the sidebar "
        "to get started."
    )


# ==========================================================
# 15. CHAT HISTORY CONTROLS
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
# 16. DISPLAY PREVIOUS MESSAGES
# ==========================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# ==========================================================
# 17. ASK QUESTIONS AND HANDLE FOLLOW-UPS
# ==========================================================

if documents_ready:

    typed_question = st.chat_input(
        "Ask a question or continue the conversation..."
    )

    selected_question = st.session_state.selected_question

    question = typed_question or selected_question

    if question:

        st.session_state.selected_question = None

        # Preserve previous conversation.

        previous_messages = list(
            st.session_state.messages
        )

        # Store user message.

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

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

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

        except Exception as e:

            error_message = (
                f"Sorry, I encountered an error while "
                f"generating the answer: {str(e)}"
            )

            st.session_state.messages.append({
                "role": "assistant",
                "content": error_message
            })

        st.rerun()

else:

    st.chat_input(
        "Process your PDFs to start chatting...",
        disabled=True
    )


# ==========================================================
# 18. SIDEBAR INFORMATION
# ==========================================================

st.sidebar.divider()

st.sidebar.subheader("About This Application")

st.sidebar.markdown(
    """
    **DocuMind** uses Retrieval-Augmented Generation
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
    - Automatic PDF summaries
    - AI-generated suggested questions
    - Document-based question answering
    - Conversation history
    - Context-aware follow-up questions
    - Semantic search using embeddings
    - Automatic retry handling for temporary API errors
    """
)