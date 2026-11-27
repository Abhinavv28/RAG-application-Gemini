# 📚 Chat Your PDFs – Gemini-Powered RAG Application

A Python-based Retrieval-Augmented Generation (RAG) application that allows users to upload multiple PDF documents and interact with their contents through natural language conversations.

Built with Streamlit and Google Gemini, this application extracts information from uploaded PDFs, retrieves relevant document sections using semantic similarity, and generates context-aware answers.

## ✨ Features

- **Multiple PDF Uploads:** Upload and process multiple PDF documents together.
- **AI-Powered Question Answering:** Ask questions about the contents of your uploaded documents.
- **Chat History:** View previous questions and answers during the active session.
- **Follow-up Questions:** Ask follow-up questions using recent conversation context.
- **Semantic Search:** Find relevant document sections using Gemini embeddings and cosine similarity.
- **Source-Aware Responses:** Answers can identify the PDF filenames used as context.
- **Interactive Interface:** Simple web interface built with Streamlit.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Web application interface |
| Google Gemini | AI-powered answer generation |
| Gemini Embeddings | Document and question embeddings |
| LangChain | Text splitting and embedding integration |
| NumPy | Vector operations and cosine similarity |
| PyPDF2 | PDF text extraction |
| python-dotenv | Environment variable management |

## 🔍 How It Works

The application follows a Retrieval-Augmented Generation workflow:

1. **PDF Upload:** The user uploads one or more PDF documents.
2. **Text Extraction:** Text is extracted from the uploaded documents.
3. **Text Chunking:** Extracted text is divided into smaller overlapping chunks.
4. **Embedding Generation:** Gemini generates vector embeddings for the document chunks.
5. **Similarity Search:** The user's question is converted into an embedding, and cosine similarity is calculated against the document vectors.
6. **Context Retrieval:** The five most relevant chunks are selected.
7. **Answer Generation:** Retrieved document content and recent conversation history are sent to Gemini to generate an answer.

## 🚀 Installation and Setup

Follow these instructions to run the project locally.

### 1. Prerequisites

Install the following:

- Python 3.11
- Git
- A Google Gemini API key

Get your API key from [Google AI Studio](https://aistudio.google.com/app/apikey).

### 2. Clone the Repository

Open a terminal and run:

```bash
git clone https://github.com/Abhinavv28/RAG-application-Gemini.git
```

Navigate to the project directory:

```bash
cd RAG-application-Gemini
```

### 3. Create a Virtual Environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again.

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install Dependencies

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install the required packages:

```bash
pip install -r requirements.txt
```

### 5. Configure the Gemini API Key

Create a file named `.env` in the root project directory.

Add:

```env
GOOGLE_API_KEY=your_google_gemini_api_key
```

Replace the placeholder with your own API key.

You can use `.env.example` as a reference when creating this file.

**Security:** Never upload your actual `.env` file or share your API key publicly.

### 6. Run the Application

Start Streamlit:

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal. By default:

```text
http://localhost:8501
```

## 💬 How to Use

1. Open the application in your browser.
2. Upload one or more PDF files using the sidebar.
3. Select **Process PDFs**.
4. Wait for text extraction and embedding generation.
5. Enter a question in the chat input.
6. Continue asking follow-up questions.
7. Use **Clear Chat** to clear the conversation while retaining the processed documents.

## ⚠️ Current Limitations

- Chat history is maintained during the active Streamlit session and is not permanently stored.
- Scanned PDFs without extractable text require OCR, which is not currently implemented.
- Document embeddings are stored in memory and are not persisted in a vector database.
- Answers depend on the relevance of the retrieved document chunks.
- The application currently retrieves a limited number of relevant chunks for each question.

## 🔮 Future Enhancements

- Persistent chat history and conversation management.
- Persistent vector storage using ChromaDB or another vector database.
- OCR support for scanned PDF documents.
- Downloadable chat conversations.
- Improved source citations with PDF page numbers.
- Advanced conversational retrieval and query rewriting.

## 👨‍💻 Author

**Abhinav Singh**

GitHub: [@Abhinavv28](https://github.com/Abhinavv28)

---

If you find this project useful, consider giving the repository a ⭐!