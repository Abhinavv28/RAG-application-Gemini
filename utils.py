from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_text(text, source_name):
    """Split PDF text into smaller chunks."""

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)

    text_chunks = splitter.split_text(text)

    return [{"text": chunk, "source": source_name} for chunk in text_chunks]
