import os
from dotenv import load_dotenv
from langchain_community.document_loaders import UnstructuredMarkdownLoader
from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

load_dotenv()

from functools import lru_cache

@lru_cache(maxsize=None)
def get_retriever():
    """Builds and returns the RAG retriever (Cached)."""
    
    # Simple manually loading for this small file to ensure clean chunks
    try:
        with open("knowledge_base.md", "r", encoding="utf-8") as f:
            text = f.read()
    except FileNotFoundError:
        return None

    headers_to_split_on = [
        ("#", "Header 1"),
        ("##", "Header 2"),
    ]

    markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
    md_header_splits = markdown_splitter.split_text(text)

    # Use Google's Embeddings
    if not os.getenv("GOOGLE_API_KEY"):
         # Return a dummy retriever or handle error appropriately in real app
         print("Warning: GOOGLE_API_KEY not found in env.")
         pass

    # Switched to text-embedding-004
    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
    
    # Create VectorStore
    # Using a persistent directory so we don't re-index every run if we wanted, 
    # but for this assignment in-memory or temp is fine. 
    # specific collection name to avoid collisions
    vectorstore = Chroma.from_documents(
        documents=md_header_splits,
        embedding=embeddings,
        collection_name="service_hive_kb_" + str(os.getpid()) # Unique per process
    )
    
    return vectorstore.as_retriever(search_kwargs={"k": 2})

if __name__ == "__main__":
    # Test
    retriever = get_retriever()
    if retriever:
        docs = retriever.invoke("How much is the pro plan?")
        for doc in docs:
            print(doc.page_content)
