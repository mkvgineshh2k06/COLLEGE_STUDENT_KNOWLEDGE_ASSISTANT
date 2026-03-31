import os
import argparse
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate
import warnings

# Suppress some warnings for cleaner CLI output
warnings.filterwarnings("ignore")

# --- Configuration ---
DOCUMENTS_DIR = "documents"
CHROMA_PATH = "chroma_db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "phi3" # Assumes Ollama is running the Phi-3 model

def setup_directory():
    """Ensure the documents folder exists."""
    if not os.path.exists(DOCUMENTS_DIR):
        os.makedirs(DOCUMENTS_DIR)
        print(f"📁 Created folder '{DOCUMENTS_DIR}'. Please add PDF or Text files here and run ingest.")
        return False
    return True

def load_documents():
    """Load PDF and text files from the local directory."""
    print(f"\n📂 Loading documents from '{DOCUMENTS_DIR}'...")
    documents = []
    
    # 1. Load PDFs
    pdf_loader = DirectoryLoader(DOCUMENTS_DIR, glob="**/*.pdf", loader_cls=PyPDFLoader)
    pdf_docs = pdf_loader.load()
    if pdf_docs:
        documents.extend(pdf_docs)
        print(f"  → Loaded {len(pdf_docs)} PDF pages/documents.")

    # 2. Load Text Files
    text_loader = DirectoryLoader(DOCUMENTS_DIR, glob="**/*.txt", loader_cls=TextLoader)
    text_docs = text_loader.load()
    if text_docs:
        documents.extend(text_docs)
        print(f"  → Loaded {len(text_docs)} text documents.")

    if not documents:
        print("  ⚠️ No documents found. Please add files to the directory.")
    
    return documents

def chunk_texts(documents):
    """Split documents into smaller manageable chunks with overlap."""
    print("\n✂️ Chunking documents...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,        # Maximum characters per chunk
        chunk_overlap=50,      # Overlap characters to retain context
        length_function=len,
        add_start_index=True,
    )
    chunks = text_splitter.split_documents(documents)
    return chunks

def build_vector_database(chunks):
    """Generate embeddings and store chunks inside ChromaDB."""
    print(f"\n🧠 Generating embeddings and building Vector DB (Chroma)...")
    
    # Use sentence-transformers (downloaded via HuggingFace)
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    # Initialize Chroma Database and store chunks
    db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PATH
    )
    
    print(f"  ✅ Vector Database saved at '{CHROMA_PATH}'.")
    return db

def answer_question(query: str, db: Chroma):
    """Retrieve top chunks and prompt the LLM to generate an answer with citations."""
    print(f"\n🔍 Searching for: {query}")
    
    # 1. Retrieve the top 3 most relevant chunks utilizing Similarity Search
    # This also gives us relevance scores we can inspect if needed
    results = db.similarity_search_with_score(query, k=3)
    
    if len(results) == 0:
        return "I couldn't find any relevant information in the documents."
    
    # 2. Extract context and metadata for citation
    context_text = ""
    citations = set()
    
    for i, (doc, score) in enumerate(results):
        context_text += f"---\nChunk {i+1}:\n{doc.page_content}\n"
        
        # Prepare citation metadata (Document name and Page number)
        source = os.path.basename(doc.metadata.get("source", "Unknown Source"))
        page = doc.metadata.get("page", "N/A")
        citations.add(f"{source} (Page: {page})")

    # 3. Create a strict prompt template for grounding
    prompt_template = """
You are a reliable College Student Knowledge Assistant. 
Answer the following question based ONLY on the context provided below. 
Do NOT make up an answer. If the answer is not contained in the context, clearly state: "I don't know based on the provided documents."

Context:
{context}

Question:
{question}
    
Answer:
"""
    prompt = PromptTemplate.from_template(prompt_template)
    formatted_prompt = prompt.format(context=context_text, question=query)

    # 4. Generate Answer using Ollama Phi-3 Mode
    llm = Ollama(model=LLM_MODEL)
    response = llm.invoke(formatted_prompt)

    # 5. Format Output with citations
    output = f"\n{'='*60}\n"
    output += f"🤖 ANSWER:\n{response.strip()}\n\n"
    output += f"📚 CITATIONS:\n"
    for citation in sorted(citations):
        output += f"  - {citation}\n"
    output += f"{'='*60}\n"

    return output

def main():
    parser = argparse.ArgumentParser(description="College Student Knowledge Assistant")
    parser.add_argument("--ingest", action="store_true", help="Ingest documents and build vector DB")
    args = parser.parse_args()

    print("\n" + "="*60)
    print(" 🎓 College Student Knowledge Assistant (RAG Pipeline)")
    print("="*60)

    # Make sure 'documents' directory exists
    dir_exists = setup_directory()

    # Mode 1: Ingestion
    if args.ingest:
        if not dir_exists:
            return # Exit and let user add documents
            
        docs = load_documents()
        if docs:
            chunks = chunk_texts(docs)
            build_vector_database(chunks)
        print("\n🎉 Ingestion complete! You can now run the script without '--ingest' to ask questions.")
        return

    # Mode 2: Querying
    print("\nLoading Vector DB...")
    if not os.path.exists(CHROMA_PATH):
        print(f"❌ ChromaDB not found at '{CHROMA_PATH}'.")
        print("Please run `python app.py --ingest` first with files in your documents folder.")
        return
        
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)

    print("\nReady! Ask a question about your college documents.")

    
    while True:
        query = input("\n👤 Ask: ").strip()
        if not query:
            continue
        if query.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break
            
        answer = answer_question(query, db)
        print(answer)

if __name__ == "__main__":
    main()