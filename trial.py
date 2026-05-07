import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# 1. SETUP: Define your data and model
DATA_FILE = "support_policies.txt"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def run_rag_demo():
    # Check if the policy file exists
    if not os.path.exists(DATA_FILE):
        print(f"Error: {DATA_FILE} not found. Please ensure the file is in the same directory.")
        return

    print("--- Phase 1: Loading & Chunking ---")
    # Load the support policies
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        raw_text = f.read()

    # Initialize the RecursiveCharacterTextSplitter
    # It prioritizes double newlines to keep sections like 'Shipping' or 'Refunds' intact
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=80,
        chunk_overlap=5,
        separators=["\n\n", "\n", " ", ""]
    )
    
    # Create chunks (documents)
    docs = text_splitter.create_documents([raw_text])
    print(f"Created {len(docs)} text chunks from your policy document.")

    print("\n--- Phase 2: Embedding & Indexing ---")
    # Initialize the small, CPU-friendly embedding model
    embeddings = HuggingFaceEmbeddings(model_name=MODEL_NAME)
    
    # Create the FAISS vector store from the chunks
    # This will take a few seconds on the first run as it downloads the model
    vector_store = FAISS.from_documents(docs, embeddings)
    print("Vector store (FAISS) created successfully.")

    print("\n--- Phase 3: Testing Retrieval ---")
    # Simulate a customer support query
    query = "What is rate for express shipping?"
    
    # Perform a similarity search
    results = vector_store.similarity_search(query, k=2)
    
    print(f"Customer Query: {query}")
    print("-" * 30)
    for i, res in enumerate(results):
        print(f"Result {i+1}:")
        print(res.page_content)
        print("-" * 10)

    # Optional: Save the index locally so you don't have to re-process it
    # vector_store.save_local("faiss_ecommerce_index")
    # print("\nIndex saved to 'faiss_ecommerce_index' folder.")

if __name__ == "__main__":
    run_rag_demo()