import os

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI

# Load API key
load_dotenv()

print("Loading embedding model...")

# Embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ==========================
# CREATE OR LOAD FAISS
# ==========================

if os.path.exists("faiss_index"):

    print("Loading existing FAISS index...")

    vectorstore = FAISS.load_local(
        "faiss_index",
        embeddings,
        allow_dangerous_deserialization=True
    )

else:

    print("Creating FAISS index...")

    loader = PyPDFLoader("data/attention.pdf")
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(documents)

    print(f"Created {len(chunks)} chunks")

    vectorstore = FAISS.from_documents(
        chunks,
        embeddings
    )

    vectorstore.save_local("faiss_index")

    print("FAISS index saved!")

# ==========================
# GEMINI
# ==========================

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash"
)

print("\nResearch Paper Assistant Ready!")
print("Type 'exit' to quit.\n")

# ==========================
# CHAT LOOP
# ==========================

while True:

    query = input("Ask a question: ")

    if query.lower() == "exit":
        break

    results = vectorstore.similarity_search(
        query,
        k=3
    )

    context = "\n\n".join(
        [doc.page_content for doc in results]
    )

    prompt = f"""
You are a research paper assistant.

Answer ONLY using the context provided.

If the answer is not found in the context,
say "The answer is not available in the paper."

Context:
{context}

Question:
{query}
"""

    response = llm.invoke(prompt)

    print("\nANSWER:\n")
    print(response.content)

    print("\nSOURCES:")

    pages = set()
    for doc in results:
        page = doc.metadata.get("page", "Unknown")
        pages.add(page + 1)
    for page in sorted(pages):
        print(f"Page {page}")

    print("\n" + "=" * 60 + "\n")