import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ✅ NEW imports (updated)
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaLLM


# 📂 STEP 1: Load all PDFs
data_path = "data"
documents = []

for file in os.listdir(data_path):
    if file.endswith(".pdf"):
        loader = PyPDFLoader(os.path.join(data_path, file))
        documents.extend(loader.load())

print(f"Loaded {len(documents)} documents")


# ✂️ STEP 2: Split into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

texts = text_splitter.split_documents(documents)


# 🧠 STEP 3: Embeddings (fixed model)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2"
)


# 💾 STEP 4: Create or Load Database (FAST)
if os.path.exists("db"):
    print("Loading existing database...")
    db = Chroma(
        persist_directory="db",
        embedding_function=embeddings
    )
else:
    print("Creating new database...")
    db = Chroma.from_documents(
        texts,
        embeddings,
        persist_directory="db"
    )
    db.persist()


# 🔍 STEP 5: Retriever (LIMITED for stability)
retriever = db.as_retriever(search_kwargs={"k": 3})


# 🤖 STEP 6: Load LLM (Ollama)
llm = OllamaLLM(model="llama3")


# 💬 STEP 7: Chat loop
while True:
    query = input("\nAsk your VLSI question (type 'exit' to quit): ")

    if query.lower() == "exit":
        break

    # 🔍 Get relevant docs
    relevant_docs = retriever.invoke(query)

    # 📄 Create context
    context = "\n\n".join([doc.page_content for doc in relevant_docs])

    # 🧠 Prompt
    prompt = f"""
You are a VLSI expert assistant.

Answer the question based ONLY on the context below.

Context:
{context}

Question:
{query}

Answer:
"""

    # 🤖 Get response
    response = llm.invoke(prompt)

    print("\nAnswer:\n", response)
