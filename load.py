
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
import chromadb
import os

api_key = os.getenv("$env:OPENAI_API_KEY="sk-xxx
d:\project\.venv\Scripts\python.exe d:\project\load.py")
if not api_key:
    raise EnvironmentError("Set OPENAI_API_KEY environment variable before running.")

loader = PyPDFLoader(r"D:\project\The 48 Laws of Power - Robert Greene.pdf")
docs = loader.load()
print(f"Loaded {len(docs)} documents")

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=75)
chunks = splitter.split_documents(docs)
print(f"Created {len(chunks)} chunks")

client = OpenAI(api_key=api_key)

def embed(text):
    response = client.embeddings.create(model="text-embedding-3-large", input=text)
    return response.data[0].embedding

chroma = chromadb.Client()
collection = chroma.create_collection("shiva")
collection.add(
    documents=[c.page_content for c in chunks],
    embeddings=[embed(c.page_content) for c in chunks],
    ids=[str(i) for i in range(len(chunks))],
)

user_query = "how to manipulate people"
query_embedding = embed(user_query)
results = collection.query(query_embeddings=[query_embedding], n_results=5)

if not results or "documents" not in results:
    raise RuntimeError("No results returned from Chroma query")

top_chunks = results["documents"][0][:5]
context = "\n\n".join(top_chunks)
prompt = f"Answer this question using the context below:\n\n{context}\n\nQuestion: {user_query}"

response = client.chat.completions.create(
    model="gpt-3.5-turbo-16k",
    messages=[{"role": "user", "content": prompt}],
)
print(response.choices[0].message.content)
