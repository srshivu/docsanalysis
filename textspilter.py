from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
import chromadb

# Step 1: Load PDF
loader = PyPDFLoader(r"D:\project\The 48 Laws of Power - Robert Greene.pdf")
docs = loader.load()

print("Total pages:", len(docs))

# Step 2: Split into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=75
)
chunks = splitter.split_documents(docs)

# Step 3: OpenAI client
client = OpenAI()

# Step 4: Embedding function
def embed(text):
    response = client.embeddings.create(
        model="text-embedding-3-large",
        input=text
    )
    return response.data[0].embedding

# Step 5: Create ChromaDB collection
chroma = chromadb.Client()
collection = chroma.create_collection(name="shiva")

# Step 6: Add documents + embeddings
collection.add(
    documents=[c.page_content for c in chunks],
    embeddings=[embed(c.page_content) for c in chunks],  # FIXED (embedding → embeddings)
    ids=[str(i) for i in range(len(chunks))]
)

# Step 7: User query
user_query = "how to manipulate people"

# Step 8: Convert query to embedding
query_embedding = embed(user_query)

# Step 9: Search in ChromaDB
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=5
)

# Step 10: Get top chunks
top_chunks = results["documents"][0]
context = "\n\n".join(top_chunks)

# Step 11: Create prompt
prompt = f"""
Answer the question using the context below:

{context}

Question: {user_query}
"""

# Step 12: Ask LLM
response = client.chat.completions.create(
    model="gpt-3.5-turbo",
    messages=[{"role": "user", "content": prompt}]
)

# Step 13: Print answer
print(response.choices[0].message.content)