# Backend/datadb.py
import chromadb
from chromadb.utils import embedding_functions
import pandas as pd
import uuid

df = pd.read_csv("data/my_portfolio.csv")

client = chromadb.PersistentClient(path="vectorstore")
emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

collection = client.get_or_create_collection(
    name="my_portfolio",
    embedding_function=emb_fn,
    metadata={"hnsw:space": "cosine"},
)

ids, docs, metas = [], [], []
for _, row in df.iterrows():
    ids.append(str(uuid.uuid4()))
    docs.append(str(row["Techstack"]))
    metas.append({"links": str(row["Links"])})

collection.add(ids=ids, documents=docs, metadatas=metas)

print("✅ Vector DB created/updated.")
