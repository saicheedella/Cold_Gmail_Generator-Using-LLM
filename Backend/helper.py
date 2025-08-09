import chromadb
from chromadb.utils import embedding_functions

_client = chromadb.PersistentClient(path="vectorstore")
_emb = embedding_functions.SentenceTransformerEmbeddingFunction("all-MiniLM-L6-v2")

def query_links(query: str, n: int = 5):
    col = _client.get_collection(name="my_portfolio", embedding_function=_emb)
    res = col.query(query_texts=[query], n_results=n)
    links = []
    if res.get("metadatas"):
        for meta in res["metadatas"][0]:
            if meta and "links" in meta:
                links.append(meta["links"])
    return links
