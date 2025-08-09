# Backend/pipeline.py
import os, json, re
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_community.document_loaders import WebBaseLoader
import chromadb
from chromadb.utils import embedding_functions

load_dotenv()

# ---- LLM ----
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROK_API_KEY"),
    temperature=0.2,
    model_kwargs={}
)

# ---- Chroma ----
client = chromadb.PersistentClient(path="vectorstore")
emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction("all-MiniLM-L6-v2")

def load_page_text(url: str) -> str:
    """Fetch basic page text. (For JS-heavy sites, swap to Playwright later.)"""
    docs = WebBaseLoader(url).load()
    return docs[0].page_content if docs else ""

def _clean_json(text: str) -> str:
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I).strip()
    s = re.sub(r"\s*```$", "", s).strip()
    start, end = s.find("{"), s.rfind("}")
    return s[start:end+1] if start != -1 and end != -1 else s

def extract_job_json(page_text: str) -> dict:
    """Return a dict with keys: role, experience, skills, description."""
    prompt = PromptTemplate.from_template("""
    From the text below, extract ONE job posting and return ONLY minified JSON with keys:
    "role","experience","skills","description". If missing, use "".
    Text:
    {page_data}
    """)
    raw = (prompt | llm).invoke({"page_data": page_text}).content or ""
    candidate = _clean_json(raw)
    return json.loads(candidate)

def query_portfolio_links(skills_or_role, n: int = 5):
    """Query Chroma. Handles skills as list OR string."""
    col = client.get_collection(name="my_portfolio", embedding_function=emb_fn)
    if isinstance(skills_or_role, list):
        query_texts = [", ".join(map(str, skills_or_role))]  # combine list -> one string
    else:
        query_texts = [str(skills_or_role)]
    res = col.query(query_texts=query_texts, n_results=n)
    links = []
    for meta in res.get("metadatas", [[]])[0]:
        if meta and "links" in meta:
            links.append(meta["links"])
    # dedupe, keep order
    return list(dict.fromkeys(links))

def generate_email(job_description: str, links: list[str]) -> str:
    prompt = PromptTemplate.from_template("""
    ### JOB DESCRIPTION:
    {job_description}

    ### INSTRUCTION:
    You are Mohan, a BDE at AtliQ (AI & Software Consulting).
    Write a concise cold email showing how AtliQ can fulfill this role.
    Include these portfolio links: {link_list}
    No preamble. End with a short call-to-action.

    ### EMAIL:
    """)
    return (prompt | llm).invoke({"job_description": job_description, "link_list": links}).content
