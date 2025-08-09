# Frontend/frontend_ui.py
import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
from Backend import pipeline  # requires Backend/__init__.py (can be empty)

st.set_page_config(page_title="GenAI Cold Email Generator", page_icon="📧", layout="wide")
st.title("📧 GenAI Cold Email Generator")
st.caption("Scrape a job page → extract → match portfolio → generate email.")

url = st.text_input("Job URL", "https://careers.nike.com/director-software-engineering/job/R-67117")
top_k = st.slider("Portfolio links to include", 1, 8, 5)

if st.button("Run pipeline"):
    page_text = pipeline.load_page_text(url)
    if not page_text.strip():
        st.error("No content extracted.")
        st.stop()

    job = pipeline.extract_job_json(page_text)
    st.subheader("Extracted Job JSON")
    st.json(job)

    job_description = (
        f"Role: {job.get('role','')}\n"
        f"Experience: {job.get('experience','')}\n"
        f"Skills: {job.get('skills','')}\n"
        f"Description: {job.get('description','')}\n"
    )

    links = pipeline.query_portfolio_links(job.get("skills") or job.get("role") or "", n=top_k)
    st.subheader("Suggested Portfolio Links")
    st.write(links if links else "No links found.")

    email = pipeline.generate_email(job_description, links)
    st.subheader("Cold Email")
    st.text_area("Email", email, height=300)
