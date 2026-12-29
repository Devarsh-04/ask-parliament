import json
import logging
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import APIError, Groq, RateLimitError
from huggingface_hub import snapshot_download

from answer import answer
from search import Searcher

HF_DATASET = "Devarsh2004/ask-parliament-index"
INDEX_FILES = ["data/chunks.parquet", "data/index/dense.npy", "data/index/texts.parquet",
               "data/index/bm25/data.csc.index.npy", "data/index/bm25/indices.csc.index.npy"]
PRESIDING = {"SPK": "Speaker of the House", "PRES": "President of the Senate",
             "DPRES": "Deputy President of the Senate"}
EXAMPLES = {e["question"]: e for e in json.loads(Path("examples.json").read_text())}

st.set_page_config(page_title="Ask Parliament", page_icon="🏛️", layout="centered")


@st.cache_resource
def load():
    load_dotenv(".env")
    if not all(Path(f).exists() for f in INDEX_FILES):
        snapshot_download(HF_DATASET, repo_type="dataset", local_dir="data")
    return Searcher(), pd.read_parquet("data/chunks.parquet"), Groq(max_retries=3)


def escape_maths(text):
    return text.replace("$", r"\$")


st.title("Ask Parliament")
st.caption("Ask about Australian federal parliament debates, Feb 2024 – Oct 2026. "
           "Answers are written only from Hansard passages, with every sentence cited.")

searcher, chunks, client = load()

example = st.pills("Try one", list(EXAMPLES))
question = st.text_input("Your question", value=example or "", max_chars=300).strip()
problem = None

if question in EXAMPLES:
    result = EXAMPLES[question]["answer"]
    passages = chunks.set_index("chunk_id").loc[EXAMPLES[question]["chunk_ids"]]
elif question:
    with st.spinner("Searching Hansard..."):
        passages = chunks.iloc[searcher.search(question)]
        try:
            result = answer(client, question, passages)
            result["sentences"] = [s for s in result["sentences"] if s["cites"]]
            if result["found"] and not result["sentences"]:
                raise ValueError("no cited sentences")
        except RateLimitError:
            problem = "The free daily AI limit has been reached, so no answer can be written."
        except (APIError, AttributeError, KeyError, TypeError, ValueError):
            logging.exception("Answer failed")
            problem = "The AI service did not return a usable answer. Please try again."

if question:
    if problem:
        st.warning(f"{problem} The closest passages are below.")
    elif result["found"]:
        st.markdown(" ".join(f"{escape_maths(s['text'])} {''.join(f'[{c}]' for c in s['cites'])}"
                             for s in result["sentences"]))
    else:
        st.info("Not found in the debates. The closest passages are below.")
    st.subheader("Sources")
    for i, p in enumerate(passages.itertuples(), start=1):
        heading = f"{p.major}: {p.minor}" if pd.notna(p.minor) else p.major
        with st.expander(f"[{i}] {p.speaker} ({PRESIDING.get(p.party, p.party)}) · {p.house} · {p.date}"):
            st.markdown(f"**{heading}**")
            st.write(escape_maths(p.text))
            st.markdown(f"[Open the Hansard for this day]({p.url})")

with st.expander("How well does it work?"):
    st.markdown("Search, on 120 test questions (does the right speech come back?):")
    st.dataframe(pd.read_csv("eval/retrieval_summary.csv").round(3), hide_index=True)
    summary = Path("eval/answer_summary.json")
    if summary.exists():
        st.markdown("Answers, graded by a second model:")
        st.json({k: round(v, 3) for k, v in json.loads(summary.read_text()).items()})
