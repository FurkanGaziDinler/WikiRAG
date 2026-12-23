import os
os.environ["HIP_VISIBLE_DEVICES"] = "1"

import re
import ast
import unicodedata
import time
from functools import lru_cache
from pathlib import Path
from typing import Literal
import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, field_validator
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from prompts.prompts_for_llm import SYSTEM_PROMPT, USER_PROMPT, JUDGE_SYSTEM_PROMPT, JUDGE_USER_PROMPT, GT_JUDGE_SYSTEM_PROMPT, GT_JUDGE_USER_PROMPT

load_dotenv(override=True)


BASE_PATH = Path(__file__).resolve().parent.parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EMBEDDING_MODEL_NAME = "Qwen/Qwen3-Embedding-4B"
RERANKER_NAME = "BAAI/bge-reranker-v2-m3"
COLLECTION_NAME = "WikiRAG_Qwen3_4B"
CHROMA_PATH = BASE_PATH / "Chroma_V3"
RERANK_BATCH = 16

LOCAL_BASE_URL = "http://localhost:11434/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

DF_FILES = [
    BASE_PATH / "data" / "train.parquet",
    BASE_PATH / "data" / "validation.parquet",
]

MODELS = {
    "gpt-oss 20B (local)": ("local", "gpt-oss:20b"),
    "gpt-oss 20B (OpenRouter)": ("openrouter", "openai/gpt-oss-20b"),
    "gpt-oss 120B (OpenRouter)": ("openrouter", "openai/gpt-oss-120b"),

    "GPT-6 Luna (OpenRouter)": ("openrouter", "openai/gpt-6-luna"),
    "GPT-6.3 Astra (OpenRouter)": ("openrouter", "openai/gpt-6.3-astra"),

    "Claude Haiku 5.5 (OpenRouter)": ("openrouter", "anthropic/claude-haiku-5.5"),
    "Claude Fable 5.2 (OpenRouter)": ("openrouter", "anthropic/claude-fable-5.2")
}

DEFAULT_ANSWER_MODEL = "gpt-oss 20B (local)"
DEFAULT_JUDGE_MODEL = "gpt-oss 120B (OpenRouter)"

EXAMPLE_QUESTIONS = [
    "Who did the Ottoman empire ally with in WW I?",
    "What British cultural trend during the Georgian is linked to design during the same period?",
    "Was the testing of the LM during Apollo 5 a failure or a success?"
]

STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "and", "or", "is", "are",
    "was", "were", "be", "been", "by", "with", "as", "from", "that", "this", "it",
    "what", "which", "who", "whom", "when", "where", "how", "did", "does", "do"
}

REFUSAL = "I could not find the answer in the documents."

class Evidence(BaseModel):
    doc_id: str
    quote: str = Field(description="Verbatim quote, no '...'.")


class Claim(BaseModel):
    claim: str = Field(description="One factual claim from the answer.")
    doc_id: str | None
    quote: str | None = Field(description="Verbatim quote stating this claim, or null.")
    support: Literal["exact", "broader_source", "weaker_source", "missing"] = Field(
        description=(
            "exact: quote says the same, at the same specificity and certainty. "
            "broader_source: quote is about a wider group or scope than the claim, or the claim adds a detail. "
            "weaker_source: quote has a hedge (may, about, reportedly) that the claim drops. "
            "missing: no quote states the claim. Never use 'none'; use 'missing'."
        )
    )

    @field_validator("support", mode="before")
    @classmethod
    def normalize_support(cls, v):
        allowed = {"exact", "broader_source", "weaker_source", "missing"}
        v = str(v).strip().lower()
        return v if v in allowed else "missing"


class JudgeResult(BaseModel):
    verdict: Literal["SUPPORTED", "PARTIALLY SUPPORTED", "NOT SUPPORTED", "NOT ANSWERED"]
    claims: list[Claim]
    evidence: list[Evidence] = Field(max_length=3)
    reason: str = Field(description="1-2 sentences, only what the documents say.")
    refusal_correct: bool | None = None

    @field_validator("evidence", mode="before")
    @classmethod
    def limit_evidence(cls, v):
        return (v or [])[:3]

    def validate_with(self, docs: dict[str, str]) -> None:
        """Run after parsing. docs = {doc_id: text}. Can only lower the verdict."""
        norm = lambda t: " ".join(re.sub(r"[‐-―−]", "-", unicodedata.normalize("NFKC", t)).replace("’", "'").replace("“", '"').replace("”", '"').lower().split())
        def found(q, i):
            text = norm(docs.get(i or "", ""))
            parts = [p.strip() for p in norm(q or "").split("...") if p.strip()]
            end = 0
            for n, part in enumerate(parts):
                start = text.find(part, end)
                if start < 0 or (n and start - end > 200):
                    return False
                end = start + len(part)
            return bool(parts)

        for c in self.claims:
            if c.support != "missing" and not found(c.quote, c.doc_id):
                c.support = "missing"

        self.evidence = [e for e in self.evidence if found(e.quote, e.doc_id)]

        if self.verdict != "NOT ANSWERED":
            self.refusal_correct = None
            if all(c.support == "missing" for c in self.claims):
                self.verdict = "NOT SUPPORTED"
            elif self.verdict == "SUPPORTED" and any(c.support != "exact" for c in self.claims):
                self.verdict = "PARTIALLY SUPPORTED"


class GTResult(BaseModel):
    verdict: Literal["CORRECT", "PARTIALLY CORRECT", "INCORRECT", "NOT ANSWERED"]
    reason: str = Field(description="1-2 sentences naming the reference answer and what the model said.")


@lru_cache(maxsize=None)
def get_llm(label: str) -> ChatOpenAI:
    provider, model_id = MODELS[label]
    if provider == "local":
        return ChatOpenAI(
            base_url=LOCAL_BASE_URL,
            api_key="key",
            model=model_id,
            temperature=0,
            reasoning_effort="medium",
        )
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not set (put it in your .env file).")
    return ChatOpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=key,
        model=model_id,
        temperature=0,
        max_tokens=8000
    )


@lru_cache(maxsize=None)
def get_answer_chain(label: str):
    prompt = ChatPromptTemplate.from_messages(
        [SystemMessage(content=SYSTEM_PROMPT), ("human", USER_PROMPT)]
    )
    return prompt | get_llm(label) | StrOutputParser()


@lru_cache(maxsize=None)
def get_judge_chain(label: str):
    prompt = ChatPromptTemplate.from_messages(
        [SystemMessage(content=JUDGE_SYSTEM_PROMPT), ("human", JUDGE_USER_PROMPT)]
    )
    return prompt | get_llm(label).with_structured_output(JudgeResult).with_retry(stop_after_attempt=3)


@lru_cache(maxsize=None)
def get_gt_chain(label: str):
    prompt = ChatPromptTemplate.from_messages(
        [SystemMessage(content=GT_JUDGE_SYSTEM_PROMPT), ("human", GT_JUDGE_USER_PROMPT)]
    )
    return prompt | get_llm(label).with_structured_output(GTResult)


embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL_NAME,
    model_kwargs={
        "device": DEVICE,
        "model_kwargs": {"torch_dtype": torch.float16},
        "tokenizer_kwargs": {"padding_side": "left"},
    },
    encode_kwargs={"normalize_embeddings": True, "batch_size": 16},
    query_encode_kwargs={"prompt_name": "query", "normalize_embeddings": True},
)

db = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=str(CHROMA_PATH),
    collection_metadata={"hnsw:space": "cosine"},
)

reranker = CrossEncoder(RERANKER_NAME, device=DEVICE)


def tokenize(text):
    return [t for t in re.findall(r"\w+", text.lower()) if t not in STOPWORDS]


print("Building BM25 index (reading all chunks from Chroma)...")
_t0 = time.time()
_all = db._collection.get(include=["documents", "metadatas"])
bm25_ids = _all["ids"]
bm25_texts = _all["documents"]
bm25_metas = _all["metadatas"]
bm25 = BM25Okapi([tokenize(t) for t in bm25_texts])
pool_masks = {
    "val": np.array([m.get("split") == "val" for m in bm25_metas]),
    "train": np.array([m.get("split") == "train" for m in bm25_metas]),
}
print(f"BM25 index ready: {len(bm25_texts)} chunks in {time.time() - _t0:.1f}s")


def _norm_q(q: str) -> str:
    return " ".join(q.lower().strip().rstrip("?").split())


def _load_ground_truth() -> dict[str, list[str]]:
    frames = []
    for path in DF_FILES:
        if path.exists():
            frames.append(pd.read_parquet(path))
        else:
            print(f"[warn] {path} not found, skipping.")
    if not frames:
        print("[warn] No dataframe found. Ground-truth comparison is disabled.")
        return {}

    df = pd.concat(frames, ignore_index=True)
    gt = {}
    for q, a in zip(df["question"], df["answers"]):
        if isinstance(a, str):
            try:
                a = ast.literal_eval(a)
            except (ValueError, SyntaxError):
                a = {"text": [a]}
        texts = list(a["text"]) if isinstance(a, dict) else list(a)
        merged = gt.get(_norm_q(q), []) + texts
        gt[_norm_q(q)] = list(dict.fromkeys(merged))
    print(f"Ground truth loaded: {len(gt)} questions from {len(frames)} file(s)")
    return gt


GROUND_TRUTH = _load_ground_truth()


def find_reference(question: str) -> list[str] | None:
    return GROUND_TRUTH.get(_norm_q(question))


def dense_search(question, n, pool):
    """-> [(id, Document, distance), ...]"""
    where = None if pool == "all" else {"split": pool}
    q_vec = embeddings.embed_query(question)
    res = db._collection.query(
        query_embeddings=[q_vec],
        n_results=n,
        where=where,
        include=["documents", "metadatas", "distances"],
    )
    return [
        (cid, Document(page_content=doc, metadata=meta), float(dist))
        for cid, doc, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        )
    ]


def bm25_search(question, n, pool):
    """-> [(id, Document, bm25_score), ...]"""
    scores = bm25.get_scores(tokenize(question))
    if pool != "all":
        scores = np.where(pool_masks[pool], scores, -np.inf)
    n = min(n, len(scores))
    top = np.argpartition(-scores, n - 1)[:n]
    top = top[np.argsort(-scores[top])]
    return [
        (bm25_ids[j], Document(page_content=bm25_texts[j], metadata=bm25_metas[j]), float(scores[j]))
        for j in top
        if scores[j] > 0
    ]


def retrieve(question, n, pool, mode, depth, rrf_k, w_dense, w_bm25):
    """-> [(Document, info_str), ...]"""
    if mode == "dense":
        return [(d, f"dense distance: {s:.4f}") for _, d, s in dense_search(question, n, pool)]

    if mode == "bm25":
        return [(d, f"bm25 score: {s:.2f}") for _, d, s in bm25_search(question, n, pool)]

    depth = max(depth, n)
    fused = {}

    def entry(cid, doc):
        return fused.setdefault(
            cid, {"doc": doc, "rrf": 0.0, "d": None, "b": None, "dist": None, "bm": None}
        )

    for rank, (cid, d, s) in enumerate(dense_search(question, depth, pool), 1):
        e = entry(cid, d)
        e["rrf"] += w_dense / (rrf_k + rank)
        e["d"], e["dist"] = rank, s
    for rank, (cid, d, s) in enumerate(bm25_search(question, depth, pool), 1):
        e = entry(cid, d)
        e["rrf"] += w_bm25 / (rrf_k + rank)
        e["b"], e["bm"] = rank, s

    top = sorted(fused.values(), key=lambda e: e["rrf"], reverse=True)[:n]
    out = []
    for e in top:
        d_txt = f"dense #{e['d']} ({e['dist']:.4f})" if e["d"] else "dense -"
        b_txt = f"bm25 #{e['b']} ({e['bm']:.2f})" if e["b"] else "bm25 -"
        out.append((e["doc"], f"{d_txt} | {b_txt} | rrf: {e['rrf']:.4f}"))
    return out


def rerank(question, results, k):
    """[(doc, info), ...] -> [(doc, info, orig_rank, rerank_score), ...] (first k)"""
    if len(results) <= 1:
        return [(d, i, 1, None) for d, i in results][:k]

    scores = reranker.predict(
        [(question, d.page_content) for d, _ in results],
        batch_size=RERANK_BATCH,
        show_progress_bar=True,
    )
    order = np.argsort(-scores)[:k]
    return [(results[j][0], results[j][1], int(j) + 1, float(scores[j])) for j in order]


VERDICT_ICON = {
    "SUPPORTED": "🟢",
    "PARTIALLY SUPPORTED": "🟡",
    "NOT SUPPORTED": "🔴",
    "NOT ANSWERED": "⚪",
    "CORRECT": "🟢",
    "PARTIALLY CORRECT": "🟡",
    "INCORRECT": "🔴",
}


def format_judge(judge: JudgeResult) -> str:
    if judge.verdict == "NOT ANSWERED":
        if judge.refusal_correct is True:
            note = "The documents really do not contain the answer, so the refusal is correct."
        elif judge.refusal_correct is False:
            note = "The documents DO contain the answer, so the refusal is wrong."
        else:
            note = ""
        ev = "".join(f"\n- `{e.doc_id}`: \"{e.quote}\"" for e in judge.evidence)
        return (
            f"### {VERDICT_ICON['NOT ANSWERED']} Could not be answered\n"
            f"{judge.reason}\n\n{note}"
            + (f"\n\n**Relevant text in the documents:**{ev}" if ev else "")
        )

    md = f"### {VERDICT_ICON[judge.verdict]} {judge.verdict}\n{judge.reason}\n\n"
    if judge.claims:
        md += "**Claims**\n\n| Claim | Doc | Support |\n|---|---|---|\n"
        for c in judge.claims:
            claim = c.claim.replace("|", "\\|")
            md += f"| {claim} | `{c.doc_id or '-'}` | {c.support} |\n"
    if judge.evidence:
        md += "\n**Evidence**\n"
        for e in judge.evidence:
            md += f"\n- `{e.doc_id}`: \"{e.quote}\""
    return md


def format_gt(reference: list[str] | None, gt: GTResult | None, skipped_reason: str = "") -> tuple[str, str]:
    """-> (reference_text, comparison_markdown)"""
    if reference is None:
        return (
            "Question not found in the dataset.",
            "### ➖ No comparison\nThis question is not in the dataframe, so there is no reference answer.",
        )
    ref_text = " | ".join(reference)
    if gt is None:
        return ref_text, f"### ⚪ Could not be answered\n{skipped_reason}"
    return ref_text, f"### {VERDICT_ICON[gt.verdict]} {gt.verdict}\n{gt.reason}"


def ask(question, k, pool, mode, n_cand, use_rerank, depth, rrf_k, w_dense, w_bm25,
        answer_model, judge_model):
    empty = ("", "", "", "", "")
    if not question or not re.search(r"\w", question):
        return ("Please write a question.",) + empty[1:]

    try:
        k, n_cand = int(k), int(n_cand)
        fetch_n = max(k, n_cand) if use_rerank else k

        # 1) Retrieval
        results = retrieve(question, fetch_n, pool, mode, int(depth), int(rrf_k),
                           float(w_dense), float(w_bm25))
        if not results:
            return ("No documents found.",) + empty[1:]

        # 2) Rerank
        if use_rerank:
            ranked = rerank(question, results, k)
        else:
            ranked = [(d, i, r, None) for r, (d, i) in enumerate(results[:k], 1)]

        # 3) Context + answer
        context = "\n\n".join(f"[{d.metadata['context_id']}]\n{d.page_content}" for d, *_ in ranked)
        docs = {}
        for d, *_ in ranked:
            cid = d.metadata["context_id"]
            docs[cid] = docs.get(cid, "") + "\n" + d.page_content

        docs_text = ""
        for i, (d, info, orig, rs) in enumerate(ranked, 1):
            title = d.page_content.split("\n")[0]
            extra = f" | retrieval rank: #{orig} | rerank: {rs:.3f}" if rs is not None else ""
            docs_text += (
                f"### {i}. {title}\n"
                f"`{d.metadata['context_id']}` | {info}{extra}\n\n"
                f"{d.page_content}\n\n---\n\n"
            )

        answer = get_answer_chain(answer_model).invoke({"context": context, "question": question})
        answer = answer.strip() or REFUSAL
    except Exception as e:
        return (f"Error: {e}",) + empty[1:]

    # 4) Judge: is the answer supported by the retrieved documents?
    judge = None
    try:
        judge = get_judge_chain(judge_model).invoke(
            {"context": context, "question": question, "answer": answer}
        )

        if answer.rstrip(".") == REFUSAL.rstrip("."):
            if judge.verdict != "NOT ANSWERED":
                judge.verdict = "NOT ANSWERED"
                judge.reason = "The model did not answer the question."
            judge.claims = []

        judge.validate_with(docs)
        judge_md = format_judge(judge)
    except Exception as e:
        judge_md = f"### ⚠️ Judge failed\n{e}"

    # 5) Ground truth comparison (only if the question is in the dataframe)
    reference = find_reference(question)
    try:
        gt_result = None
        skipped = ""
        if reference is not None:
            if judge is not None and judge.verdict == "NOT ANSWERED":
                skipped = "The LLM said it could not answer, so there is nothing to compare with the reference."
            else:
                gt_result = get_gt_chain(judge_model).invoke(
                    {"question": question, "reference": " | ".join(reference), "answer": answer}
                )
        ref_text, gt_md = format_gt(reference, gt_result, skipped)
    except Exception as e:
        ref_text = " | ".join(reference)
        gt_md = f"### ⚠️ Comparison failed\n{e}"

    return answer, judge_md, ref_text, gt_md, docs_text