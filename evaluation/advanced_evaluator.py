import gc
import re
from pathlib import Path
import gradio as gr
import numpy as np
import pandas as pd
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from tqdm import tqdm
from records import save_record
import os
os.environ["HIP_VISIBLE_DEVICES"] = "1"
import torch

BGE_PREFIX = "Represent this sentence for searching relevant passages: "

STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "and", "or", "is", "are",
    "was", "were", "be", "been", "by", "with", "as", "from", "that", "this", "it",
    "what", "which", "who", "whom", "when", "where", "how", "did", "does", "do",
}

MODEL_CONFIGS = {
    "qwen3-embedding-0.6b": {"collection": "WikiRAG_Qwen3_0.6B", "chroma": "Chroma_V2", "batch": 32},
    "qwen3-embedding-4b": {"collection": "WikiRAG_Qwen3_4B", "chroma": "Chroma_V3", "batch": 16},
    "bge-base-en-v1.5": {"collection": "WikiRAG", "chroma": "Chroma", "batch": 64}
}

MODEL_CHOICES = [
    "BAAI/bge-base-en-v1.5",
    "Qwen/Qwen3-Embedding-0.6B",
    "Qwen/Qwen3-Embedding-4B",
]
DEFAULT_MODEL = "BAAI/bge-base-en-v1.5"


RERANKER_CONFIGS = {
    "BAAI/bge-reranker-base": {"batch": 32},
    "BAAI/bge-reranker-v2-m3": {"batch": 16},
}
RERANKER_CHOICES = [
    "BAAI/bge-reranker-base",
    "BAAI/bge-reranker-v2-m3",
]
DEFAULT_RERANKER = "BAAI/bge-reranker-base"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class RetrievalEvaluator:
    def __init__(self,
                 base_path=None,
                 embedding_model=DEFAULT_MODEL,
                 collection_name=None,
                 reranker_model=DEFAULT_RERANKER,
                 ):
        self.base_path = Path(base_path) if base_path else Path(__file__).resolve().parent.parent
        self.data_path = self.base_path / "data"

        self.dfs = {
            "train": pd.read_parquet(self.data_path / "train.parquet"),
            "val": pd.read_parquet(self.data_path / "validation.parquet"),
        }

        self.reranker_model = reranker_model
        self.reranker = None
        self.reranker_cfg = RERANKER_CONFIGS[reranker_model]
        self._bm25_cache = {}

        self.model_name = None
        self.embeddings = None
        self.db = None
        self.collection = None
        self.load_model(embedding_model, collection_name)

    def load_model(self, embedding_model, collection_name=None):
        """Loads the embedding model and its Chroma collection. No op if already loaded."""
        if embedding_model == self.model_name and collection_name is None:
            return

        self.embeddings = self.db = self.collection = None
        self._bm25_cache = {}
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        name = embedding_model.lower()
        self.cfg = next(v for k, v in MODEL_CONFIGS.items() if k in name)
        self.is_qwen = "qwen3-embedding" in name

        self.collection_name = collection_name or self.cfg["collection"]
        self.chroma_path = self.base_path / self.cfg["chroma"]

        if self.is_qwen:
            self.embeddings = HuggingFaceEmbeddings(
                model_name=embedding_model,
                model_kwargs={
                    "device": DEVICE,
                    "model_kwargs": {"torch_dtype": torch.float16},
                    "tokenizer_kwargs": {"padding_side": "left"},
                },
                encode_kwargs={"normalize_embeddings": True, "batch_size": self.cfg["batch"]},
                query_encode_kwargs={"prompt_name": "query", "normalize_embeddings": True},
            )
        else:
            self.embeddings = HuggingFaceEmbeddings(
                model_name=embedding_model,
                model_kwargs={"device": DEVICE},
                encode_kwargs={"normalize_embeddings": True, "batch_size": self.cfg["batch"]},
            )

        self.db = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
            persist_directory=str(self.chroma_path),
            collection_metadata={"hnsw:space": "cosine"},
        )
        self.collection = self.db._collection
        self.model_name = embedding_model

        if self.collection.count() == 0:
            raise RuntimeError(
                f"Collection '{self.collection_name}' in '{self.chroma_path}' is empty. "
                f"Build the index for {embedding_model} first."
            )

    def set_reranker(self, reranker_model):
        """Loads the reranker. No op if already loaded."""
        if reranker_model == self.reranker_model and self.reranker is not None:
            return
        self.reranker = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self.reranker_model = reranker_model
        self.reranker_cfg = RERANKER_CONFIGS[reranker_model]
        self.reranker = CrossEncoder(reranker_model, device=DEVICE)

    def switch_model(self, embedding_model):
        self.load_model(embedding_model)
        return (
            f"Loaded: {self.model_name} | collection: {self.collection_name} | "
            f"folder: {self.chroma_path.name} | chunks: {self.collection.count()}"
        )

    def _encode_queries(self, questions, use_prefix):
        """Qwen: instruction prompt via prompt_name='query'. BGE: optional text prefix."""
        if self.is_qwen:
            vecs = self.embeddings._client.encode(
                questions,
                prompt_name="query",
                normalize_embeddings=True,
                batch_size=self.cfg["batch"],
                show_progress_bar=True,
            )
            return vecs.tolist()
        queries = [BGE_PREFIX + q for q in questions] if use_prefix else questions
        return self.embeddings._client.encode(
            queries,
            normalize_embeddings=True,
            batch_size=self.cfg["batch"],
            show_progress_bar=True,
        ).tolist()

    def _retrieve(self, query_vecs, k, search_pool, batch=500):
        where = None if search_pool == "all" else {"split": search_pool}
        all_metas, all_docs = [], []
        for i in tqdm(range(0, len(query_vecs), batch), desc="Retrieval"):
            res = self.collection.query(
                query_embeddings=query_vecs[i:i + batch],
                n_results=k,
                where=where,
                include=["metadatas", "documents"],
            )
            all_metas += res["metadatas"]
            all_docs += res["documents"]
        return all_metas, all_docs

    def _dense_ids(self, questions, search_pool, depth, use_prefix, batch=500):
        query_vecs = self._encode_queries(questions, use_prefix)
        where = None if search_pool == "all" else {"split": search_pool}

        all_ids = []
        for i in tqdm(range(0, len(query_vecs), batch), desc="Dense search"):
            res = self.collection.query(
                query_embeddings=query_vecs[i:i + batch],
                n_results=depth,
                where=where,
                include=["distances"],
            )
            all_ids += res["ids"]
        return all_ids

    @staticmethod
    def _tokenize(text):
        """Lowercases, tokenizes into words and removes stopwords."""
        return [t for t in re.findall(r"\w+", text.lower()) if t not in STOPWORDS]

    def _get_bm25(self, search_pool):
        """Builds the BM25 index for the pool on first use, then serves it from cache."""
        if search_pool in self._bm25_cache:
            return self._bm25_cache[search_pool]
        where = None if search_pool == "all" else {"split": search_pool}
        data = self.collection.get(where=where, include=["documents", "metadatas"])

        tokenized = [self._tokenize(d) for d in tqdm(data["documents"], desc="BM25 tokenize")]
        self._bm25_cache[search_pool] = {
            "bm25": BM25Okapi(tokenized),
            "ids": data["ids"],
            "docs": data["documents"],
            "metas": data["metadatas"],
        }
        return self._bm25_cache[search_pool]

    def _bm25_search(self, questions, search_pool, depth):
        index = self._get_bm25(search_pool)
        depth = min(depth, len(index["ids"]))
        results = []
        for q in tqdm(questions, desc="BM25 search"):
            scores = index["bm25"].get_scores(self._tokenize(q))
            top = np.argpartition(-scores, depth - 1)[:depth]
            top = top[np.argsort(-scores[top])]
            results.append([index["ids"][j] for j in top])
        return results

    @staticmethod
    def _rrf(dense_ids, bm25_ids, top_n, rrf_k=60, w_dense=1.0, w_bm25=1.0):
        """Reciprocal Rank Fusion."""
        scores = {}
        for rank, cid in enumerate(dense_ids, start=1):
            scores[cid] = scores.get(cid, 0.0) + w_dense / (rrf_k + rank)
        for rank, cid in enumerate(bm25_ids, start=1):
            scores[cid] = scores.get(cid, 0.0) + w_bm25 / (rrf_k + rank)
        return sorted(scores, key=scores.get, reverse=True)[:top_n]

    def _retrieve_hybrid(self, questions, search_pool, fetch_k, depth, use_prefix, mode,
                         rrf_k, w_dense, w_bm25):
        depth = max(int(depth), fetch_k)
        bm25_ids = self._bm25_search(questions, search_pool, depth)
        index = self._get_bm25(search_pool)
        id2pos = {cid: p for p, cid in enumerate(index["ids"])}

        if mode == "bm25":
            final_ids = [ids[:fetch_k] for ids in bm25_ids]
        else:
            dense_ids = self._dense_ids(questions, search_pool, depth, use_prefix)
            final_ids = [
                self._rrf(d, b, fetch_k, int(rrf_k), w_dense, w_bm25)
                for d, b in zip(dense_ids, bm25_ids)
            ]

        all_metas = [[index["metas"][id2pos[c]] for c in ids] for ids in final_ids]
        all_docs = [[index["docs"][id2pos[c]] for c in ids] for ids in final_ids]
        return all_metas, all_docs

    def _rerank(self, questions, all_metas, all_docs, k):
        """Reranks candidates using a cross-encoder and returns the top k results."""
        batch_size = self.reranker_cfg["batch"]
        pairs = [(q, d) for q, docs in zip(questions, all_docs) for d in docs]
        scores = self.reranker.predict(pairs, batch_size=batch_size, show_progress_bar=True)

        new_metas, new_docs, pos = [], [], 0
        for metas, docs in zip(all_metas, all_docs):
            s = scores[pos:pos + len(docs)]
            pos += len(docs)
            order = np.argsort(-s)[:k]
            new_metas.append([metas[j] for j in order])
            new_docs.append([docs[j] for j in order])
        return new_metas, new_docs

    @staticmethod
    def _gold_ranks(gold_ids, all_metas):
        """Returns the rank of each correct context in the retrieved results.
        Removes duplicate contexts using `context_id`. Returns `0` if the correct context is not found."""
        ranks = []
        for gold, metas in zip(gold_ids, all_metas):
            ids = []
            for m in metas:
                if m["context_id"] not in ids:
                    ids.append(m["context_id"])
            ranks.append(ids.index(gold) + 1 if gold in ids else 0)
        return np.array(ranks)

    @staticmethod
    def _metrics_df(ranks, k):
        found = ranks > 0
        rows = [
            (f"Recall@{kk}", round(float(((ranks > 0) & (ranks <= kk)).mean()), 4))
            for kk in (1, 3, 5, 10)
            if kk <= k
        ]
        mrr = np.where(found, 1.0 / np.maximum(ranks, 1), 0).mean()
        ndcg = np.where(found, 1.0 / np.log2(np.maximum(ranks, 1) + 1), 0).mean()
        rows.append((f"MRR@{k}", round(float(mrr), 4)))
        rows.append((f"nDCG@{k}", round(float(ndcg), 4)))
        return pd.DataFrame(rows, columns=["Metric", "Value"]), found

    def evaluate(self, embedding_model, question_split, search_pool, k, n_question, use_prefix, seed,
                 use_rerank=False, n_candidates=30, mode="dense", depth=50, rrf_k=60,
                 w_dense=1.0, w_bm25=1.0, reranker_model=DEFAULT_RERANKER):
        self.load_model(embedding_model)

        if use_rerank:
            self.set_reranker(reranker_model)

        k = int(k)
        n_candidates = int(n_candidates)
        df = self.dfs[question_split]
        n = min(int(n_question), len(df))
        sample = df.sample(n, random_state=int(seed)).reset_index(drop=True)

        questions = sample["question"].tolist()
        gold_ids = sample["context_id"].tolist()

        effective_prefix = bool(use_prefix) and not self.is_qwen
        fetch_k = max(k, n_candidates) if use_rerank else k

        if mode == "dense":
            query_vecs = self._encode_queries(questions, effective_prefix)
            all_metas, all_docs = self._retrieve(query_vecs, fetch_k, search_pool)
        else:
            all_metas, all_docs = self._retrieve_hybrid(
                questions, search_pool, fetch_k, depth, effective_prefix, mode,
                rrf_k, float(w_dense), float(w_bm25),
            )

        if use_rerank:
            all_metas, all_docs = self._rerank(questions, all_metas, all_docs, k)

        ranks = self._gold_ranks(gold_ids, all_metas)
        metrics_df, found = self._metrics_df(ranks, k)

        method = mode + ("+rerank" if use_rerank else "")

        settings = {
            "question_split": question_split, "pool": search_pool, "k": k,
            "n": n, "prefix": effective_prefix, "seed": int(seed),
            "candidates": n_candidates if use_rerank else None,
            "reranker": self.reranker_model if use_rerank else None,
        }
        if mode != "dense":
            settings.update({
                "depth": int(depth), "w_dense": float(w_dense), "w_bm25": float(w_bm25),
                "rrf_k": int(rrf_k),
            })

        save_record(
            self.base_path / "Records.json",
            method=method,
            model=self.model_name,
            settings=settings,
            metrics_df=metrics_df,
            query_prompt=self.is_qwen,
            chroma=self.chroma_path.name,
            collection=self.collection_name,
        )

        fail_idx = np.where(~found)[0][:20]
        fail_df = pd.DataFrame({
            "question": [questions[i] for i in fail_idx],
            "gold_title": [sample["title"][i] for i in fail_idx],
            "top1_retrieved_title": [all_metas[i][0].get("title", all_docs[i][0].split("\n")[0]) for i in fail_idx],
            "top1_retrieved_text": [all_docs[i][0][:200] for i in fail_idx],
        })

        info = (
            f"Model: {self.model_name} | Question from: {question_split} | pool: {search_pool} | "
            f"mode: {mode} | k: {k} | n: {n} | bge_prefix: {effective_prefix} | "
            f"qwen_query_prompt: {self.is_qwen} | rerank: {use_rerank} | "
            f"not found: {int((~found).sum())}"
        )
        return info, metrics_df, fail_df

    def build_demo(self):
        with gr.Blocks() as demo:
            gr.Markdown("## WikiRAG retrieval evaluation (advanced)")
            with gr.Row():
                model_dd = gr.Dropdown(MODEL_CHOICES, value=self.model_name, label="Embedding model")
            status = gr.Markdown()
            with gr.Row():
                question_split = gr.Radio(["val", "train"], value="val", label="Question from")
                search_pool = gr.Radio(["all", "val", "train"], value="all", label="Search Pool")
                mode = gr.Radio(["dense", "bm25", "hybrid"], value="dense", label="Mode")
            with gr.Row():
                k = gr.Slider(1, 20, value=5, step=1, label="k")
                n_question = gr.Slider(10, 10000, value=1000, step=10, label="Number of questions")
                seed = gr.Number(value=42, label="Seed")
                use_prefix = gr.Checkbox(value=True, label="Use BGE prefix (ignored for Qwen)")
            with gr.Row():
                depth = gr.Slider(10, 200, value=50, step=10, label="Depth (hybrid/bm25)")
                rrf_k = gr.Slider(1, 100, value=60, step=1, label="RRF_k")
                w_dense = gr.Slider(0, 2, value=1.0, step=0.1, label="Dense weight")
                w_bm25 = gr.Slider(0, 2, value=1.0, step=0.1, label="BM25 weight")
            with gr.Row():
                use_rerank = gr.Checkbox(value=False, label="Use reranker")
                reranker_dd = gr.Dropdown(RERANKER_CHOICES, value=DEFAULT_RERANKER, label = "Reranker model")
                n_candidates = gr.Slider(10, 100, value=30, step=5, label="Rerank candidates")

            run = gr.Button("Run")
            info = gr.Textbox(label="Settings")
            metrics = gr.Dataframe(label="Metrics")
            fails = gr.Dataframe(label="Failed examples")

            model_dd.change(self.switch_model, model_dd, status)
            demo.load(lambda: self.switch_model(self.model_name), None, status)
            run.click(
                self.evaluate,
                [model_dd, question_split, search_pool, k, n_question, use_prefix, seed,
                 use_rerank, n_candidates, mode, depth, rrf_k, w_dense, w_bm25, reranker_dd],
                [info, metrics, fails],
            )
        return demo


if __name__ == "__main__":
    evaluator = RetrievalEvaluator()
    evaluator.build_demo().launch(show_error=True)