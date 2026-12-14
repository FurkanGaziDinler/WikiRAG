from pathlib import Path
import gradio as gr
import numpy as np
import pandas as pd
import torch
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder
from records import save_record

BGE_PREFIX = "Represent this sentence for searching relevant passages: "


class RetrievalEvaluator:
    def __init__(
            self,
            base_path=None,
            embedding_model="BAAI/bge-base-en-v1.5",
            collection_name="WikiRAG",
            reranker_model="BAAI/bge-reranker-base"
    ):
        self.base_path = Path(base_path) if base_path else Path(__file__).resolve().parent.parent
        self.data_path = self.base_path / "data"
        self.chroma_path = self.base_path / "Chroma"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.dfs = {
            "train": pd.read_parquet(self.data_path / "train.parquet"),
            "val": pd.read_parquet(self.data_path / "validation.parquet")
        }

        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={"device": self.device},
            encode_kwargs={"normalize_embeddings": True, "batch_size": 64}
        )

        self.db = Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings,
            persist_directory=str(self.chroma_path),
            collection_metadata={"hnsw:space": "cosine"}
        )
        self.collection = self.db._collection

        self.reranker_model = reranker_model
        self.reranker = None

    def _retrieve(self, query_vecs, k, search_pool, batch=500):
        where = None if search_pool == "all" else {"split": search_pool}
        all_metas, all_docs = [], []
        for i in range(0, len(query_vecs), batch):
            res = self.collection.query(
                query_embeddings=query_vecs[i:i + batch],
                n_results=k,
                where=where,
                include=["metadatas", "documents"]
            )
            all_metas.extend(res["metadatas"])
            all_docs.extend(res["documents"])
        return all_metas, all_docs

    def _rerank(self, questions, all_metas, all_docs, k, batch_size=32):
        """Reranks candidates using a cross-encoder and returns the top k results."""
        if self.reranker is None:
            self.reranker = CrossEncoder(self.reranker_model, device=self.device)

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

    def evaluate(self, question_split, search_pool, k, n_question, use_prefix, seed,
                 use_rerank=False, n_candidates=30):
        k = int(k)
        n_candidates = int(n_candidates)
        df = self.dfs[question_split]
        n = min(int(n_question), len(df))
        sample = df.sample(n, random_state=int(seed)).reset_index(drop=True)

        question = sample["question"].tolist()
        gold_ids = sample["context_id"].tolist()

        queries = [BGE_PREFIX + q for q in question] if use_prefix else question
        query_vecs = self.embeddings.embed_documents(queries)

        fetch_k = max(k, n_candidates) if use_rerank else k
        all_metas, all_docs = self._retrieve(query_vecs, fetch_k, search_pool, batch=10)
        if use_rerank:
            all_metas, all_docs = self._rerank(question, all_metas, all_docs, k)

        ranks = self._gold_ranks(gold_ids, all_metas)
        metrics_df, found = self._metrics_df(ranks, k)

        save_record(
            self.base_path / "Records.json",
            method="rerank" if use_rerank else "simple",
            model=self.embeddings.model_name,
            settings={
                "question_split": question_split, "pool": search_pool, "k": k,
                "n": n, "prefix": bool(use_prefix), "seed": int(seed),
                "candidates": n_candidates if use_rerank else None,
                "reranker": self.reranker_model if use_rerank else None,
            },
            metrics_df=metrics_df,
        )

        fail_idx = np.where(~found)[0][:20]
        fail_df = pd.DataFrame({
            "question": [question[i] for i in fail_idx],
            "gold_title": [sample["title"][i] for i in fail_idx],
            "top1_retrieved_title": [all_metas[i][0].get("title", all_docs[i][0].split("\n")[0]) for i in fail_idx],
            "top1_retrieved_text": [all_docs[i][0][:200] for i in fail_idx]
        })

        info = (
            f"Question from: {question_split} | pool: {search_pool} | k: {k} | n: {n} | "
            f"bge_prefix: {use_prefix} | rerank: {use_rerank} | not found: {int((~found).sum())}"
        )
        return info, metrics_df, fail_df

    def build_demo(self):
        with gr.Blocks() as demo:
            gr.Markdown("## WikiRAG retrieval evaluation")
            with gr.Row():
                question_split = gr.Radio(["val", "train"], value="val", label="Question from")
                search_pool = gr.Radio(["all", "val", "train"], value="all", label="Search Pool")
            with gr.Row():
                k = gr.Slider(1, 20, value=5, step=1, label="k")
                n_question = gr.Slider(10, 10000, value=1000, step=10, label="Number of questions")
                seed = gr.Number(value=42, label="Seed")
                use_prefix = gr.Checkbox(value=True, label="Use BGE prefix")
            with gr.Row():
                use_rerank = gr.Checkbox(value=False, label="Use reranker")
                n_candidates = gr.Slider(10, 100, value=30, step=5, label="Rerank candidates")

            run = gr.Button("Run")
            info = gr.Textbox(label="Settings")
            metrics = gr.Dataframe(label="Metrics")
            fails = gr.Dataframe(label="Failed examples")

            run.click(
                self.evaluate,
                [question_split, search_pool, k, n_question, use_prefix, seed, use_rerank, n_candidates],
                [info, metrics, fails],
            )
        return demo


if __name__ == "__main__":
    import os
    os.environ["HIP_VISIBLE_DEVICES"] = "1" # Optional: If you have an AMD GPU, set this according to your AMD GPU configuration.


    evaluator = RetrievalEvaluator()
    evaluator.build_demo().launch(show_error=True)