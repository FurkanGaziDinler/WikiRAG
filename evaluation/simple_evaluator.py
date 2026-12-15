import gc
from pathlib import Path
import gradio as gr
import numpy as np
import pandas as pd
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from records import save_record
import torch
from tqdm import tqdm

BGE_PREFIX = "Represent this sentence for searching relevant passages: "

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
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class RetrievalEvaluator:
    def __init__(self,
                 base_path=None,
                 embedding_model=DEFAULT_MODEL,
                 collection_name=None
                 ):
        self.base_path = Path(base_path) if base_path else Path(__file__).resolve().parent.parent
        self.data_path = self.base_path / "data"

        self.dfs = {
            "train": pd.read_parquet(self.data_path / "train.parquet"),
            "val": pd.read_parquet(self.data_path / "validation.parquet"),
        }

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
        return self.embeddings.embed_documents(queries)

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

    def evaluate(self, embedding_model, question_split, search_pool, k, n_question, use_prefix, seed):
        self.load_model(embedding_model)

        k = int(k)
        df = self.dfs[question_split]
        n = min(int(n_question), len(df))
        sample = df.sample(n, random_state=int(seed)).reset_index(drop=True)

        question = sample["question"].tolist()
        gold_ids = sample["context_id"].tolist()

        effective_prefix = bool(use_prefix) and not self.is_qwen
        query_vecs = self._encode_queries(question, effective_prefix)

        all_metas, all_docs = self._retrieve(query_vecs, k, search_pool)
        ranks = self._gold_ranks(gold_ids, all_metas)
        metrics_df, found = self._metrics_df(ranks, k)

        save_record(
            self.base_path / "Records.json",
            method="simple",
            model=self.model_name,
            settings={
                "question_split": question_split, "pool": search_pool, "k": k,
                "n": n, "prefix": effective_prefix, "seed": int(seed),
            },
            metrics_df=metrics_df,
            query_prompt=self.is_qwen,
            chroma=self.chroma_path.name,
            collection=self.collection_name,
        )

        fail_idx = np.where(~found)[0][:20]
        fail_df = pd.DataFrame({
            "question": [question[i] for i in fail_idx],
            "gold_title": [sample["title"][i] for i in fail_idx],
            "top1_retrieved_title": [all_metas[i][0].get("title", all_docs[i][0].split("\n")[0]) for i in fail_idx],
            "top1_retrieved_text": [all_docs[i][0][:200] for i in fail_idx],
        })

        info = (
            f"Model: {self.model_name} | Question from: {question_split} | pool: {search_pool} | "
            f"k: {k} | n: {n} | bge_prefix: {effective_prefix} | qwen_query_prompt: {self.is_qwen} | "
            f"not found: {int((~found).sum())}"
        )
        return info, metrics_df, fail_df

    def build_demo(self):
        with gr.Blocks() as demo:
            gr.Markdown("## WikiRAG retrieval evaluation")
            with gr.Row():
                model_dd = gr.Dropdown(MODEL_CHOICES, value=self.model_name, label="Embedding model")
            status = gr.Markdown()
            with gr.Row():
                question_split = gr.Radio(["val", "train"], value="val", label="Question from")
                search_pool = gr.Radio(["all", "val", "train"], value="all", label="Search Pool")
            with gr.Row():
                k = gr.Slider(1, 20, value=5, step=1, label="k")
                n_question = gr.Slider(10, 10000, value=1000, step=10, label="Number of questions")
                seed = gr.Number(value=42, label="Seed")
                use_prefix = gr.Checkbox(value=True, label="Use BGE prefix (ignored for Qwen)")

            run = gr.Button("Run")
            info = gr.Textbox(label="Settings")
            metrics = gr.Dataframe(label="Metrics")
            fails = gr.Dataframe(label="Failed examples")

            model_dd.change(self.switch_model, model_dd, status)
            demo.load(lambda: self.switch_model(self.model_name), None, status)
            run.click(
                self.evaluate,
                [model_dd, question_split, search_pool, k, n_question, use_prefix, seed],
                [info, metrics, fails],
            )
        return demo


if __name__ == "__main__":

    evaluator = RetrievalEvaluator()
    evaluator.build_demo().launch(show_error=True)