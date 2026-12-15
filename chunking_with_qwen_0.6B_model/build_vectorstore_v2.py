import pandas as pd
from pathlib import Path
from tqdm import tqdm
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import os
os.environ["HIP_VISIBLE_DEVICES"] = "1"
import torch


BASE_PATH = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_PATH / "data"
CHROMA_PATH = BASE_PATH / "Chroma_V2"

EMBEDDING_MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
COLLECTION_NAME = "WikiRAG_Qwen3_0.6B"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)


def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={
            "device": DEVICE,
            "model_kwargs": {"torch_dtype": torch.float16},
            "tokenizer_kwargs": {"padding_side": "left"},
        },
        encode_kwargs={"normalize_embeddings": True, "batch_size": 64},
        query_encode_kwargs={"prompt_name": "query", "normalize_embeddings": True}
    )


def get_db(embeddings=None):
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings or get_embeddings(),
        persist_directory=str(CHROMA_PATH),
        collection_metadata={"hnsw:space": "cosine"},
    )


def build_vectorstore():
    train_df = pd.read_parquet(DATA_PATH / "train.parquet")
    val_df = pd.read_parquet(DATA_PATH / "validation.parquet")

    texts, metadatas = [], []
    for split, df in [("train", train_df), ("val", val_df)]:
        paragraphs = df.drop_duplicates("context_id")
        rows = zip(paragraphs["title"], paragraphs["context"], paragraphs["context_id"])
        for title, context, cid in tqdm(rows, total=len(paragraphs), desc=f"Chunking {split}"):
            for part in splitter.split_text(context):
                texts.append(title + "\n" + part)
                metadatas.append({"split": split, "context_id": cid})

    db = get_db()

    batch_size = 5000
    for i in tqdm(range(0, len(texts), batch_size), desc="Embedding and indexing"):
        db.add_texts(texts[i:i + batch_size], metadatas=metadatas[i:i + batch_size])

    return db, texts


if __name__ == "__main__":
    print("Device:", DEVICE)
    db, texts = build_vectorstore()
    print("Total chunks:", len(texts))
    print("Records in DB:", db._collection.count())