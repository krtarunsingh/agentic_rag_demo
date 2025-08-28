import os, glob, argparse
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext
from llama_index.core.node_parser import SimpleNodeParser
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

def build(data_dir: str, storage_dir: str, emb_model: str):
    os.makedirs(storage_dir, exist_ok=True)
    reader = SimpleDirectoryReader(input_dir=data_dir, required_exts=[".md", ".txt"])
    docs = reader.load_data()
    embed_model = HuggingFaceEmbedding(model_name=emb_model)
    nodes = SimpleNodeParser.from_defaults().get_nodes_from_documents(docs)
    index = VectorStoreIndex.from_documents(docs, embed_model=embed_model)
    index.storage_context.persist(persist_dir=storage_dir)
    print(f"[OK] Index built at {storage_dir} using {emb_model}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="./data/docs")
    ap.add_argument("--storage_dir", default="./storage")
    ap.add_argument("--emb_model", default="BAAI/bge-base-en-v1.5")
    args = ap.parse_args()
    build(args.data_dir, args.storage_dir, args.emb_model)
