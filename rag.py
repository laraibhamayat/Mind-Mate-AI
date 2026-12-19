
from pathlib import Path

import faiss
import numpy as np

from sentence_transformers import SentenceTransformer


KNOWLEDGE_FOLDER = Path("knowledge_base")


def split_text(text, chunk_size=700, overlap=100):
    """
    Split a document into overlapping text chunks.
    """

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


def build_knowledge_base():
    """
    Load knowledge documents, generate embeddings,
    and build a FAISS vector index.
    """

    documents = []

    for file_path in KNOWLEDGE_FOLDER.glob("*.txt"):

        text = file_path.read_text(
            encoding="utf-8"
        )

        chunks = split_text(text)

        for chunk in chunks:

            documents.append({
                "text": chunk,
                "source": file_path.name
            })

    if not documents:

        raise ValueError(
            "No documents found in knowledge_base folder."
        )

    model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    texts = [
        document["text"]
        for document in documents
    ]

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings = np.asarray(
        embeddings,
        dtype="float32"
    )

    index = faiss.IndexFlatIP(
        embeddings.shape[1]
    )

    index.add(embeddings)

    return {
        "index": index,
        "documents": documents,
        "model": model
    }


def retrieve_context(
    knowledge_base,
    query,
    k=3
):
    """
    Retrieve the most relevant chunks
    for a user query.
    """

    model = knowledge_base["model"]

    index = knowledge_base["index"]

    documents = knowledge_base["documents"]

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype="float32"
    )

    k = min(k, len(documents))

    scores, indices = index.search(
        query_embedding,
        k
    )

    retrieved_chunks = []

    sources = []

    for idx in indices[0]:

        if idx < 0:
            continue

        document = documents[idx]

        retrieved_chunks.append(
            document["text"]
        )

        sources.append(
            document["source"]
        )

    context = "\n\n".join(
        retrieved_chunks
    )

    unique_sources = list(
        dict.fromkeys(sources)
    )

    return context, unique_sources

