import asyncio
import json
import os
import re
import uuid
from typing import Any, Generator, List, Dict

from dotenv import load_dotenv
from fastapi import FastAPI
from openai import OpenAI
from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.http.models import VectorParams, CollectionInfo, Record, ScoredPoint, Filter, FieldCondition, \
    MatchText
from qdrant_client.models import Distance, PointStruct
from tqdm import tqdm

load_dotenv()

app = FastAPI()

COLLECTION_NAME = "arxiv_papers"
FILEPATH = "/Users/aweeraso/Downloads/ml-arxiv-embeddings.json"
MODEL = "text-embedding-ada-002"


class SearchRequest(BaseModel):
    """
    Model representing a search request sent by a client.

    Attributes:
        query (str): The search query string provided by the client.
        top_n (int | None): The number of top search results to return.
                            Defaults to 5 if not provided.
    """
    query: str
    top_n: int | None = 5


class SearchResult(BaseModel):
    """
    Model representing an individual search result.

    Attributes:
        id (str): Unique identifier for the search result item.
        payload (Dict): A dictionary containing additional data or metadata about the item.
        score (float): The relevance score of the search result, typically used for ranking.
    """
    id: str
    payload: Dict[str, Any]
    score: float


class SearchResponse(BaseModel):
    """
    Model representing the response returned to a client after a search.

    Attributes:
        results (List[SearchResult]): A list containing the top matching search results.
    """
    results: List[SearchResult]


@app.post("/search", response_model=SearchResponse)
async def search(request: SearchRequest):
    target_vector = generate_embeddings(request.query)
    author = extract_author(request.query)

    similar_points = find_similar_items(
        collection_name=COLLECTION_NAME,
        vector=target_vector,
        author=author,
        top_n=request.top_n
    )

    return SearchResponse(
        results=[SearchResult(
            id=p.id,
            payload=p.payload,
            score=p.score
        ) for p in similar_points]
    )


llm = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL")
)


def setup_client(host: str, port: int):
    return QdrantClient(host=host, port=port, timeout=120)


def create_collection(collection_name: str):
    if not client.collection_exists(collection_name=collection_name):
        vectors_config = VectorParams(
            size=1536,
            distance=Distance.COSINE
        )
        client.create_collection(
            collection_name=collection_name,
            vectors_config=vectors_config
        )


def stream_json(file_path: str) -> Generator[Any, Any, None]:
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def load_vectors_to_qdrant(collection_name: str, file_path: str, batch_size: int = 500) -> None:
    collection: CollectionInfo = client.get_collection(collection_name=collection_name)
    if collection.points_count >= 411120:
        return

    batch = []
    total_records = 0

    for record in tqdm(stream_json(file_path), total=411323):
        if "embedding" not in record:
            continue

        payload = {k: v for k, v in record.items() if k != "embedding"}

        point = PointStruct(
            id=str(uuid.uuid5(namespace=uuid.NAMESPACE_DNS, name=record["id"])),
            vector=record["embedding"],
            payload=payload
        )
        batch.append(point)

        if len(batch) >= batch_size:
            client.upsert(
                collection_name=COLLECTION_NAME,
                points=batch
            )
            total_records += len(batch)
            batch = []

    if batch:
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=batch
        )
        total_records += len(batch)


def find_similar_items(collection_name: str, vector: List[float], author: str | None, top_n: int = 5) -> List[ScoredPoint]:
    query_filter = None
    if author:
        query_filter = Filter(
            must=FieldCondition(
                key="authors",
                match=MatchText(text=author)
            )
        )
    return client.query_points(
        collection_name=collection_name,
        query=vector,
        query_filter=query_filter,
        limit=top_n,
        with_payload=True
    ).points


def find_vector(collection_name: str, id: str) -> List[float]:
    results: List[Record] = client.retrieve(
        collection_name=collection_name,
        ids=[str(uuid.uuid5(uuid.NAMESPACE_DNS, id))],
        with_vectors=True
    )
    if not results:
        raise LookupError(f"Could not find point with id: {id}")

    point = results[0]
    return point.vector


def extract_author(query: str) -> str | None:
    pattern = r"by\s+([A-Za-z\s\-]+)"
    match = re.search(pattern, query)
    return match.group(1) if match else None


def pre_process_query(query: str) -> str:
    return query.replace("\n", "")


def generate_embeddings(raw_query: str) -> List[float]:
    query = pre_process_query(raw_query)
    data = llm.embeddings.create(
        model=MODEL,
        input=query
    ).data[0]
    return data.embedding

client = setup_client(host="localhost", port=6333)


async def main():
    query = "Mentions of point clouds by Tian-Xing Xu"

    create_collection(collection_name=COLLECTION_NAME)
    load_vectors_to_qdrant(collection_name=COLLECTION_NAME, file_path=FILEPATH)

    target_vector = generate_embeddings(query)
    author = extract_author(query)
    similar_points = find_similar_items(
        collection_name=COLLECTION_NAME,
        vector=target_vector,
        author=author,
        top_n=3
    )
    print([p.payload.get("id") for p in similar_points])


if __name__ == "__main__":
    asyncio.run(main())