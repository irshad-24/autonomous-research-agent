"""Local-only semantic memory service. All Chroma native code runs here."""
import os
from functools import lru_cache
from typing import Literal
from uuid import UUID
from fastapi import FastAPI, Depends
from pydantic import BaseModel, Field

app = FastAPI(title='Research topic memory')


@lru_cache(maxsize=1)
def get_collection():
    import chromadb
    client = chromadb.PersistentClient(path=os.getenv('CHROMA_DATA_DIR', '/data/chroma'))
    return client.get_or_create_collection('research_topics')


class Topic(BaseModel):
    execution_id: UUID
    topic: str = Field(min_length=1, max_length=1500)
    status: Literal['completed', 'partial']


class Recall(BaseModel):
    query: str = Field(min_length=1, max_length=2000)


@app.get('/health')
def health(collection=Depends(get_collection)):
    return {'status': 'healthy', 'count': collection.count()}


@app.get('/count')
def count(collection=Depends(get_collection)):
    return {'count': collection.count()}


@app.post('/remember')
def remember(topic: Topic, collection=Depends(get_collection)):
    collection.upsert(ids=[str(topic.execution_id)], documents=[topic.topic],
                      metadatas=[{'status': topic.status}])
    return {'stored': True}


@app.post('/recall')
def recall(request: Recall, collection=Depends(get_collection)):
    n = min(3, collection.count())
    if not n:
        return {'results': []}
    result = collection.query(query_texts=[request.query], n_results=n, include=['documents', 'metadatas'])
    return {'results': [{'execution_id': i, 'topic': d[:500], 'status': m['status']}
                        for i,d,m in zip(result['ids'][0], result['documents'][0], result['metadatas'][0])]}
