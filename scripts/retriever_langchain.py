#!/usr/bin/env python3
"""LangChain retriever over S3 Vectors that follows the SSM index pointer.

The active index name lives in an SSM String parameter (default
/vectors/docs/active). The nightly re-embed job flips it. The retriever from
PointerAwareS3Vectors.as_retriever() resolves the store on every query (the
pointer itself is re-read at most every --pointer-ttl seconds), so a retriever
you build once keeps working after a flip, with no restart.

Switch-over from Pinecone or PGVector: replace the vector store, keep the
same embedding model, and set page_content_metadata_key to the metadata key
that holds your text. AmazonS3Vectors defaults to "_page_content" and returns
empty page_content when that key is missing.

It reads the distance metric from GetIndex when the index changes, as the
LlamaIndex retriever does.

IAM: s3vectors:QueryVectors, s3vectors:GetVectors (LangChain always sets
returnMetadata=True) and s3vectors:GetIndex on the index, ssm:GetParameter on
the pointer, and bedrock:InvokeModel for the query embedding.

Example:
  python scripts/retriever_langchain.py --bucket amzn-s3-demo-vector-bucket \
      --pointer /vectors/docs/active --text-key text "how do I rotate keys"
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

import s3v_common as c
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever


class PointerRetriever(BaseRetriever):
    """LangChain retriever that asks its owner for the current store on every
    query. ``store.as_retriever()`` would bind one store (one index) when it is
    called and keep querying that index after the pointer flips."""

    owner: Any
    k: int = 4
    filter: dict | None = None

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        return self.owner.store().similarity_search(query, k=self.k, filter=self.filter)


class PointerAwareS3Vectors:
    """Builds an AmazonS3Vectors store for whatever index the pointer names."""

    def __init__(self, *, bucket: str, pointer: c.CachedPointer, embedding, text_key: str,
                 distance_metric: str | None = None, client=None):
        self.bucket, self.pointer, self.embedding = bucket, pointer, embedding
        self.text_key, self.distance_metric, self.client = text_key, distance_metric, client
        self._store = None
        self._store_index: str | None = None

    def _metric(self, index: str) -> str:
        """The distance metric for ``index``: the one passed in, else the one
        GetIndex reports (langchain-aws picks its relevance-score function from
        it, so a wrong value gives wrong scores on a euclidean index)."""
        if self.distance_metric:
            return self.distance_metric
        if self.client is None:
            return "cosine"
        return self.client.get_index(vectorBucketName=self.bucket, indexName=index)["index"]["distanceMetric"]

    def store(self):
        from langchain_aws.vectorstores import AmazonS3Vectors

        index = self.pointer.get()
        if self._store is None or index != self._store_index:
            self._store = AmazonS3Vectors(
                vector_bucket_name=self.bucket,
                index_name=index,
                embedding=self.embedding,
                distance_metric=self._metric(index),
                page_content_metadata_key=self.text_key,
                create_index_if_not_exist=False,  # a bad pointer must fail, not create an empty index
                client=self.client,
            )
            self._store_index = index
        return self._store

    def as_retriever(self, k: int = 4, filter: dict | None = None) -> PointerRetriever:
        return PointerRetriever(owner=self, k=k, filter=filter)

    def search(self, query: str, k: int = 4, filter: dict | None = None):
        return self.store().similarity_search_with_score(query, k=k, filter=filter)


def build(bucket: str, pointer_name: str, text_key: str, model_id: str, region: str | None,
          dimensions: int | None, ttl: float) -> PointerAwareS3Vectors:
    import boto3
    from langchain_aws import BedrockEmbeddings

    session = boto3.Session(region_name=region)
    kwargs: dict[str, Any] = {"model_id": model_id, "client": session.client("bedrock-runtime")}
    if dimensions:
        kwargs["dimensions"] = dimensions
    emb = BedrockEmbeddings(**kwargs)
    ptr = c.CachedPointer(session.client("ssm"), pointer_name, ttl=ttl)
    return PointerAwareS3Vectors(bucket=bucket, pointer=ptr, embedding=emb, text_key=text_key,
                                 client=session.client("s3vectors"))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("query")
    p.add_argument("--bucket", required=True)
    p.add_argument("--pointer", default="/vectors/docs/active", help="SSM parameter holding the active index name")
    p.add_argument("--pointer-ttl", type=float, default=60.0)
    p.add_argument("--text-key", default="text", help="metadata key holding the chunk text")
    p.add_argument("--model-id", default="amazon.titan-embed-text-v2:0",
                   help="must be the model that produced the stored vectors")
    p.add_argument("--dimensions", type=int, help="Titan V2 output size (1024, 512, 256)")
    p.add_argument("--region", default=os.environ.get("AWS_REGION"))
    p.add_argument("-k", type=int, default=4)
    p.add_argument("--filter-json", help='S3 Vectors filter, e.g. {"tenant": "acme"}')
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    r = build(a.bucket, a.pointer, a.text_key, a.model_id, a.region, a.dimensions, a.pointer_ttl)
    flt = json.loads(a.filter_json) if a.filter_json else None
    print(f"index: {r.pointer.get()}", file=sys.stderr)
    for doc, dist in r.search(a.query, k=a.k, filter=flt):
        print(json.dumps({"id": doc.id, "distance": dist, "text": doc.page_content[:200], "metadata": doc.metadata},
                         ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
