#!/usr/bin/env python3
"""LlamaIndex retriever over S3 Vectors that follows the SSM index pointer.

S3VectorStore with text_field=None expects LlamaIndex's own "_node_content"
metadata. Data migrated from Pinecone or pgvector does not have it, so pass
text_field=<your text key> or node parsing fails.

PointerAwareRetriever is a LlamaIndex BaseRetriever, so it works in query
engines and agents. It re-reads the pointer every --pointer-ttl seconds and
rebuilds the store when the index name changes, so a long-running process
moves to the new index after the nightly flip without a restart. It reads the
distance metric from GetIndex, so scores are right on a euclidean index.

--dimensions is passed to BedrockEmbedding as additional_kwargs={"dimensions": n}.
llama-index-embeddings-bedrock 0.10.0 only forwards it when model_name is
exactly "amazon.titan-embed-text-v2:0" and raises ValueError otherwise.

IAM: s3vectors:QueryVectors, s3vectors:GetVectors (the store sets
returnMetadata=True) and s3vectors:GetIndex on the index, ssm:GetParameter on
the pointer, and bedrock:InvokeModel for the query embedding.

Example:
  python scripts/retriever_llamaindex.py --bucket amzn-s3-demo-vector-bucket \
      --pointer /vectors/docs/active --text-key text "how do I rotate keys"
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Any

import s3v_common as c
from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle


def build_retriever(bucket: str, index_name: str, text_key: str, embed_model, session, k: int = 4,
                    distance_metric: str = "cosine"):
    from llama_index.core import VectorStoreIndex
    from llama_index.vector_stores.s3 import S3VectorStore

    store = S3VectorStore(
        index_name_or_arn=index_name,
        bucket_name_or_arn=bucket,
        text_field=text_key,
        distance_metric=distance_metric,
        sync_session=session,
    )
    return VectorStoreIndex.from_vector_store(store, embed_model=embed_model).as_retriever(similarity_top_k=k)


class PointerAwareRetriever(BaseRetriever):
    """Rebuilds the LlamaIndex retriever whenever the pointer names a new index."""

    def __init__(self, *, bucket: str, pointer: c.CachedPointer, text_key: str, embed_model, session, k: int = 4):
        super().__init__()
        self.bucket, self.pointer, self.text_key = bucket, pointer, text_key
        self.embed_model, self.session, self.k = embed_model, session, k
        self._retriever = None
        self._index: str | None = None

    def _distance_metric(self, index: str) -> str:
        info = self.session.client("s3vectors").get_index(vectorBucketName=self.bucket, indexName=index)["index"]
        return info["distanceMetric"]

    def retriever(self):
        index = self.pointer.get()
        if self._retriever is None or index != self._index:
            self._retriever = build_retriever(self.bucket, index, self.text_key, self.embed_model, self.session,
                                              self.k, distance_metric=self._distance_metric(index))
            self._index = index
        return self._retriever

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        return self.retriever().retrieve(query_bundle)


def make_embed_model(model_id: str, client, dimensions: int | None):
    from llama_index.embeddings.bedrock import BedrockEmbedding

    extra: dict[str, Any] = {"dimensions": dimensions} if dimensions else {}
    return BedrockEmbedding(model_name=model_id, client=client, additional_kwargs=extra)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("query")
    p.add_argument("--bucket", required=True)
    p.add_argument("--pointer", default="/vectors/docs/active")
    p.add_argument("--pointer-ttl", type=float, default=60.0)
    p.add_argument("--text-key", default="text")
    p.add_argument("--model-id", default="amazon.titan-embed-text-v2:0",
                   help="must be the model that produced the stored vectors")
    p.add_argument("--dimensions", type=int, help="Titan V2 output size (1024, 512, 256); must match the index")
    p.add_argument("--region", default=os.environ.get("AWS_REGION"))
    p.add_argument("-k", type=int, default=4)
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    import boto3

    session = boto3.Session(region_name=a.region)
    embed = make_embed_model(a.model_id, session.client("bedrock-runtime"), a.dimensions)
    ptr = c.CachedPointer(session.client("ssm"), a.pointer, ttl=a.pointer_ttl)
    r = PointerAwareRetriever(bucket=a.bucket, pointer=ptr, text_key=a.text_key, embed_model=embed,
                              session=session, k=a.k)
    print(f"index: {ptr.get()}", file=sys.stderr)
    for hit in r.retrieve(a.query):
        print(f"{hit.score:.4f}\t{hit.node.get_content()[:200]!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
