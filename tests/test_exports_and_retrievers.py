import json
from types import SimpleNamespace as NS

import export_pgvector as PG
import export_pinecone as PC
import hot_index as H
import numpy as np
import pytest
import s3v_common as c
from conftest import FakeSSM

# ---------- Pinecone (fake Index mirroring pinecone 10.1.0 list/fetch shapes) ----------

class FakePineconeIndex:
    def __init__(self, data, drop=()):
        self.data, self.drop = data, set(drop)
        self.fetch_calls = []

    def list(self, prefix=None, limit=None, namespace=""):
        ids = sorted(k for k in self.data if not prefix or k.startswith(prefix))
        for i in range(0, len(ids), limit or 100):
            yield NS(vectors=[NS(id=x) for x in ids[i:i + (limit or 100)]])

    def fetch(self, ids, namespace=""):
        assert len(ids) <= 1000
        self.fetch_calls.append(len(ids))
        return NS(vectors={i: NS(values=self.data[i][0], metadata=self.data[i][1])
                           for i in ids if i not in self.drop})


def test_pinecone_export_pages_and_writes_jsonl(tmp_path):
    data = {f"a{i:03d}": ([0.1, 0.2, 0.3], {"genre": "doc", "n": i}) for i in range(250)}
    data["sparse"] = ([], {"x": 1})
    idx = FakePineconeIndex(data, drop={"a007"})
    out = tmp_path / "pc.jsonl"
    st = PC.ExportStats()
    n, dim, rejected = PC.write_all(PC.iter_records(idx, "en", key_prefix="en#", add_namespace=True, stats=st),
                                    str(out))
    assert (n, dim, rejected) == (249, 3, 0)  # one dropped by fetch, one sparse-only skipped
    assert st.missing == 1 and st.skipped_sparse == 1
    assert idx.fetch_calls == [100, 100, 51]
    first = json.loads(out.read_text().splitlines()[0])
    assert first == {"key": "en#a000", "vector": [0.1, 0.2, 0.3],
                     "metadata": {"genre": "doc", "n": 0, "pinecone_namespace": "en"}}


def test_pinecone_export_rejects_mixed_dimensions(tmp_path):
    idx = FakePineconeIndex({"a": ([0.1, 0.2], {}), "b": ([0.1], {})})
    with pytest.raises(c.RecordError, match="dimension 1 != 2"):
        PC.write_all(PC.iter_records(idx, ""), str(tmp_path / "x.jsonl"))
    assert list(tmp_path.iterdir()) == []  # atomic: no partial file, no temp file left


# ---------- pgvector ----------

def test_pgvector_query_quotes_identifiers():

    q = PG.build_query("public.docs", "id", "embedding", ["title"], "attrs", None, cast_vector=True)
    s = q.as_string(None)
    assert s == 'SELECT "id", "embedding"::vector, "title", "attrs" FROM "public"."docs" ORDER BY "id"'
    evil = PG.build_query('docs"; DROP TABLE x; --', "id", "embedding", [], None, None, False).as_string(None)
    assert '"docs""; DROP TABLE x; --"' in evil


def test_pgvector_row_to_record_handles_types():
    import datetime as dt
    import decimal
    import uuid

    from pgvector import Vector

    row = (42, Vector([1.0, 2.0]), dt.date(2026, 10, 1), decimal.Decimal("1.5"), uuid.UUID(int=1),
           {"tenant": "acme", "title": "ignored-dup", "nested": {"a": 1}, "gone": None})
    key, values, meta = PG.row_to_record(row, ["title", "price", "uid"], True, key_prefix="pg:")
    assert key == "pg:42" and values == [1.0, 2.0]
    assert meta["title"] == "2026-10-01" and meta["price"] == "1.5"
    assert meta["uid"] == "00000000-0000-0000-0000-000000000001"
    assert c.normalize_metadata(meta)["nested"] == '{"a":1}'
    assert "gone" not in c.normalize_metadata(meta)


def test_pgvector_numpy_vectors_accepted(tmp_path):
    rows = [(1, np.array([0.5, 0.25], dtype=np.float32)), (2, np.array([0.1, 0.2], dtype=np.float32))]
    n, dim, rejected = PG.write_all(iter(rows), [], False, str(tmp_path / "pg.jsonl"))
    assert (n, dim, rejected) == (2, 2, 0)


def test_pgvector_jsonb_array_raises_record_error():
    """D1: --jsonb-column value that is a JSON array raises RecordError."""
    from pgvector import Vector

    row = (1, Vector([1.0, 2.0]), ["not", "an", "object"])
    with pytest.raises(c.RecordError, match="1: --jsonb-column value is not a JSON object"):
        PG.row_to_record(row, [], True)


def test_pgvector_jsonb_scalar_raises_record_error():
    """D1: --jsonb-column value that is a scalar raises RecordError."""
    from pgvector import Vector

    row = (2, Vector([1.0, 2.0]), "just a string")
    with pytest.raises(c.RecordError, match="2: --jsonb-column value is not a JSON object"):
        PG.row_to_record(row, [], True)


# ---------- hot tier ----------

def test_hot_filter_and_merge():
    recs = [(1, {"key": "a", "metadata": {"tier": "gold", "ts": 10}}),
            (2, {"key": "b", "metadata": {"tier": "free", "ts": 99}}),
            (3, {"key": "c", "metadata": {"tier": ["gold", "x"], "ts": 5}})]
    kept = [r["key"] for _, r in H.filter_records(recs, {"tier": "gold"}, {"ts": 6})]
    assert kept == ["a"]
    merged = H.merge_by_distance([[{"key": "a", "distance": 0.3}, {"key": "b", "distance": 0.1}],
                                  [{"key": "a", "distance": 0.2}, {"key": "c", "distance": 0.5}]], 2, "cosine")
    assert [(m["key"], m["distance"]) for m in merged] == [("b", 0.1), ("a", 0.2)]


def test_hot_merge_needs_distances():
    with pytest.raises(ValueError, match="returnDistance"):
        H.merge_by_distance([[{"key": "a"}]], 1, "cosine")


def test_query_tiered_against_fake(fake_s3v):
    fake_s3v.add_index("docs-hot", dimension=2, vectors={"new": {"data": [1.0, 0.0], "metadata": {}}})
    fake_s3v.add_index("docs-202610230300", dimension=2, vectors={"old": {"data": [0.9, 0.1], "metadata": {}},
                                                                 "far": {"data": [0.0, 1.0], "metadata": {}}})
    res = H.query_tiered(fake_s3v, "bbb", ["docs-hot", "docs-202610230300"], [1.0, 0.0], top_k=2)
    assert [r["key"] for r in res] == ["new", "old"]


# ---------- retrievers (no network: fake client and embeddings) ----------

class FakeEmb:
    def embed_query(self, text):
        return [1.0, 0.0]

    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]


def test_langchain_retriever_follows_pointer_and_reads_text_key(fake_s3v):
    """Build the retriever ONCE, as the README snippet does, then flip."""
    import retriever_langchain as RL

    fake_s3v.add_index("docs-a0001", dimension=2, vectors={"k1": {"data": [1.0, 0.0], "metadata": {"text": "old", "src": "x"}}})
    fake_s3v.add_index("docs-b0002", dimension=2, vectors={"k2": {"data": [1.0, 0.0], "metadata": {"text": "new"}}})
    ssm = FakeSSM({"/p": "docs-a0001"})
    t = [0.0]
    r = RL.PointerAwareS3Vectors(bucket="bbb", pointer=c.CachedPointer(ssm, "/p", ttl=10, clock=lambda: t[0]),
                                 embedding=FakeEmb(), text_key="text", client=fake_s3v)
    retriever = r.as_retriever(k=1)
    docs = retriever.invoke("q")
    assert docs[0].page_content == "old" and docs[0].metadata == {"src": "x"} and docs[0].id == "k1"
    ssm.put_parameter(Name="/p", Value="docs-b0002", Type="String", Overwrite=True)
    t[0] = 9
    assert retriever.invoke("q")[0].page_content == "old"   # inside the TTL
    t[0] = 10
    assert retriever.invoke("q")[0].page_content == "new"   # same retriever object, new index


def test_langchain_default_text_key_returns_empty_content(fake_s3v):
    """The failure mode the README warns about."""
    from langchain_aws.vectorstores import AmazonS3Vectors

    fake_s3v.add_index("docs-a0001", dimension=2, vectors={"k1": {"data": [1.0, 0.0], "metadata": {"text": "hello"}}})
    store = AmazonS3Vectors(vector_bucket_name="bbb", index_name="docs-a0001", embedding=FakeEmb(), client=fake_s3v)
    assert store.similarity_search("q", k=1)[0].page_content == ""


def test_llamaindex_store_needs_text_field(fake_s3v):
    from llama_index.core.vector_stores.types import VectorStoreQuery
    from llama_index.vector_stores.s3 import S3VectorStore

    fake_s3v.add_index("docs-a0001", dimension=2, vectors={"k1": {"data": [1.0, 0.0], "metadata": {"text": "hello", "src": "x"}}})
    session = NS(client=lambda name: fake_s3v)
    store = S3VectorStore(index_name_or_arn="docs-a0001", bucket_name_or_arn="bbb", text_field="text")
    store._session = session
    res = store.query(VectorStoreQuery(query_embedding=[1.0, 0.0], similarity_top_k=1))
    assert res.nodes[0].get_content() == "hello" and res.ids == ["k1"]


def test_query_tiered_caps_top_k_at_one_page(fake_s3v):
    fake_s3v.add_index("docs-hot", dimension=2)
    fake_s3v.add_index("docs-202610230300", dimension=2)
    with pytest.raises(ValueError, match="1-100"):
        H.query_tiered(fake_s3v, "bbb", ["docs-hot", "docs-202610230300"], [1.0, 0.0], top_k=101)
    assert H.check_top_k(100) == 100


def test_hot_query_resolves_cold_index_from_pointer():
    ssm = FakeSSM({"/p": "docs-202610230300"})
    assert H.resolve_indexes(["docs-hot"], ssm, "/p") == ["docs-hot", "docs-202610230300"]
    with pytest.raises(ValueError, match="hot index and a full index"):
        H.resolve_indexes(["docs-hot"])


def test_hot_query_cli_rejects_top_k_over_100(tmp_path, monkeypatch):
    import load_s3vectors as L

    monkeypatch.setattr(L, "make_client", lambda region: None)
    q = tmp_path / "q.json"
    q.write_text("[1.0, 0.0]")
    with pytest.raises(SystemExit, match="top_k must be 1-100"):
        H.main(["query", "--bucket", "bbb", "--index", "a-hot", "--index", "b-full",
                "--vector-json", str(q), "--top-k", "500"])


def test_llamaindex_embedder_sends_dimensions_to_titan_v2():
    import io

    import retriever_llamaindex as RLI

    seen = []

    class FakeBedrock:
        def invoke_model(self, **kw):
            seen.append(kw)
            return {"body": io.BytesIO(json.dumps({"embedding": [0.1, 0.2]}).encode())}

    emb = RLI.make_embed_model("amazon.titan-embed-text-v2:0", FakeBedrock(), 512)
    assert emb.get_query_embedding("hi") == [0.1, 0.2]
    assert json.loads(seen[0]["body"]) == {"inputText": "hi", "dimensions": 512}
    emb = RLI.make_embed_model("amazon.titan-embed-text-v2:0", FakeBedrock(), None)
    emb.get_query_embedding("hi")
    assert json.loads(seen[1]["body"]) == {"inputText": "hi"}


def test_llamaindex_retriever_follows_pointer(fake_s3v):
    import retriever_llamaindex as RLI
    from llama_index.core.embeddings import MockEmbedding

    fake_s3v.add_index("docs-a0001", dimension=2, vectors={"k1": {"data": [1.0, 0.0], "metadata": {"text": "old"}}})
    fake_s3v.add_index("docs-b0002", dimension=2, vectors={"k2": {"data": [1.0, 0.0], "metadata": {"text": "new"}}})
    ssm = FakeSSM({"/p": "docs-a0001"})
    t = [0.0]
    r = RLI.PointerAwareRetriever(bucket="bbb", pointer=c.CachedPointer(ssm, "/p", ttl=10, clock=lambda: t[0]),
                                  text_key="text", embed_model=MockEmbedding(embed_dim=2),
                                  session=NS(client=lambda name: fake_s3v), k=1)
    assert r.retrieve("q")[0].node.get_content() == "old"
    ssm.put_parameter(Name="/p", Value="docs-b0002", Type="String", Overwrite=True)
    t[0] = 5
    assert r.retrieve("q")[0].node.get_content() == "old"
    t[0] = 10
    assert r.retrieve("q")[0].node.get_content() == "new"


def test_llamaindex_retriever_is_a_base_retriever_and_reads_the_metric(fake_s3v):
    import retriever_llamaindex as RLI
    from llama_index.core.base.base_retriever import BaseRetriever
    from llama_index.core.embeddings import MockEmbedding

    fake_s3v.add_index("docs-a0001", dimension=2, metric="euclidean",
                       vectors={"k1": {"data": [1.0, 0.0], "metadata": {"text": "old"}}})
    ssm = FakeSSM({"/p": "docs-a0001"})
    r = RLI.PointerAwareRetriever(bucket="bbb", pointer=c.CachedPointer(ssm, "/p"), text_key="text",
                                  embed_model=MockEmbedding(embed_dim=2),
                                  session=NS(client=lambda name: fake_s3v), k=1)
    assert isinstance(r, BaseRetriever)
    assert r.retrieve("q")[0].node.get_content() == "old"  # through the public BaseRetriever API
    assert r.retriever()._vector_store.distance_metric == "euclidean"
