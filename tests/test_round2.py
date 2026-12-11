"""Tests for the second review round: pointer validation, TLS check, hot-index
inputs, NaN and array metadata, re-embed edge cases, and the mutations the
first suite let through (hot-index mode and metric, previous_target)."""
from __future__ import annotations

import datetime as dt
import io
import json
import logging
import os
import stat
import uuid
from decimal import Decimal
from types import SimpleNamespace as NS

import export_pgvector as PG
import hot_index as H
import load_s3vectors as L
import numpy as np
import pytest
import reembed_nightly as R
import s3v_common as c
from conftest import FakeS3Vectors, FakeSSM, client_error, unit

NOW = dt.datetime(2026, 10, 23, 3, 0, tzinfo=dt.UTC)
PTR = "/vectors/docs/active"
SRC = "docs-202610220300"
NEW = "docs-202610230300"


def seed(fake, name, n, dim=8, created=None, nf=("text",)):
    rng = np.random.default_rng(7)
    vecs = {f"doc-{i:04d}": {"data": unit(rng, dim), "metadata": {"text": f"chunk {i}"}} for i in range(n)}
    fake.add_index(name, dimension=dim, nf=list(nf), created=created, vectors=vecs)


def embedder(dim):
    def embed(texts):
        return [unit(np.random.default_rng(abs(hash(t)) % 2**32), dim) for t in texts]
    return embed


def run(fake, ssm, **kw):
    args = {"s3v": fake, "ssm": ssm, "embed_factory": embedder, "bucket": "bbb", "prefix": "docs", "pointer": PTR,
            "text_key": "text", "dimension": None, "grace_days": 3, "keep": 2, "now": NOW, "sleep": lambda s: None}
    args.update(kw)
    return R.run(**args)


# ---------- VS-3: the pointer value must be an index name ----------

@pytest.mark.parametrize("bad", ["", "a", "../other", "UPPER", "has space", "x" * 64, "-lead"])
def test_read_pointer_refuses_a_value_that_is_not_an_index_name(bad):
    with pytest.raises(ValueError, match="not an index name"):
        c.read_pointer(FakeSSM({PTR: bad}), PTR)


def test_cached_pointer_does_not_serve_a_bad_value_from_cache():
    ssm = FakeSSM({PTR: "docs-a0001"})
    t = [0.0]
    ptr = c.CachedPointer(ssm, PTR, ttl=10, clock=lambda: t[0])
    assert ptr.get() == "docs-a0001"
    ssm.put_parameter(Name=PTR, Value="../evil", Type="String", Overwrite=True)
    t[0] = 10
    with pytest.raises(ValueError):  # a bad value is an error, not a fallback to the old one
        ptr.get()


# ---------- VT-7: an SSM error after the TTL keeps the last good value ----------

def test_cached_pointer_keeps_the_last_value_when_ssm_fails_after_the_ttl(caplog):
    ssm = FakeSSM({PTR: "docs-a0001"})
    t = [0.0]
    ptr = c.CachedPointer(ssm, PTR, ttl=10, clock=lambda: t[0])
    assert ptr.get() == "docs-a0001"
    orig = ssm.get_parameter

    def boom(Name):
        raise client_error("ThrottlingException", "GetParameter", 400)

    ssm.get_parameter = boom
    t[0] = 11
    with caplog.at_level(logging.WARNING, logger="s3v_common"):
        assert ptr.get() == "docs-a0001"
    assert "could not re-read pointer" in caplog.text
    t[0] = 12
    assert ptr.get() == "docs-a0001"  # still retrying on each call, not waiting for another TTL
    ssm.get_parameter = orig
    ssm.put_parameter(Name=PTR, Value="docs-b0002", Type="String", Overwrite=True)
    assert ptr.get() == "docs-b0002"


def test_cached_pointer_raises_when_there_is_no_value_to_fall_back_on():
    class Down:
        def get_parameter(self, Name):
            raise client_error("ThrottlingException", "GetParameter", 400)

    with pytest.raises(Exception, match="ThrottlingException"):
        c.CachedPointer(Down(), PTR).get()


# ---------- VS-5: TLS for the Postgres export ----------

@pytest.mark.parametrize("dsn", ["postgresql://u@h/db", "postgresql://u@h/db?sslmode=prefer",
                                 "host=h dbname=d sslmode=allow", "host=h dbname=d sslmode=disable"])
def test_pgvector_refuses_a_dsn_without_a_tls_sslmode(dsn, monkeypatch):
    monkeypatch.delenv("PGSSLMODE", raising=False)
    with pytest.raises(ValueError, match="--allow-insecure"):
        PG.check_tls(dsn)


@pytest.mark.parametrize("dsn", ["postgresql://u@h/db?sslmode=require", "postgresql://u@h/db?sslmode=verify-ca",
                                 "host=h dbname=d sslmode=verify-full"])
def test_pgvector_accepts_tls_sslmodes(dsn, monkeypatch):
    monkeypatch.delenv("PGSSLMODE", raising=False)
    assert PG.check_tls(dsn) in PG.TLS_MODES


def test_pgvector_honors_pgsslmode_and_allow_insecure(monkeypatch, caplog):
    monkeypatch.setenv("PGSSLMODE", "verify-full")
    assert PG.check_tls("postgresql://u@h/db") == "verify-full"
    monkeypatch.delenv("PGSSLMODE")
    with caplog.at_level(logging.WARNING, logger="export_pgvector"):
        assert PG.check_tls("postgresql://u@h/db", allow_insecure=True) is None
    assert "sslmode" in caplog.text


def test_pgvector_main_stops_before_connecting_on_an_insecure_dsn(tmp_path, monkeypatch):
    monkeypatch.delenv("PGSSLMODE", raising=False)
    monkeypatch.setattr(PG, "connect_read_only", lambda dsn: pytest.fail("connected"))
    monkeypatch.setenv("PG_DSN", "postgresql://h/db")
    with pytest.raises(SystemExit, match="sslmode"):
        PG.main(["--table", "docs", "--out", str(tmp_path / "o.jsonl")])


# ---------- VS-6: checkpoint is 0600 ----------

def test_checkpoint_is_private(tmp_path):
    src = tmp_path / "in.jsonl"
    src.write_text('{"key": "a"}\n')
    ck = tmp_path / "load.checkpoint"
    c.write_checkpoint(str(ck), str(src), 1)
    assert stat.S_IMODE(os.stat(ck).st_mode) == 0o600
    assert c.read_checkpoint(str(ck), str(src)) == 1
    c.write_checkpoint(str(ck), str(src), 5)
    assert c.read_checkpoint(str(ck), str(src)) == 5
    assert [p.name for p in tmp_path.iterdir() if ".tmp" in p.name] == []


# ---------- VT-1: hot-index build survives bad input lines ----------

def test_filter_records_passes_non_objects_through():
    bad = c.MalformedLine("invalid JSON (x)")
    got = list(H.filter_records([(1, bad), (2, [1, 2]), (3, {"metadata": "x"}),
                                 (4, {"key": "a", "metadata": {"tier": "gold"}})], {"tier": "gold"}, {}))
    assert [n for n, _ in got] == [1, 2, 4]


def test_hot_build_rejects_bad_lines_instead_of_crashing(tmp_path, monkeypatch, fake_s3v):
    monkeypatch.setattr(L, "make_client", lambda region: fake_s3v)
    src = tmp_path / "in.jsonl"
    src.write_text(json.dumps({"key": "a", "vector": [1, 2], "metadata": {"tier": "gold"}}) + "\n"
                   '{"key": "b", "vector": [1,\n[1, 2, 3]\n')
    rej = tmp_path / "r.jsonl"
    rc = H.main(["build", "--input", str(src), "--bucket", "bbb", "--hot-index", "hot-docs", "--create-index",
                 "--dimension", "2", "--eq", "tier=gold", "--rejects", str(rej)])
    assert rc == 1
    assert list(fake_s3v.indexes["hot-docs"]["vectors"]) == ["a"]
    assert len(rej.read_text().splitlines()) == 2


# ---------- VT-8 / VT-14b: hot build uses the index's mode and metric ----------

BIG_FILTERABLE = {"tier": "gold", "tags": ["abcdefghij" * 2] * 150}   # about 3.3 KB filterable


def _hot_build(tmp_path, monkeypatch, fake, records, name="hot-docs"):
    monkeypatch.setattr(L, "make_client", lambda region: fake)
    src = tmp_path / "in.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in records))
    return H.main(["build", "--input", str(src), "--bucket", "bbb", "--hot-index", name, "--dimension", "2",
                   "--eq", "tier=gold", "--rejects", str(tmp_path / "r.jsonl")])


def test_hot_build_applies_the_enhanced_limits_of_the_hot_index(tmp_path, monkeypatch, fake_s3v):
    fake_s3v.add_index("hot-docs", dimension=2, index_mode="ENHANCED")
    rec = {"key": "a", "vector": [1, 2], "metadata": BIG_FILTERABLE}
    assert _hot_build(tmp_path, monkeypatch, fake_s3v, [rec]) == 0
    assert list(fake_s3v.indexes["hot-docs"]["vectors"]) == ["a"]


def test_hot_build_applies_the_classic_limits_of_the_hot_index(tmp_path, monkeypatch, fake_s3v):
    fake_s3v.add_index("hot-docs", dimension=2, index_mode="CLASSIC")
    rec = {"key": "a", "vector": [1, 2], "metadata": BIG_FILTERABLE}
    assert _hot_build(tmp_path, monkeypatch, fake_s3v, [rec]) == 1
    assert fake_s3v.indexes["hot-docs"]["vectors"] == {}


def test_hot_build_rejects_zero_vectors_on_a_cosine_index_only(tmp_path, monkeypatch):
    rec = {"key": "z", "vector": [0, 0], "metadata": {"tier": "gold"}}
    cos = FakeS3Vectors()
    cos.add_index("hot-docs", dimension=2, metric="cosine")
    assert _hot_build(tmp_path, monkeypatch, cos, [rec]) == 1
    assert cos.indexes["hot-docs"]["vectors"] == {}
    euc = FakeS3Vectors()
    euc.add_index("hot-docs", dimension=2, metric="euclidean")
    assert _hot_build(tmp_path, monkeypatch, euc, [rec]) == 0
    assert list(euc.indexes["hot-docs"]["vectors"]) == ["z"]


# ---------- VT-2: NaN and Infinity inside metadata ----------

@pytest.mark.parametrize("meta", [{"scores": [1.0, float("nan")]}, {"scores": [float("inf")]},
                                  {"nested": {"x": float("nan")}}, {"nested": [{"x": float("inf")}]},
                                  {"x": float("nan")}])
def test_non_finite_numbers_in_metadata_are_rejected(meta):
    with pytest.raises(c.RecordError):
        c.validate_record({"key": "k", "vector": [1.0, 2.0], "metadata": meta}, 2)


def test_jsonl_writer_never_writes_bare_nan():
    fh = io.StringIO()
    with pytest.raises(c.RecordError):
        c.write_jsonl_record(fh, "k", [1.0, 2.0], {"scores": [1.0, float("nan")]})
    assert fh.getvalue() == ""
    c.write_jsonl_record(fh, "k", [1.0, 2.0], {"scores": [1.0, 2.5]})
    assert json.loads(fh.getvalue())["metadata"] == {"scores": [1.0, 2.5]}


# ---------- VT-3: array columns from Postgres ----------

def test_pgvector_array_columns_are_converted_element_by_element(tmp_path):
    u = uuid.UUID("12345678-1234-5678-1234-567812345678")
    rows = [("1", np.array([1.0, 2.0], dtype=np.float32), [Decimal("1.5"), Decimal(2)],
             [dt.date(2026, 1, 2)], [u], {"when": dt.datetime(2026, 1, 2, 3, 4)}),
            ("2", np.array([1.0, 2.0], dtype=np.float32), [1.0, float("nan")], None, None, None),
            ("3", np.array([3.0, 4.0], dtype=np.float32), [], [], [], None)]
    out = tmp_path / "o.jsonl"
    rej = tmp_path / "r.jsonl"
    n, dim, rejected = PG.write_all(rows, ["nums", "days", "ids", "doc"], False, str(out), rejects_path=str(rej))
    assert (n, dim, rejected) == (2, 2, 1)   # the NaN row is rejected, the export goes on
    first = json.loads(out.read_text().splitlines()[0])
    assert first["metadata"] == {"nums": ["1.5", "2"], "days": ["2026-01-02"], "ids": [str(u)],
                                 "doc": json.dumps({"when": "2026-01-02T03:04:00"}, separators=(",", ":"))}
    assert json.loads(rej.read_text())["key"] == "2"


# ---------- VT-4 / VT-5: re-embed edge cases ----------

def test_empty_source_index_is_not_flipped_to(fake_s3v):
    fake_s3v.add_index(SRC, dimension=8, nf=["text"])
    ssm = FakeSSM({PTR: SRC})
    with pytest.raises(R.ValidationFailed, match="nothing was written"):
        run(fake_s3v, ssm)
    assert c.read_pointer(ssm, PTR) == SRC
    assert list(fake_s3v.indexes) == [SRC]   # the empty new index was deleted


def test_source_writes_during_the_run_are_reported_not_hidden(fake_s3v, caplog):
    seed(fake_s3v, SRC, 10)
    ssm = FakeSSM({PTR: SRC})

    def factory(dim):
        base = embedder(dim)

        def embed(texts):
            fake_s3v.indexes[SRC]["vectors"]["late"] = {"data": unit(np.random.default_rng(1), 8),
                                                        "metadata": {"text": "late"}}
            return base(texts)
        return embed

    with caplog.at_level(logging.WARNING, logger="reembed_nightly"):
        out = run(fake_s3v, ssm, embed_factory=factory)
    assert out["written"] == 10 and out["source_drift"] == 1
    assert "changed by +1" in caplog.text


def test_no_drift_is_reported_as_zero(fake_s3v):
    seed(fake_s3v, SRC, 10)
    assert run(fake_s3v, FakeSSM({PTR: SRC}))["source_drift"] == 0


def test_overlapping_run_does_not_flip_over_the_first(fake_s3v):
    """A second run that started from the same pointer value stops at the re-read."""
    seed(fake_s3v, SRC, 5)
    ssm = FakeSSM({PTR: SRC})

    def factory(dim):
        base = embedder(dim)

        def embed(texts):
            ssm.put_parameter(Name=PTR, Value="docs-202610230259", Type="String", Overwrite=True)  # the other run
            return base(texts)
        return embed

    with pytest.raises(R.ValidationFailed, match="changed"):
        run(fake_s3v, ssm, embed_factory=factory)
    assert c.read_pointer(ssm, PTR) == "docs-202610230259"


# ---------- VT-6: a failed retention delete does not hide the flip ----------

def test_failed_retention_delete_is_reported_and_the_rest_continue(fake_s3v, caplog):
    seed(fake_s3v, SRC, 5, created=NOW - dt.timedelta(days=1))
    for name, days in (("docs-202610150300", 8), ("docs-202610100300", 13), ("docs-202610010300", 22)):
        seed(fake_s3v, name, 2, created=NOW - dt.timedelta(days=days))
    orig = fake_s3v.delete_index

    def delete(vectorBucketName, indexName):
        if indexName == "docs-202610100300":
            raise client_error("AccessDeniedException", "DeleteIndex", 403)
        return orig(vectorBucketName=vectorBucketName, indexName=indexName)

    fake_s3v.delete_index = delete
    ssm = FakeSSM({PTR: SRC})
    with caplog.at_level(logging.ERROR, logger="reembed_nightly"):
        out = run(fake_s3v, ssm)
    assert c.read_pointer(ssm, PTR) == NEW
    assert out["delete_failed"] == ["docs-202610100300"]
    assert sorted(out["deleted"]) == ["docs-202610010300", "docs-202610150300"]
    assert "delete it by hand" in caplog.text


# ---------- VT-9: a text Bedrock refuses ----------

class RefusingTitan:
    def __init__(self, refuse):
        self.refuse = refuse

    def invoke_model(self, modelId, body, contentType, accept):
        req = json.loads(body)
        if self.refuse in req["inputText"]:
            raise client_error("ValidationException", "InvokeModel")
        return {"body": io.BytesIO(json.dumps({"embedding": unit(np.random.default_rng(sum(map(ord, req["inputText"]))), req["dimensions"])}).encode())}


def test_embedder_returns_none_for_a_text_bedrock_refuses():
    embed = R.bedrock_embedder(RefusingTitan("chunk 3"), R.TITAN_V2, 256, workers=2)
    got = embed(["chunk 1", "chunk 3", "chunk 5"])
    assert [g is None for g in got] == [False, True, False]


def test_embedder_still_raises_on_other_errors():
    class Down:
        def invoke_model(self, **kw):
            raise client_error("ThrottlingException", "InvokeModel", 429)

    with pytest.raises(Exception, match="ThrottlingException"):
        R.bedrock_embedder(Down(), R.TITAN_V2, 256, workers=1)(["x"])


def test_refused_text_counts_as_missing_text(fake_s3v):
    seed(fake_s3v, SRC, 10, dim=256)
    titan = RefusingTitan("chunk 3")
    factory = lambda dim: R.bedrock_embedder(titan, R.TITAN_V2, dim, workers=1)
    with pytest.raises(R.ValidationFailed, match="1 without 'text'"):
        run(fake_s3v, FakeSSM({PTR: SRC}), embed_factory=factory)
    assert list(fake_s3v.indexes) == [SRC]
    out = run(fake_s3v, FakeSSM({PTR: SRC}), embed_factory=factory, max_missing_text=1)
    assert out["written"] == 9 and out["count"] == 9


# ---------- VT-10: 429 and timeouts that survive botocore's retries ----------

@pytest.mark.parametrize("code", ["TooManyRequestsException", "RequestTimeoutException",
                                  "ServiceUnavailableException"])
def test_put_batch_backs_off_and_retries_on_transient_service_errors(code, fake_s3v):
    fake_s3v.add_index("idx-a1", dimension=1)
    orig = fake_s3v.put_vectors
    failures = [1]
    sleeps = []

    def flaky(vectorBucketName, indexName, vectors):
        if failures:
            failures.pop()
            raise client_error(code, "PutVectors", 429)
        return orig(vectorBucketName=vectorBucketName, indexName=indexName, vectors=vectors)

    fake_s3v.put_vectors = flaky
    ld = L.Loader(fake_s3v, "bbb", "idx-a1", rate=0, sleep=sleeps.append)
    ld.put_batch([{"key": "a", "data": {"float32": [1.0]}}, {"key": "b", "data": {"float32": [2.0]}}])
    assert ld.stats.written == 2 and sleeps == [1.0]
    assert sorted(fake_s3v.indexes["idx-a1"]["vectors"]) == ["a", "b"]


def test_put_batch_gives_up_after_the_retry_limit(fake_s3v):
    from botocore.exceptions import ClientError

    fake_s3v.add_index("idx-a1", dimension=1)

    def always(**kw):
        raise client_error("TooManyRequestsException", "PutVectors", 429)

    fake_s3v.put_vectors = always
    ld = L.Loader(fake_s3v, "bbb", "idx-a1", rate=0, sleep=lambda s: None, max_unavailable_retries=2)
    with pytest.raises(ClientError):
        ld.put_batch([{"key": "a", "data": {"float32": [1.0]}}])


# ---------- VT-11: LangChain store uses the index's distance metric ----------

def test_langchain_store_reads_the_distance_metric_from_get_index(fake_s3v):
    import retriever_langchain as RL

    fake_s3v.add_index("docs-a0001", dimension=2, metric="euclidean",
                       vectors={"k": {"data": [1.0, 0.0], "metadata": {"text": "t"}}})
    fake_s3v.add_index("docs-b0002", dimension=2, metric="cosine",
                       vectors={"k": {"data": [1.0, 0.0], "metadata": {"text": "t"}}})
    ssm = FakeSSM({"/p": "docs-a0001"})
    t = [0.0]

    class Emb:
        def embed_query(self, text):
            return [1.0, 0.0]

    r = RL.PointerAwareS3Vectors(bucket="bbb", pointer=c.CachedPointer(ssm, "/p", ttl=1, clock=lambda: t[0]),
                                 embedding=Emb(), text_key="text", client=fake_s3v)
    assert r.store().distance_metric == "euclidean"
    ssm.put_parameter(Name="/p", Value="docs-b0002", Type="String", Overwrite=True)
    t[0] = 5
    assert r.store().distance_metric == "cosine"


def test_langchain_store_honors_an_explicit_distance_metric(fake_s3v):
    import retriever_langchain as RL

    fake_s3v.add_index("docs-a0001", dimension=2, metric="euclidean")
    r = RL.PointerAwareS3Vectors(bucket="bbb", pointer=c.CachedPointer(FakeSSM({"/p": "docs-a0001"}), "/p"),
                                 embedding=None, text_key="text", distance_metric="cosine", client=fake_s3v)
    assert r.store().distance_metric == "cosine"


# ---------- VT-12: rollback across a dimension change ----------

def test_rollback_warns_when_the_target_has_another_dimension(fake_s3v, caplog):
    seed(fake_s3v, SRC, 3, dim=8)
    seed(fake_s3v, NEW, 3, dim=4)
    ssm = FakeSSM({PTR: SRC})
    ssm.put_parameter(Name=PTR, Value=NEW, Type="String", Overwrite=True)
    with caplog.at_level(logging.INFO, logger="reembed_nightly"):
        assert R.rollback(ssm, fake_s3v, "bbb", PTR) == SRC
    assert f"{SRC} has dimension 8 but {NEW} has 4" in caplog.text


def test_rollback_is_quiet_when_the_dimension_matches(fake_s3v, caplog):
    seed(fake_s3v, SRC, 3)
    seed(fake_s3v, NEW, 3)
    ssm = FakeSSM({PTR: SRC})
    ssm.put_parameter(Name=PTR, Value=NEW, Type="String", Overwrite=True)
    with caplog.at_level(logging.INFO, logger="reembed_nightly"):
        R.rollback(ssm, fake_s3v, "bbb", PTR)
    assert "has dimension 8" in caplog.text and "roll the query-side" not in caplog.text


# ---------- VT-14c: previous_target is the last DIFFERENT value ----------

@pytest.mark.parametrize("history, expected", [
    (["A", "B"], "A"),
    (["A", "B", "A"], "B"),
    (["A", "B", "B"], "A"),            # a repeated write of B must not return B
    (["A", "B", "B", "B"], "A"),
    (["A", "B", "C", "C"], "B"),
    (["A"], None),
    (["A", "A"], None),
])
def test_previous_target_is_the_last_value_that_differs(history, expected):
    ssm = FakeSSM()
    ssm.history[PTR] = list(history)
    assert R.previous_target(ssm, PTR) == expected


# ---------- VT-14a: the Postgres connection is read-only from the start ----------

def test_pgvector_connect_sets_read_only_on_the_connection_it_returns(monkeypatch):
    import pgvector.psycopg as pgp
    import psycopg

    conn = NS(read_only=False)
    monkeypatch.setattr(psycopg, "connect", lambda dsn: conn)
    monkeypatch.setattr(pgp, "register_vector", lambda cn: None)
    assert PG.connect_read_only("postgresql://x") is conn
    assert conn.read_only is True


# ---------- VT-15: paging and main() paths ----------

def test_list_indexes_follows_next_token(fake_s3v):
    fake_s3v.list_indexes_page = 2
    for i in range(5):
        seed(fake_s3v, f"docs-2026102{i}0300", 1)
    names = [ix["indexName"] for ix in R.list_indexes(fake_s3v, "bbb", "docs")]
    assert names == sorted(fake_s3v.indexes) and len(names) == 5


def test_retention_sees_every_page_of_indexes(fake_s3v):
    fake_s3v.list_indexes_page = 2
    seed(fake_s3v, SRC, 3, created=NOW - dt.timedelta(days=1))
    for i, d in enumerate((8, 9, 10, 11, 12)):
        seed(fake_s3v, f"docs-2026101{i}0300", 1, created=NOW - dt.timedelta(days=d))
    out = run(fake_s3v, FakeSSM({PTR: SRC}))
    assert len(out["deleted"]) == 5   # the old ones on pages 2 and 3 are found too


def test_query_vectors_pages_hold_100_results_with_a_next_token(fake_s3v):
    rng = np.random.default_rng(5)
    fake_s3v.add_index("idx-a1", dimension=4, vectors={f"k{i:03d}": {"data": unit(rng, 4), "metadata": {}}
                                                        for i in range(150)})
    q = {"float32": [1.0, 0.0, 0.0, 0.0]}
    first = fake_s3v.query_vectors(vectorBucketName="b", indexName="idx-a1", topK=150, queryVector=q)
    assert len(first["vectors"]) == 100 and first["nextToken"] == "100"
    second = fake_s3v.query_vectors(vectorBucketName="b", indexName="idx-a1", topK=150, queryVector=q,
                                    nextToken=first["nextToken"])
    assert len(second["vectors"]) == 50 and "nextToken" not in second
    assert not {v["key"] for v in first["vectors"]} & {v["key"] for v in second["vectors"]}


class Session:
    """boto3.Session stand-in for the retriever mains."""

    def __init__(self, ssm, s3v):
        self.clients = {"ssm": ssm, "s3vectors": s3v, "bedrock-runtime": object()}

    def client(self, name, **kw):
        return self.clients[name]


def test_langchain_main_prints_hits_as_json(fake_s3v, monkeypatch, capsys):
    import boto3
    import retriever_langchain as RL

    fake_s3v.add_index("docs-a0001", dimension=2,
                       vectors={"k1": {"data": [1.0, 0.0], "metadata": {"text": "hello", "src": "x"}}})
    ssm = FakeSSM({"/p": "docs-a0001"})
    monkeypatch.setattr(boto3, "Session", lambda **kw: Session(ssm, fake_s3v))

    class Emb:
        def __init__(self, **kw):
            pass

        def embed_query(self, text):
            return [1.0, 0.0]

    import langchain_aws
    monkeypatch.setattr(langchain_aws, "BedrockEmbeddings", Emb)
    assert RL.main(["how", "--bucket", "bbb", "--pointer", "/p", "-k", "1", "--filter-json", "{}",
                    "--dimensions", "256"]) == 0
    cap = capsys.readouterr()
    hit = json.loads(cap.out.splitlines()[0])
    assert hit["text"] == "hello" and hit["id"] == "k1"
    assert "index: docs-a0001" in cap.err


def test_llamaindex_main_prints_hits(fake_s3v, monkeypatch, capsys):
    import boto3
    import retriever_llamaindex as RLI
    from llama_index.core.embeddings import MockEmbedding

    fake_s3v.add_index("docs-a0001", dimension=2,
                       vectors={"k1": {"data": [1.0, 0.0], "metadata": {"text": "hello"}}})
    ssm = FakeSSM({"/p": "docs-a0001"})
    monkeypatch.setattr(boto3, "Session", lambda **kw: Session(ssm, fake_s3v))
    monkeypatch.setattr(RLI, "make_embed_model", lambda model_id, client, dims: MockEmbedding(embed_dim=2))
    assert RLI.main(["how", "--bucket", "bbb", "--pointer", "/p", "-k", "1"]) == 0
    cap = capsys.readouterr()
    assert "hello" in cap.out and "index: docs-a0001" in cap.err


def test_hot_query_main_prints_merged_hits(tmp_path, monkeypatch, capsys, fake_s3v):
    import boto3

    fake_s3v.add_index("hot-docs", dimension=2, vectors={"new": {"data": [1.0, 0.0], "metadata": {}}})
    fake_s3v.add_index("docs-202610230300", dimension=2, vectors={"old": {"data": [0.9, 0.1], "metadata": {}}})
    ssm = FakeSSM({"/p": "docs-202610230300"})
    monkeypatch.setattr(L, "make_client", lambda region: fake_s3v)
    monkeypatch.setattr(boto3, "client", lambda name, **kw: ssm)
    q = tmp_path / "q.json"
    q.write_text("[1.0, 0.0]")
    assert H.main(["query", "--bucket", "bbb", "--index", "hot-docs", "--pointer", "/p", "--vector-json", str(q),
                   "--top-k", "2", "--filter-json", "{}"]) == 0
    assert [json.loads(line)["key"] for line in capsys.readouterr().out.splitlines()] == ["new", "old"]


def test_hot_query_main_needs_two_indexes(tmp_path, monkeypatch, fake_s3v):
    monkeypatch.setattr(L, "make_client", lambda region: fake_s3v)
    q = tmp_path / "q.json"
    q.write_text("[1.0, 0.0]")
    with pytest.raises(SystemExit, match="two --index"):
        H.main(["query", "--bucket", "bbb", "--index", "hot-docs", "--vector-json", str(q)])


def test_hot_build_main_needs_a_filter(tmp_path, monkeypatch, fake_s3v):
    monkeypatch.setattr(L, "make_client", lambda region: fake_s3v)
    with pytest.raises(SystemExit, match="at least one"):
        H.main(["build", "--input", str(tmp_path / "x"), "--bucket", "bbb", "--hot-index", "hot-docs",
                "--dimension", "2"])


def test_hot_build_refuses_a_dimension_that_differs_from_the_index(tmp_path, monkeypatch, fake_s3v):
    fake_s3v.add_index("hot-docs", dimension=4)
    with pytest.raises(SystemExit, match="index dimension 4"):
        _hot_build(tmp_path, monkeypatch, fake_s3v, [{"key": "a", "vector": [1, 2], "metadata": {"tier": "gold"}}])


def test_nightly_main_returns_1_on_a_validation_failure(fake_s3v, monkeypatch, caplog):
    import boto3

    fake_s3v.add_index(SRC, dimension=8, nf=["text"])   # empty source: refuses to flip
    ssm = FakeSSM({PTR: SRC})
    monkeypatch.setattr(boto3, "Session", lambda **kw: Session(ssm, fake_s3v))
    monkeypatch.setattr(R.loader_mod, "make_client", lambda region: fake_s3v)
    monkeypatch.setattr(R, "bedrock_embedder", lambda client, model_id, dims: embedder(dims))
    assert R.main(["--bucket", "b", "--prefix", "docs", "--pointer", PTR]) == 1
    assert "nothing was written" in caplog.text


def test_nightly_main_rollback_prints_the_target(fake_s3v, monkeypatch, capsys):
    import boto3

    seed(fake_s3v, SRC, 2)
    seed(fake_s3v, NEW, 2)
    ssm = FakeSSM({PTR: SRC})
    ssm.put_parameter(Name=PTR, Value=NEW, Type="String", Overwrite=True)
    monkeypatch.setattr(boto3, "Session", lambda **kw: Session(ssm, fake_s3v))
    monkeypatch.setattr(R.loader_mod, "make_client", lambda region: fake_s3v)
    assert R.main(["--bucket", "b", "--prefix", "docs", "--pointer", PTR, "--rollback"]) == 0
    cap = capsys.readouterr()
    assert f"-> {SRC}" in cap.out and "pause the nightly schedule" in cap.err


def test_loader_main_dry_run_validates_without_aws(tmp_path, capsys):
    src = tmp_path / "in.jsonl"
    src.write_text(json.dumps({"key": "a", "vector": [1, 2], "metadata": {}}) + "\n"
                   + json.dumps({"key": "b", "vector": [1], "metadata": {}}) + "\n")
    rc = L.main(["--input", str(src), "--bucket", "bbb", "--index", "docs-a0001", "--dimension", "2",
                 "--dry-run", "--rejects", str(tmp_path / "r.jsonl")])
    assert rc == 1
    assert "dimension 1 != index dimension 2" in (tmp_path / "r.jsonl").read_text()


def test_loader_main_rejects_too_many_non_filterable_keys(tmp_path):
    args = ["--input", str(tmp_path / "x"), "--bucket", "b", "--index", "docs-a0001"]
    for i in range(11):
        args += ["--non-filterable-key", f"k{i}"]
    with pytest.raises(SystemExit, match="at most 10"):
        L.main(args)


def test_loader_main_writes_a_private_checkpoint(tmp_path, monkeypatch, fake_s3v):
    fake_s3v.add_index("docs-a0001", dimension=2)
    monkeypatch.setattr(L, "make_client", lambda region: fake_s3v)
    src = tmp_path / "in.jsonl"
    src.write_text(json.dumps({"key": "a", "vector": [1, 2]}) + "\n")
    ck = tmp_path / "ck"
    assert L.main(["--input", str(src), "--bucket", "bbb", "--index", "docs-a0001", "--checkpoint", str(ck),
                   "--rejects", str(tmp_path / "r.jsonl")]) == 0
    assert stat.S_IMODE(os.stat(ck).st_mode) == 0o600
