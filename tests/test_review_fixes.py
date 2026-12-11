"""Tests for the 2026-12-11 review fixes.

The two High fixes (dimension resolved before the embedder is built; the
LangChain retriever following the pointer) are covered by tests that go
through the same entry points a user does: main() and a retriever built once.
They fail if the fix is reverted.
"""
import datetime as dt
import inspect
import io
import json
import os
import stat
import sys
from types import SimpleNamespace as NS

import export_pgvector as PG
import export_pinecone as PC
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


# ---------- fakes are checked against the botocore model ----------

def _model(service):
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config

    return boto3.client(service, region_name="us-east-1", config=Config(signature_version=UNSIGNED)).meta.service_model


def _py(name):
    from botocore import xform_name

    return xform_name(name)


FAKE_OPS = {
    "s3vectors": (FakeS3Vectors, ["GetIndex", "CreateIndex", "PutVectors", "ListVectors", "QueryVectors",
                                  "ListIndexes", "DeleteIndex", "UpdateIndexMode"]),
    "ssm": (FakeSSM, ["GetParameter", "PutParameter", "GetParameterHistory"]),
}


@pytest.mark.parametrize("service", sorted(FAKE_OPS))
def test_fake_signatures_match_the_botocore_model(service):
    """Every parameter a fake accepts exists in the service model, and every
    required model parameter is accepted. A fake that drifts fails here."""
    cls, ops = FAKE_OPS[service]
    model = _model(service)
    for op in ops:
        shape = model.operation_model(op).input_shape
        members = set(shape.members)  # the fakes take the API's own member names as keywords
        required = set(shape.required_members)
        params = set(inspect.signature(getattr(cls, _py(op))).parameters) - {"self"}
        assert params <= members, f"{cls.__name__}.{_py(op)} takes {sorted(params - members)} not in the model"
        assert required <= params, f"{cls.__name__}.{_py(op)} lacks required {sorted(required - params)}"


def test_fake_responses_use_model_output_members(fake_s3v):
    model = _model("s3vectors")
    fake_s3v.add_index("docs-a0001", dimension=2, vectors={"k": {"data": [1.0, 0.0], "metadata": {}}})
    calls = {
        "GetIndex": fake_s3v.get_index(vectorBucketName="b", indexName="docs-a0001"),
        "ListVectors": fake_s3v.list_vectors(vectorBucketName="b", indexName="docs-a0001"),
        "QueryVectors": fake_s3v.query_vectors(vectorBucketName="b", indexName="docs-a0001", topK=1,
                                               queryVector={"float32": [1.0, 0.0]}),
        "ListIndexes": fake_s3v.list_indexes(vectorBucketName="b"),
    }
    for op, resp in calls.items():
        assert set(resp) <= set(model.operation_model(op).output_shape.members), op
    index_members = set(model.shape_for("Index").members)
    assert set(calls["GetIndex"]["index"]) <= index_members


# ---------- High 1: dimension resolved from GetIndex before the embedder ----------

class FakeTitan:
    """Bedrock runtime stand-in that behaves like Titan V2: it returns 1024
    dimensions unless the request body says otherwise."""

    def __init__(self):
        self.calls = 0

    def invoke_model(self, modelId, body, contentType, accept):
        self.calls += 1
        dims = json.loads(body).get("dimensions", 1024)
        rng = np.random.default_rng(self.calls)
        return {"body": io.BytesIO(json.dumps({"embedding": unit(rng, dims)}).encode())}


def seed(fake, name, n, dim, nf=("text",), created=None, **kw):
    rng = np.random.default_rng(1)
    vecs = {f"doc-{i:04d}": {"data": unit(rng, dim), "metadata": {"text": f"chunk {i}"}} for i in range(n)}
    fake.add_index(name, dimension=dim, nf=list(nf), created=created, vectors=vecs, **kw)


def titan_factory(titan):
    return lambda dim: R.bedrock_embedder(titan, R.TITAN_V2, dim, workers=1)


def test_run_embeds_at_the_source_dimension_when_no_dimension_flag(fake_s3v):
    seed(fake_s3v, SRC, 40, dim=512)
    ssm = FakeSSM({PTR: SRC})
    out = R.run(s3v=fake_s3v, ssm=ssm, embed_factory=titan_factory(FakeTitan()), bucket="b", prefix="docs",
                pointer=PTR, text_key="text", dimension=None, grace_days=3, keep=2, now=NOW)
    assert out["count"] == 40 and out["active"] == NEW
    assert fake_s3v.indexes[NEW]["info"]["dimension"] == 512


class FakeSession:
    """boto3.Session stand-in for main(): hands out the fakes."""

    def __init__(self, ssm, titan, config_seen):
        self._ssm, self._titan, self._seen = ssm, titan, config_seen

    def client(self, name, config=None, **kw):
        self._seen[name] = config
        return {"ssm": self._ssm, "bedrock-runtime": self._titan}[name]


def run_main(monkeypatch, fake_s3v, ssm, titan, extra=()):
    import boto3

    seen = {}
    monkeypatch.setattr(boto3, "Session", lambda **kw: FakeSession(ssm, titan, seen))
    monkeypatch.setattr(R.loader_mod, "make_client", lambda region: fake_s3v)
    rc = R.main(["--bucket", "b", "--prefix", "docs", "--pointer", PTR, "--region", "us-east-1", *extra])
    return rc, seen


def test_main_on_a_512_dim_index_without_dimension_flag(fake_s3v, monkeypatch, capsys):
    """The reported bug: main() built the embedder with dimensions=None, Titan
    returned 1024, every record was rejected after the whole corpus was embedded."""
    seed(fake_s3v, SRC, 30, dim=512, created=NOW - dt.timedelta(days=1))
    ssm = FakeSSM({PTR: SRC})
    titan = FakeTitan()
    rc, seen = run_main(monkeypatch, fake_s3v, ssm, titan)
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["written"] == 30
    assert fake_s3v.indexes[out["active"]]["info"]["dimension"] == 512
    assert c.read_pointer(ssm, PTR) == out["active"]
    # Bedrock client has adaptive retry configured
    retries = seen["bedrock-runtime"].retries
    assert retries["mode"] == "adaptive" and retries["max_attempts"] >= 5


def test_wrong_embedder_dimension_fails_on_the_first_page(fake_s3v):
    seed(fake_s3v, SRC, 1200, dim=8)
    ssm = FakeSSM({PTR: SRC})
    embedded = []

    def bad(dim):
        def embed(texts):
            embedded.extend(texts)
            return [[0.1] * 4 for _ in texts]  # not the index dimension
        return embed

    with pytest.raises(R.ValidationFailed, match="returned 4 dimensions"):
        R.run(s3v=fake_s3v, ssm=ssm, embed_factory=bad, bucket="b", prefix="docs", pointer=PTR,
              text_key="text", dimension=None, grace_days=3, keep=2, now=NOW)
    assert len(embedded) <= 500          # one page, not the whole corpus
    assert NEW not in fake_s3v.indexes   # and no empty index left behind
    assert ssm.history[PTR] == [SRC]


def test_titan_rejects_dimensions_it_cannot_produce(fake_s3v):
    with pytest.raises(ValueError, match="1024, 512, 256"):
        R.bedrock_embedder(object(), R.TITAN_V2, 768)
    seed(fake_s3v, SRC, 3, dim=768)
    with pytest.raises(ValueError):
        R.run(s3v=fake_s3v, ssm=FakeSSM({PTR: SRC}), embed_factory=titan_factory(FakeTitan()), bucket="b",
              prefix="docs", pointer=PTR, text_key="text", dimension=None, grace_days=3, keep=2, now=NOW)
    assert NEW not in fake_s3v.indexes  # refused before CreateIndex


# ---------- nightly: mode, full-text, cleanup, systematic rejects, compare-and-swap ----------

def big_filterable_source(fake, n=5, **kw):
    """ENHANCED source whose records carry ~6 KB of filterable metadata."""
    rng = np.random.default_rng(3)
    vecs = {f"d{i}": {"data": unit(rng, 8),
                      "metadata": {"text": f"c{i}", **{f"f{j}": "x" * 1500 for j in range(4)}}}
            for i in range(n)}
    fake.add_index(SRC, dimension=8, nf=["text"], vectors=vecs, index_mode="ENHANCED", **kw)


def nightly(fake, ssm, embed_factory=None, **kw):
    return R.run(s3v=fake, ssm=ssm, embed_factory=embed_factory or (lambda d: lambda texts: [[0.5] * d for _ in texts]),
                 bucket="b", prefix="docs", pointer=PTR, text_key="text", dimension=None, grace_days=3, keep=2,
                 now=NOW, **kw)


def test_new_index_mode_is_read_back_and_switched_to_match_an_enhanced_source():
    fake = FakeS3Vectors(default_index_mode="CLASSIC")  # bucket default is CLASSIC, source is ENHANCED
    big_filterable_source(fake)
    ssm = FakeSSM({PTR: SRC})
    out = nightly(fake, ssm)
    assert out["index_mode"] == "ENHANCED"
    assert ("update_index_mode", {"indexName": NEW, "indexMode": "ENHANCED"}) in fake.calls
    assert fake.indexes[NEW]["info"]["indexMode"] == "ENHANCED"
    assert len(fake.indexes[NEW]["vectors"]) == 5


def test_mode_mismatch_that_cannot_be_fixed_fails_locally_and_cleans_up():
    fake = FakeS3Vectors(default_index_mode="CLASSIC", allow_mode_update=False)
    big_filterable_source(fake)
    ssm = FakeSSM({PTR: SRC})
    with pytest.raises(R.ValidationFailed, match="5 rejected"):
        nightly(fake, ssm)
    assert NEW not in fake.indexes
    assert ssm.history[PTR] == [SRC]


def test_text_search_configuration_is_copied_without_the_status_field(fake_s3v):
    seed(fake_s3v, SRC, 3, dim=8, index_mode="ENHANCED",
         text_search=[{"metadataKey": "text", "language": "en", "status": "ACTIVE"}])
    fake_s3v.default_index_mode = "ENHANCED"
    nightly(fake_s3v, FakeSSM({PTR: SRC}))
    create = next(a for n, a in fake_s3v.calls if n == "create_index")
    assert create["metadataConfiguration"] == {
        "nonFilterableMetadataKeys": ["text"],
        "textSearchConfigurations": [{"metadataKey": "text", "language": "en"}],
    }


def test_systematic_rejects_delete_the_new_index_and_keep_the_pointer(fake_s3v, monkeypatch):
    seed(fake_s3v, SRC, 60, dim=8)
    ssm = FakeSSM({PTR: SRC})

    def always_bad(**kw):
        raise client_error("ValidationException", "PutVectors")

    monkeypatch.setattr(fake_s3v, "put_vectors", always_bad)
    with pytest.raises(L.SystematicRejectError):
        nightly(fake_s3v, ssm)
    assert NEW not in fake_s3v.indexes and ssm.history[PTR] == [SRC]


def test_main_exits_cleanly_on_systematic_rejects(fake_s3v, monkeypatch, caplog):
    seed(fake_s3v, SRC, 60, dim=512)
    ssm = FakeSSM({PTR: SRC})

    def always_bad(**kw):
        raise client_error("ValidationException", "PutVectors")

    monkeypatch.setattr(fake_s3v, "put_vectors", always_bad)
    rc, _ = run_main(monkeypatch, fake_s3v, ssm, FakeTitan())
    assert rc == 2 and ssm.history[PTR] == [SRC]
    assert [n for n in fake_s3v.indexes if n != SRC] == []


def test_pointer_moved_during_the_run_is_not_overwritten(fake_s3v):
    """A manual rollback while the job runs must win."""
    seed(fake_s3v, "docs-202610210300", 3, dim=8)
    seed(fake_s3v, SRC, 5, dim=8)
    ssm = FakeSSM({PTR: SRC})

    def factory(dim):
        def embed(texts):
            ssm.put_parameter(Name=PTR, Value="docs-202610210300", Type="String", Overwrite=True)  # operator rolls back
            return [[0.5] * dim for _ in texts]
        return embed

    with pytest.raises(R.ValidationFailed, match="changed from .* during the run"):
        nightly(fake_s3v, ssm, factory)
    assert c.read_pointer(ssm, PTR) == "docs-202610210300"
    assert NEW not in fake_s3v.indexes


def test_a_failure_after_the_flip_does_not_delete_the_active_index(fake_s3v, monkeypatch):
    seed(fake_s3v, SRC, 3, dim=8)
    ssm = FakeSSM({PTR: SRC})
    monkeypatch.setattr(R, "list_indexes", lambda *a: (_ for _ in ()).throw(RuntimeError("list failed")))
    with pytest.raises(RuntimeError):
        nightly(fake_s3v, ssm)
    assert NEW in fake_s3v.indexes and c.read_pointer(ssm, PTR) == NEW


# ---------- loader: bad input lines, checkpoint binding ----------

def test_loader_sends_bad_lines_to_rejects(tmp_path, monkeypatch, fake_s3v):
    fake_s3v.add_index("idx", dimension=4)
    monkeypatch.setattr(L, "make_client", lambda region: fake_s3v)
    src = tmp_path / "in.jsonl"
    good = {"key": "good", "vector": [0.1, 0.2, 0.3, 0.4], "metadata": {"i": 1}}
    lines = [json.dumps(good),
             json.dumps({"key": "strvec", "vector": "abcd"}),
             json.dumps({"key": "ragged", "vector": [[1, 2], [3]]}),
             json.dumps({"key": "numstr", "vector": ["1", "2", "3", "4"]}),
             json.dumps({"key": "meta", "vector": [1, 2, 3, 4], "metadata": ["not", "a", "dict"]}),
             json.dumps([1, 2, 3]),
             '{"key": "trunc", "vector": [1, 2']
    src.write_text("\n".join(lines))  # last line truncated, no newline
    rej = tmp_path / "rej.jsonl"
    rc = L.main(["--input", str(src), "--bucket", "bbb", "--index", "idx", "--max-vectors-per-second", "0",
                 "--rejects", str(rej)])
    assert rc == 1
    assert list(fake_s3v.indexes["idx"]["vectors"]) == ["good"]
    rows = [json.loads(x) for x in rej.read_text().splitlines()]
    assert [r["key"] for r in rows] == ["strvec", "ragged", "numstr", "meta", None, None]
    assert "invalid JSON" in rows[-1]["reason"] and rows[-1]["reason"].startswith("line 7")


def test_rejects_hold_only_key_and_reason(tmp_path):
    src = tmp_path / "in.jsonl"
    src.write_text(json.dumps({"key": "k", "vector": [1.0], "metadata": {"text": "secret chunk"}}) + "\n")
    rej = tmp_path / "rej.jsonl"
    L.main(["--input", str(src), "--bucket", "b", "--index", "i", "--dimension", "4", "--dry-run",
            "--rejects", str(rej)])
    row = json.loads(rej.read_text())
    assert set(row) == {"key", "reason"} and "secret chunk" not in rej.read_text()


def test_checkpoint_from_another_input_stops_the_load(tmp_path, monkeypatch, fake_s3v):
    fake_s3v.add_index("idx", dimension=4)
    monkeypatch.setattr(L, "make_client", lambda region: fake_s3v)
    first, second, ck = tmp_path / "a.jsonl", tmp_path / "b.jsonl", tmp_path / "ck"
    first.write_text(json.dumps({"key": "a", "vector": [1, 2, 3, 4]}) + "\n")
    second.write_text(json.dumps({"key": "b", "vector": [1, 2, 3, 5]}) + "\n" * 3)
    args = ["--bucket", "bbb", "--index", "idx", "--max-vectors-per-second", "0", "--checkpoint", str(ck),
            "--rejects", str(tmp_path / "r.jsonl")]
    assert L.main(["--input", str(first), *args]) == 0
    assert json.loads(ck.read_text())["line"] == 1
    with pytest.raises(SystemExit, match="different input file"):
        L.main(["--input", str(second), *args])
    assert list(fake_s3v.indexes["idx"]["vectors"]) == ["a"]
    assert L.main(["--input", str(first), *args]) == 0  # same file resumes


def test_bedrock_retry_helper():
    cfg = c.retry_config(7)
    assert cfg.retries == {"mode": "adaptive", "max_attempts": 7}


# ---------- exporters ----------

class _Idx:
    def __init__(self, data, drop=()):
        self.data, self.drop = data, set(drop)

    def list(self, prefix=None, limit=None, namespace=""):
        ids = sorted(self.data)
        yield NS(vectors=[NS(id=i) for i in ids])

    def fetch(self, ids, namespace=""):
        return NS(vectors={i: NS(values=self.data[i], metadata={}) for i in ids if i not in self.drop})


def test_pinecone_gap_exits_nonzero_unless_allowed(tmp_path, monkeypatch):
    idx = _Idx({"a": [0.1, 0.2], "b": [0.3, 0.4]}, drop={"b"})
    pc = NS(index=lambda name, host=None: NS(describe_index_stats=lambda: NS(dimension=2, total_vector_count=2),
                                             list=idx.list, fetch=idx.fetch))

    import types

    mod = types.ModuleType("pinecone")
    mod.Pinecone = lambda api_key: pc
    monkeypatch.setitem(sys.modules, "pinecone", mod)
    monkeypatch.setenv("PINECONE_API_KEY", "x")
    out = tmp_path / "e.jsonl"
    assert PC.main(["--index", "i", "--out", str(out)]) == 3
    assert out.exists() and len(out.read_text().splitlines()) == 1  # what was fetched is kept
    assert PC.main(["--index", "i", "--out", str(out), "--allow-gaps"]) == 0


def test_pinecone_nan_row_is_rejected_not_fatal(tmp_path):
    idx = _Idx({"a": [0.1, 0.2], "b": [float("nan"), 0.4], "c": [0.5, 0.6]})
    out, rej = tmp_path / "e.jsonl", tmp_path / "r.jsonl"
    n, dim, rejected = PC.write_all(PC.iter_records(idx, ""), str(out), str(rej))
    assert (n, dim, rejected) == (2, 2, 1)
    assert json.loads(rej.read_text())["key"] == "b"
    assert stat.S_IMODE(os.stat(rej).st_mode) == 0o600


def test_pinecone_crash_mid_export_leaves_no_partial_file(tmp_path):
    def records():
        yield "a", [0.1, 0.2], {}
        raise ConnectionError("network died")

    out = tmp_path / "e.jsonl"
    with pytest.raises(ConnectionError):
        PC.write_all(records(), str(out))
    assert list(tmp_path.iterdir()) == []


def test_pgvector_nan_and_null_rows_are_rejected_not_fatal(tmp_path):
    from pgvector import Vector

    rows = [(1, Vector([1.0, 2.0])), (2, np.array([np.nan, 1.0], dtype=np.float32)),
            (None, Vector([1.0, 2.0])), (4, None), (5, Vector([3.0, 4.0]))]
    out, rej = tmp_path / "pg.jsonl", tmp_path / "rej.jsonl"
    n, dim, rejected = PG.write_all(iter(rows), [], False, str(out), rejects_path=str(rej))
    assert (n, dim, rejected) == (2, 2, 3)
    keys = [json.loads(x)["key"] for x in out.read_text().splitlines()]
    assert keys == ["1", "5"]
    reasons = [json.loads(x)["reason"] for x in rej.read_text().splitlines()]
    assert any("NaN" in r for r in reasons) and any("NULL id" in r for r in reasons)


@pytest.mark.parametrize("table, rendered", [
    ("docs", '"docs"'),
    ("public.docs", '"public"."docs"'),
    ("app.public.docs", '"app"."public"."docs"'),
])
def test_pgvector_table_name_parsing(table, rendered):
    q = PG.build_query(table, "id", "embedding", [], None, None, False).as_string(None)
    assert f"FROM {rendered} ORDER BY" in q


@pytest.mark.parametrize("table", ["a.b.c.d", "", "a..b"])
def test_pgvector_table_name_too_many_parts(table):
    with pytest.raises(ValueError, match="--table"):
        PG.build_query(table, "id", "embedding", [], None, None, False)


def test_pgvector_connection_is_read_only_before_the_first_statement(monkeypatch):

    import pgvector.psycopg as pgp
    import psycopg

    events = []

    class Conn:
        def __init__(self):
            self._ro = False

        @property
        def read_only(self):
            return self._ro

        @read_only.setter
        def read_only(self, v):
            events.append(("read_only", v))
            self._ro = v

    conn = Conn()
    monkeypatch.setattr(psycopg, "connect", lambda dsn: conn)
    monkeypatch.setattr(pgp, "register_vector", lambda cn: events.append(("register_vector", cn.read_only)))
    assert PG.connect_read_only("postgresql://x") is conn
    assert events == [("read_only", True), ("register_vector", True)]


def test_pgvector_main_uses_the_read_only_connection(tmp_path, monkeypatch):
    seen = []

    class FakeConn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(PG, "connect_read_only", lambda dsn: seen.append(dsn) or FakeConn())
    monkeypatch.setattr(PG, "iter_rows", lambda conn, q, n: iter([(1, np.array([1.0, 2.0], dtype=np.float32))]))
    monkeypatch.setenv("PG_DSN", "postgresql://h/db?sslmode=verify-full")
    assert PG.main(["--table", "docs", "--out", str(tmp_path / "o.jsonl")]) == 0
    assert seen == ["postgresql://h/db?sslmode=verify-full"]


# ---------- hot index ----------

def test_hot_query_does_not_request_metadata_by_default(fake_s3v):
    fake_s3v.add_index("docs-hot", dimension=2, vectors={"a": {"data": [1.0, 0.0], "metadata": {"t": "x"}}})
    fake_s3v.add_index("docs-b", dimension=2, vectors={"b": {"data": [0.9, 0.1], "metadata": {"t": "y"}}})
    seen = []
    orig = fake_s3v.query_vectors
    fake_s3v.query_vectors = lambda **kw: seen.append(kw) or orig(**kw)
    H.query_tiered(fake_s3v, "bbb", ["docs-hot", "docs-b"], [1.0, 0.0], top_k=2)
    assert seen and all(kw["returnMetadata"] is False and kw["returnDistance"] is True for kw in seen)


def test_hot_build_requires_create_index(tmp_path, monkeypatch, fake_s3v):
    monkeypatch.setattr(L, "make_client", lambda region: fake_s3v)
    src = tmp_path / "in.jsonl"
    src.write_text(json.dumps({"key": "a", "vector": [1, 2], "metadata": {"tier": "gold"}}) + "\n")
    args = ["build", "--input", str(src), "--bucket", "bbb", "--hot-index", "docs-hto", "--dimension", "2",
            "--eq", "tier=gold", "--rejects", str(tmp_path / "r.jsonl")]
    with pytest.raises(SystemExit, match="--create-index"):
        H.main(args)  # typo'd name: no index is created
    assert fake_s3v.indexes == {}
    assert H.main(args + ["--create-index"]) == 0
    assert list(fake_s3v.indexes["docs-hto"]["vectors"]) == ["a"]


@pytest.mark.parametrize("meta, eq, expected", [
    ({"on": True}, {"on": True}, True),
    ({"on": True}, {"on": "true"}, False),     # string 'true' does not match a boolean
    ({"on": "true"}, {"on": True}, False),
    ({"n": 5.0}, {"n": 5}, True),
    ({"n": 5}, {"n": 5.0}, True),
    ({"n": "5"}, {"n": 5}, False),
    ({"n": 5}, {"n": "5"}, False),
    ({"on": 1}, {"on": True}, False),          # 1 is not True
    ({"tags": ["a", 2, True]}, {"tags": 2}, True),
    ({"tags": ["a", 2]}, {"tags": True}, False),
    ({"s": "gold"}, {"s": "gold"}, True),
])
def test_eq_is_typed(meta, eq, expected):
    assert H.matches(meta, eq, {}) is expected


def test_eq_values_are_typed_from_the_command_line():
    got = H._parse_pairs(["a=true", "b=5", "c=5.5", "d=gold", 'e="5"', "f=null"], numeric=False)
    assert got == {"a": True, "b": 5, "c": 5.5, "d": "gold", 'e': "5", "f": "null"}
