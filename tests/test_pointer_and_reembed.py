import datetime as dt

import numpy as np
import pytest
import reembed_nightly as R
import s3v_common as c
from botocore.stub import Stubber
from conftest import FakeSSM, unit

NOW = dt.datetime(2026, 10, 23, 3, 0, tzinfo=dt.UTC)
PTR = "/vectors/docs/active"


# ---------- pointer helpers against the real SSM request shapes ----------

def test_write_pointer_uses_overwrite_string(ssm_client):
    stub = Stubber(ssm_client)
    stub.add_response("put_parameter", {"Version": 7},
                      {"Name": PTR, "Value": "docs-202610230300", "Type": "String", "Overwrite": True})
    with stub:
        assert c.write_pointer(ssm_client, PTR, "docs-202610230300") == 7


def test_write_pointer_rejects_bad_index_name(ssm_client):
    with pytest.raises(ValueError):
        c.write_pointer(ssm_client, PTR, "Docs_Bad")


def test_pointer_history_pages(ssm_client):
    stub = Stubber(ssm_client)
    stub.add_response("get_parameter_history",
                      {"Parameters": [{"Name": PTR, "Value": "docs-a1", "Version": 1}], "NextToken": "t"},
                      {"Name": PTR, "MaxResults": 50})
    stub.add_response("get_parameter_history",
                      {"Parameters": [{"Name": PTR, "Value": "docs-b2", "Version": 2}]},
                      {"Name": PTR, "MaxResults": 50, "NextToken": "t"})
    with stub:
        assert c.pointer_history(ssm_client, PTR) == ["docs-a1", "docs-b2"]


def test_cached_pointer_rereads_after_ttl():
    ssm = FakeSSM({PTR: "docs-old"})
    t = [0.0]
    p = c.CachedPointer(ssm, PTR, ttl=60, clock=lambda: t[0])
    assert p.get() == "docs-old"
    ssm.put_parameter(Name=PTR, Value="docs-new", Type="String", Overwrite=True)
    t[0] = 59
    assert p.get() == "docs-old"
    t[0] = 60
    assert p.get() == "docs-new"


# ---------- retention ----------

def ix(name, days_ago):
    return {"indexName": name, "creationTime": NOW - dt.timedelta(days=days_ago)}


def test_retention_keeps_newest_grace_and_protected():
    indexes = [ix("docs-202610230300", 0), ix("docs-202610220300", 1), ix("docs-202610210300", 2),
               ix("docs-202610150300", 8), ix("docs-202610100300", 13), ix("docs-hot", 30),
               ix("docsx-202601010000", 300)]
    doomed = R.plan_retention(indexes, "docs", protect={"docs-202610230300", "docs-202610100300"},
                              now=NOW, grace_days=3, keep=2)
    # newest 2 kept; 2 days old within grace; 13-day one protected; docs-hot and docsx-* not ours
    assert doomed == ["docs-202610150300"]


def test_retention_never_deletes_when_keep_covers_all():
    indexes = [ix("docs-202610010000", 20), ix("docs-202609010000", 50)]
    assert R.plan_retention(indexes, "docs", set(), NOW, grace_days=0, keep=2) == []


# ---------- full nightly run against fakes ----------

def seed(fake, name, n, dim=8, created=None, nf=("text",)):
    rng = np.random.default_rng(42)
    vecs = {f"doc-{i:04d}": {"data": unit(rng, dim), "metadata": {"text": f"chunk {i}", "src": "s3://amzn-s3-demo-bucket/k"}}
            for i in range(n)}
    fake.add_index(name, dimension=dim, nf=list(nf), created=created, vectors=vecs)


def fake_embedder(dim):
    def embed(texts):
        out = []
        for t in texts:
            rng = np.random.default_rng(abs(hash(t)) % 2**32)
            out.append(unit(rng, dim))
        return out
    return embed


def test_nightly_run_creates_validates_flips_and_expires(fake_s3v):
    seed(fake_s3v, "docs-202610220300", 1234, created=NOW - dt.timedelta(days=1))
    seed(fake_s3v, "docs-202610150300", 10, created=NOW - dt.timedelta(days=8))
    seed(fake_s3v, "docs-202610010300", 10, created=NOW - dt.timedelta(days=22))
    ssm = FakeSSM({PTR: "docs-202610220300"})

    out = R.run(s3v=fake_s3v, ssm=ssm, embed_factory=lambda d: fake_embedder(d), bucket="bbb", prefix="docs", pointer=PTR,
                text_key="text", dimension=None, grace_days=3, keep=2, now=NOW, sleep=lambda s: None)

    assert out["active"] == "docs-202610230300"
    assert out["previous"] == "docs-202610220300"
    assert out["count"] == 1234 and out["self_query_hit_rate"] == 1.0
    assert ssm.history[PTR] == ["docs-202610220300", "docs-202610230300"]
    new = fake_s3v.indexes["docs-202610230300"]
    assert new["info"]["metadataConfiguration"]["nonFilterableMetadataKeys"] == ["text"]
    assert new["vectors"]["doc-0007"]["metadata"]["text"] == "chunk 7"
    assert sorted(out["deleted"]) == ["docs-202610010300", "docs-202610150300"]
    assert "docs-202610220300" in fake_s3v.indexes  # previous target survives for rollback


def test_count_mismatch_leaves_pointer_alone(fake_s3v, monkeypatch):
    seed(fake_s3v, "docs-202610220300", 50)
    ssm = FakeSSM({PTR: "docs-202610220300"})
    monkeypatch.setattr(R, "count_keys", lambda *a: 49)
    with pytest.raises(R.ValidationFailed, match="49 keys listed, expected 50"):
        R.run(s3v=fake_s3v, ssm=ssm, embed_factory=lambda d: fake_embedder(d), bucket="bbb", prefix="docs", pointer=PTR,
              text_key="text", dimension=None, grace_days=3, keep=2, now=NOW)
    assert ssm.history[PTR] == ["docs-202610220300"]
    # the failed run's new index is deleted; nothing else is
    assert [a["indexName"] for n, a in fake_s3v.calls if n == "delete_index"] == ["docs-202610230300"]
    assert "docs-202610230300" not in fake_s3v.indexes


def test_missing_text_aborts_before_flip(fake_s3v):
    seed(fake_s3v, "docs-202610220300", 5)
    fake_s3v.indexes["docs-202610220300"]["vectors"]["doc-0001"]["metadata"].pop("text")
    ssm = FakeSSM({PTR: "docs-202610220300"})
    with pytest.raises(R.ValidationFailed, match="1 without 'text'"):
        R.run(s3v=fake_s3v, ssm=ssm, embed_factory=lambda d: fake_embedder(d), bucket="bbb", prefix="docs", pointer=PTR,
              text_key="text", dimension=None, grace_days=3, keep=2, now=NOW)
    assert ssm.history[PTR] == ["docs-202610220300"]


def test_dimension_change_creates_new_shape(fake_s3v):
    seed(fake_s3v, "docs-202610220300", 20, dim=8)
    ssm = FakeSSM({PTR: "docs-202610220300"})
    out = R.run(s3v=fake_s3v, ssm=ssm, embed_factory=lambda d: fake_embedder(d), bucket="bbb", prefix="docs", pointer=PTR,
                text_key="text", dimension=4, grace_days=3, keep=2, now=NOW)
    assert fake_s3v.indexes[out["active"]]["info"]["dimension"] == 4


def test_same_minute_rerun_refuses(fake_s3v):
    seed(fake_s3v, "docs-202610230300", 5)
    ssm = FakeSSM({PTR: "docs-202610230300"})
    with pytest.raises(SystemExit, match="already active"):
        R.run(s3v=fake_s3v, ssm=ssm, embed_factory=lambda d: fake_embedder(d), bucket="bbb", prefix="docs", pointer=PTR,
              text_key="text", dimension=None, grace_days=3, keep=2, now=NOW)


def test_rollback_points_at_previous_value(fake_s3v):
    seed(fake_s3v, "docs-202610220300", 3)
    seed(fake_s3v, "docs-202610230300", 3)
    ssm = FakeSSM({PTR: "docs-202610220300"})
    ssm.put_parameter(Name=PTR, Value="docs-202610230300", Type="String", Overwrite=True)
    assert R.rollback(ssm, fake_s3v, "bbb", PTR) == "docs-202610220300"
    assert c.read_pointer(ssm, PTR) == "docs-202610220300"


def test_rollback_fails_if_previous_index_expired(fake_s3v):
    from botocore.exceptions import ClientError

    seed(fake_s3v, "docs-202610230300", 3)
    ssm = FakeSSM({PTR: "docs-202610010300"})
    ssm.put_parameter(Name=PTR, Value="docs-202610230300", Type="String", Overwrite=True)
    with pytest.raises(ClientError):
        R.rollback(ssm, fake_s3v, "bbb", PTR)
    assert c.read_pointer(ssm, PTR) == "docs-202610230300"


def test_bedrock_embedder_request_body():
    import io
    import json

    seen = []

    class FakeBedrock:
        def invoke_model(self, **kw):
            seen.append(kw)
            return {"body": io.BytesIO(json.dumps({"embedding": [0.1, 0.2]}).encode())}

    embed = R.bedrock_embedder(FakeBedrock(), "amazon.titan-embed-text-v2:0", 512, workers=1)
    assert embed(["hello"]) == [[0.1, 0.2]]
    assert json.loads(seen[0]["body"]) == {"inputText": "hello", "normalize": True, "dimensions": 512}
    assert seen[0]["modelId"] == "amazon.titan-embed-text-v2:0"


def test_bedrock_embedder_rejects_non_titan_model():
    with pytest.raises(ValueError, match="only amazon.titan-embed-text-v2:0"):
        R.bedrock_embedder(object(), "cohere.embed-english-v3", None)
def test_main_rejects_non_titan_model_before_any_aws_call(monkeypatch):
    monkeypatch.setattr(R.loader_mod, "make_client", lambda region: object())
    with pytest.raises(SystemExit) as e:
        R.main(["--bucket", "b", "--prefix", "docs", "--model-id", "cohere.embed-english-v3",
                "--region", "us-east-1"])
    assert "cohere.embed-english-v3" in str(e.value)
def test_second_plain_rollback_returns_to_the_bad_index(fake_s3v):
    """The [A, B, A] trap the README documents."""
    seed(fake_s3v, "docs-202610220300", 3)
    seed(fake_s3v, "docs-202610230300", 3)
    ssm = FakeSSM({PTR: "docs-202610220300"})
    ssm.put_parameter(Name=PTR, Value="docs-202610230300", Type="String", Overwrite=True)
    assert R.rollback(ssm, fake_s3v, "bbb", PTR) == "docs-202610220300"
    assert R.rollback(ssm, fake_s3v, "bbb", PTR) == "docs-202610230300"


def test_rollback_to_named_index(fake_s3v):
    seed(fake_s3v, "docs-202610210300", 3)
    seed(fake_s3v, "docs-202610220300", 3)
    seed(fake_s3v, "docs-202610230300", 3)
    ssm = FakeSSM({PTR: "docs-202610210300"})
    for v in ("docs-202610220300", "docs-202610230300"):
        ssm.put_parameter(Name=PTR, Value=v, Type="String", Overwrite=True)
    assert R.rollback(ssm, fake_s3v, "bbb", PTR, to="docs-202610210300") == "docs-202610210300"
    assert c.read_pointer(ssm, PTR) == "docs-202610210300"


def test_rollback_to_missing_index_leaves_pointer(fake_s3v):
    from botocore.exceptions import ClientError

    seed(fake_s3v, "docs-202610230300", 3)
    ssm = FakeSSM({PTR: "docs-202610230300"})
    with pytest.raises(ClientError):
        R.rollback(ssm, fake_s3v, "bbb", PTR, to="docs-202601010000")
    assert c.read_pointer(ssm, PTR) == "docs-202610230300"


def test_nightly_keeps_per_index_kms_key(fake_s3v):
    seed(fake_s3v, "docs-202610220300", 10)
    key = "arn:aws:kms:us-east-1:111122223333:key/1234abcd-12ab-34cd-56ef-1234567890ab"
    fake_s3v.indexes["docs-202610220300"]["info"]["encryptionConfiguration"] = {"sseType": "aws:kms", "kmsKeyArn": key}
    ssm = FakeSSM({PTR: "docs-202610220300"})
    out = R.run(s3v=fake_s3v, ssm=ssm, embed_factory=lambda d: fake_embedder(d), bucket="bbb", prefix="docs", pointer=PTR,
                text_key="text", dimension=None, grace_days=3, keep=2, now=NOW)
    assert fake_s3v.indexes[out["active"]]["info"]["encryptionConfiguration"] == {"sseType": "aws:kms", "kmsKeyArn": key}
