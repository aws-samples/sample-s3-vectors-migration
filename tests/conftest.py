"""Offline fakes. No test touches the network or needs credentials.

The fakes take the API's own parameter names, and test_review_fixes.py checks
them against the botocore s3vectors and ssm service models, so a fake cannot
drift from the real API unnoticed."""
from __future__ import annotations

import datetime as dt
from typing import Any

import boto3
import numpy as np
import pytest
from botocore import UNSIGNED
from botocore.config import Config
from botocore.exceptions import ClientError


def client_error(code: str, op: str, status: int = 400) -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": code}, "ResponseMetadata": {"HTTPStatusCode": status}}, op)


@pytest.fixture
def s3v_client():
    """A real botocore client (for Stubber). Unsigned, so it holds no secrets
    and cannot sign a request."""
    return boto3.client("s3vectors", region_name="us-east-1", config=Config(signature_version=UNSIGNED))


@pytest.fixture
def ssm_client():
    return boto3.client("ssm", region_name="us-east-1", config=Config(signature_version=UNSIGNED))


class _Paginator:
    def __init__(self, fn, result_key: str):
        self.fn, self.result_key = fn, result_key

    def paginate(self, PaginationConfig=None, **kw):
        size = (PaginationConfig or {}).get("PageSize")
        token = None
        while True:
            args = dict(kw)
            if size:
                args["maxResults"] = size
            if token:
                args["nextToken"] = token
            page = self.fn(**args)
            yield page
            token = page.get("nextToken")
            if not token:
                return


class FakeS3Vectors:
    """In-memory S3 Vectors with brute-force cosine/euclidean search."""

    def __init__(self, now: dt.datetime | None = None, default_index_mode: str = "CLASSIC",
                 allow_mode_update: bool = True, list_indexes_page: int = 500, query_page: int = 100):
        # CreateIndex has no indexMode parameter: a new index takes this bucket default.
        self.default_index_mode = default_index_mode
        self.allow_mode_update = allow_mode_update
        # Real pages: ListIndexes up to maxResults, QueryVectors 100 results. Lower
        # list_indexes_page to exercise paging.
        self.list_indexes_page, self.query_page = list_indexes_page, query_page
        self.indexes: dict[str, dict[str, Any]] = {}
        self.calls: list[tuple[str, dict]] = []
        self.now = now or dt.datetime(2026, 10, 23, tzinfo=dt.UTC)

    def add_index(self, name, dimension=4, metric="cosine", nf=None, created=None, vectors=None, index_mode=None,
                  text_search=None):
        cfg = {**({"nonFilterableMetadataKeys": nf} if nf else {}),
               **({"textSearchConfigurations": text_search} if text_search else {})}
        self.indexes[name] = {
            "info": {"indexName": name, "dimension": dimension, "distanceMetric": metric, "dataType": "float32",
                     "creationTime": created or self.now,
                     **({"indexMode": index_mode} if index_mode else {}),
                     **({"metadataConfiguration": cfg} if cfg else {})},
            "vectors": dict(vectors or {}),
        }

    def _ix(self, name, op):
        if name not in self.indexes:
            raise client_error("NotFoundException", op, 404)
        return self.indexes[name]

    def get_index(self, vectorBucketName, indexName):
        self.calls.append(("get_index", {"indexName": indexName}))
        return {"index": dict(self._ix(indexName, "GetIndex")["info"])}

    def create_index(self, vectorBucketName, indexName, dataType, dimension, distanceMetric,
                     metadataConfiguration=None, encryptionConfiguration=None):
        self.calls.append(("create_index", {"indexName": indexName, "dimension": dimension,
                                            "metadataConfiguration": metadataConfiguration,
                                            "encryptionConfiguration": encryptionConfiguration}))
        if indexName in self.indexes:
            raise client_error("ConflictException", "CreateIndex", 409)
        cfg = metadataConfiguration or {}
        self.add_index(indexName, dimension, distanceMetric, cfg.get("nonFilterableMetadataKeys"),
                       index_mode=self.default_index_mode,
                       text_search=[{**t, "status": "ACTIVE"} for t in cfg.get("textSearchConfigurations", [])])
        if encryptionConfiguration:
            self.indexes[indexName]["info"]["encryptionConfiguration"] = dict(encryptionConfiguration)
        return {}

    def update_index_mode(self, vectorBucketName, indexMode, indexName=None):
        self.calls.append(("update_index_mode", {"indexName": indexName, "indexMode": indexMode}))
        ix = self._ix(indexName, "UpdateIndexMode")
        if not self.allow_mode_update:
            raise client_error("AccessDeniedException", "UpdateIndexMode", 403)
        ix["info"]["indexMode"] = indexMode
        return {}

    def put_vectors(self, vectorBucketName, indexName, vectors):
        self.calls.append(("put_vectors", {"indexName": indexName, "n": len(vectors)}))
        ix = self._ix(indexName, "PutVectors")
        assert 1 <= len(vectors) <= 500
        for v in vectors:
            assert len(v["data"]["float32"]) == ix["info"]["dimension"]
            ix["vectors"][v["key"]] = {"data": v["data"]["float32"], "metadata": v.get("metadata", {})}
        return {}

    def list_vectors(self, vectorBucketName, indexName, maxResults=500, nextToken=None,
                     returnData=False, returnMetadata=False):
        ix = self._ix(indexName, "ListVectors")
        keys = sorted(ix["vectors"])
        start = int(nextToken or 0)
        chunk = keys[start:start + maxResults]
        out = []
        for k in chunk:
            item: dict[str, Any] = {"key": k}
            if returnData:
                item["data"] = {"float32": ix["vectors"][k]["data"]}
            if returnMetadata:
                item["metadata"] = dict(ix["vectors"][k]["metadata"])
            out.append(item)
        resp: dict[str, Any] = {"vectors": out}
        if start + maxResults < len(keys):
            resp["nextToken"] = str(start + maxResults)
        return resp

    def query_vectors(self, vectorBucketName, indexName, topK, queryVector, filter=None,
                      returnMetadata=False, returnDistance=False, nextToken=None):
        ix = self._ix(indexName, "QueryVectors")
        q = np.asarray(queryVector["float32"], dtype=np.float32)
        metric = ix["info"]["distanceMetric"]
        scored = []
        for k, v in ix["vectors"].items():
            x = np.asarray(v["data"], dtype=np.float32)
            if metric == "cosine":
                d = 1 - float(q @ x / (np.linalg.norm(q) * np.linalg.norm(x)))
            else:
                d = float(np.linalg.norm(q - x))
            scored.append((d, k))
        scored.sort()
        start = int(nextToken or 0)
        page_end = min(start + self.query_page, topK)
        out = []
        for d, k in scored[start:page_end]:
            item: dict[str, Any] = {"key": k}
            if returnDistance:
                item["distance"] = d
            if returnMetadata:
                # copy: the real service returns fresh JSON, and LlamaIndex pops the text key
                item["metadata"] = dict(ix["vectors"][k]["metadata"])
            out.append(item)
        resp: dict[str, Any] = {"vectors": out, "distanceMetric": metric}
        if page_end < min(topK, len(scored)):
            resp["nextToken"] = str(page_end)
        return resp

    def list_indexes(self, vectorBucketName, prefix=None, maxResults=500, nextToken=None):
        names = sorted(n for n in self.indexes if not prefix or n.startswith(prefix))
        size = min(maxResults, self.list_indexes_page)
        start = int(nextToken or 0)
        resp: dict[str, Any] = {"indexes": [{"indexName": n, "creationTime": self.indexes[n]["info"]["creationTime"]}
                                            for n in names[start:start + size]]}
        if start + size < len(names):
            resp["nextToken"] = str(start + size)
        return resp

    def delete_index(self, vectorBucketName, indexName):
        self.calls.append(("delete_index", {"indexName": indexName}))
        self._ix(indexName, "DeleteIndex")
        del self.indexes[indexName]
        return {}

    def get_paginator(self, op):
        return {"list_vectors": _Paginator(self.list_vectors, "vectors"),
                "list_indexes": _Paginator(self.list_indexes, "indexes")}[op]


class FakeSSM:
    def __init__(self, initial: dict[str, str] | None = None):
        self.history: dict[str, list[str]] = {k: [v] for k, v in (initial or {}).items()}

    def get_parameter(self, Name):
        if Name not in self.history:
            raise client_error("ParameterNotFound", "GetParameter")
        return {"Parameter": {"Name": Name, "Value": self.history[Name][-1], "Version": len(self.history[Name])}}

    def put_parameter(self, Name, Value, Type, Overwrite=False):
        if Name in self.history and not Overwrite:
            raise client_error("ParameterAlreadyExists", "PutParameter")
        self.history.setdefault(Name, []).append(Value)
        return {"Version": len(self.history[Name])}

    def get_parameter_history(self, Name, MaxResults=50, NextToken=None):
        vals = self.history[Name]
        start = int(NextToken or 0)
        page = vals[start:start + MaxResults]
        resp = {"Parameters": [{"Name": Name, "Value": v, "Version": start + i + 1} for i, v in enumerate(page)]}
        if start + MaxResults < len(vals):
            resp["NextToken"] = str(start + MaxResults)
        return resp


@pytest.fixture
def fake_s3v():
    return FakeS3Vectors()


def unit(rng, dim):
    v = rng.standard_normal(dim).astype(np.float32)
    return (v / np.linalg.norm(v)).tolist()
