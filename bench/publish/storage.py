"""Object stores for the local snapshot and a private R2 Standard bucket."""

import os
from pathlib import Path

from .contract import atomic, digest


class Conflict(Exception):
    """The object changed since its last read."""


class Directory:
    remote = False

    def __init__(self, root):
        self.root = Path(root)

    def path(self, key):
        result = self.root / key
        if (
            not result.resolve().is_relative_to(self.root.resolve())
            or result.is_symlink()
        ):
            raise ValueError("unsafe key")
        return result

    def get(self, key):
        try:
            data = self.path(key).read_bytes()
            return data, digest(data)
        except FileNotFoundError:
            return None, None

    def put(self, key, data, expected=None):
        if self.get(key)[1] != expected:
            raise Conflict(key)
        atomic(self.path(key), data)

    def items(self):
        if self.root.exists():
            for path in self.root.rglob("*"):
                if path.is_file() and not path.is_symlink():
                    yield (
                        path.relative_to(self.root).as_posix(),
                        path.stat().st_size,
                        path.stat().st_mtime,
                    )

    def delete(self, key):
        self.path(key).unlink()


class R2:
    remote = True

    def __init__(self, bucket, *, mock=None):
        import re

        import boto3
        from botocore.config import Config

        if not re.fullmatch("[a-z0-9-]{3,63}", bucket):
            raise ValueError("invalid R2 bucket")
        if mock is None:
            account = os.environ["R2_ACCOUNT_ID"]
            if not re.fullmatch("[0-9a-f]{32}", account):
                raise ValueError("invalid R2 account")
            endpoint = f"https://{account}.r2.cloudflarestorage.com"
            access, secret = (
                os.environ["R2_ACCESS_KEY_ID"],
                os.environ["R2_SECRET_ACCESS_KEY"],
            )
        else:
            # The simulator can never receive production credentials.
            self.remote = False
            port = int(mock["port"])
            if not 1024 <= port <= 65535:
                raise ValueError("invalid local port")
            endpoint = f"http://127.0.0.1:{port}/cdn-cgi/local/r2/s3"
            access, secret = mock["access_key_id"], mock["secret_access_key"]
            if not access or not secret:
                raise ValueError("missing simulator credentials")
        self.bucket = bucket
        self.requests = {"class_a": 0, "class_b": 0, "deletes": 0}
        self.client = boto3.client(
            "s3",
            endpoint_url=endpoint,
            region_name="auto",
            aws_access_key_id=access,
            aws_secret_access_key=secret,
            config=Config(
                s3={"addressing_style": "path"},
                proxies={} if mock else None,
                retries={"mode": "standard", "total_max_attempts": 4},
                request_checksum_calculation="when_required",
            ),
        )

    def get(self, key):
        self.requests["class_b"] += 1
        try:
            obj = self.client.get_object(Bucket=self.bucket, Key=key)
            return obj["Body"].read(), obj["ETag"]
        except self.client.exceptions.NoSuchKey:
            return None, None

    def put(self, key, data, expected=None):
        from botocore.exceptions import ClientError

        condition = {"IfMatch": expected} if expected else {"IfNoneMatch": "*"}
        self.requests["class_a"] += 1
        try:
            self.client.put_object(Bucket=self.bucket, Key=key, Body=data, **condition)
        except ClientError as exc:
            if exc.response["ResponseMetadata"]["HTTPStatusCode"] in (409, 412):
                raise Conflict(key) from exc
            raise

    def items(self):
        pages = self.client.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket
        )
        for page in pages:
            self.requests["class_a"] += 1
            for obj in page.get("Contents", []):
                yield obj["Key"], obj["Size"], obj["LastModified"].timestamp()

    def delete(self, key):
        self.requests["deletes"] += 1
        self.client.delete_object(Bucket=self.bucket, Key=key)
