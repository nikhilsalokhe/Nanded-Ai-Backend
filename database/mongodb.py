"""MongoDB access. The connection string stays in the backend environment and is never returned by any API.

Collections:
- customers      read-only: the existing customer records (never written, migrated or restructured)
- conversations  owned by this app: chat history, one document per conversation
- sessions       owned by this app: login challenges and customer sessions (hashed tokens only)
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from pymongo import ASCENDING, MongoClient
from pymongo.collection import Collection
from pymongo.errors import PyMongoError

from config import settings

log = logging.getLogger("nanded.mongo")

_client: Optional[Any] = None
_indexes_ready = False


def set_client(client: Any) -> None:
    """Swap the client (tests use mongomock)."""
    global _client, _indexes_ready
    _client = client
    _indexes_ready = False


def client() -> Any:
    global _client
    if _client is None:
        _client = MongoClient(
            settings.mongodb_uri,
            serverSelectionTimeoutMS=settings.mongodb_timeout_ms,
            appname="nanded-city-ai",
            tz_aware=True,
        )
    return _client


def db() -> Any:
    return client()[settings.mongodb_database]


class ReadOnlyCollection:
    """Exposes only the read operations of the customer collection, so nothing here can modify it."""

    def __init__(self, collection: Collection):
        self._c = collection

    def find(self, *args: Any, **kwargs: Any):
        return self._c.find(*args, **kwargs)

    def find_one(self, *args: Any, **kwargs: Any):
        return self._c.find_one(*args, **kwargs)

    def distinct(self, *args: Any, **kwargs: Any):
        return self._c.distinct(*args, **kwargs)

    def count_documents(self, *args: Any, **kwargs: Any) -> int:
        return self._c.count_documents(*args, **kwargs)


def customers() -> ReadOnlyCollection:
    return ReadOnlyCollection(db()[settings.mongodb_collection])


def _ensure_indexes() -> None:
    """Indexes on this app's own collections only."""
    global _indexes_ready
    if _indexes_ready:
        return
    d = db()
    try:
        d[settings.conversations_collection].create_index([("sale_id", ASCENDING), ("updated_at", ASCENDING)])
        d[settings.sessions_collection].create_index("token_hash", unique=True, sparse=True)
        d[settings.sessions_collection].create_index("expires_at", expireAfterSeconds=0)
    except PyMongoError as exc:  # index creation is an optimisation; never block requests on it
        log.warning("Could not create indexes: %s", type(exc).__name__)
    _indexes_ready = True


def conversations() -> Collection:
    _ensure_indexes()
    return db()[settings.conversations_collection]


def sessions() -> Collection:
    _ensure_indexes()
    return db()[settings.sessions_collection]


def ping() -> dict[str, Any]:
    """Connectivity status without credentials."""
    try:
        client().admin.command("ping")
        count = customers().count_documents({})
        return {"connected": True, "database": settings.mongodb_database, "customer_records": count}
    except Exception as exc:  # noqa: BLE001 - report status, never the connection string
        log.warning("MongoDB ping failed: %s", type(exc).__name__)
        return {"connected": False, "database": settings.mongodb_database}
