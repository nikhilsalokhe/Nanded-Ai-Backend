from __future__ import annotations

import copy

import mongomock
import pytest

from config import settings
from database import mongodb
from main import app
from security import rate_limit
from security.session import CustomerSession, require_customer
from services.customer_service import load_demo_record
from tests.mongo_fixtures import DOCS


def pytest_configure(config):
    config.addinivalue_line("markers", "real_auth: use the real session dependency (sign in through the API)")


@pytest.fixture(autouse=True)
def mongo():
    """A fresh in-memory MongoDB for every test, holding only synthetic test customers."""
    client = mongomock.MongoClient(tz_aware=True)
    client[settings.mongodb_database][settings.mongodb_collection].insert_many(copy.deepcopy(DOCS))
    mongodb.set_client(client)
    rate_limit.reset()
    yield client
    mongodb.set_client(None)


@pytest.fixture(autouse=True)
def demo_session(request):
    """Phase 1 tests run against the bundled demo record, signed in as a demo customer."""
    if request.node.get_closest_marker("real_auth"):
        yield
        return

    async def _demo_customer() -> CustomerSession:
        return CustomerSession(session_id="test", sale_id=0, record=load_demo_record())

    app.dependency_overrides[require_customer] = _demo_customer
    yield
    app.dependency_overrides.pop(require_customer, None)
