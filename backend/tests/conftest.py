import asyncio
import sys
import uuid
from collections.abc import Iterator

import pytest

from app.api.deps import get_current_user, limit_jobs, limit_requests
from app.main import app
from app.models import User, UserRole

if sys.platform == "win32":
    # asyncpg's connection termination races with asyncio's ProactorEventLoop
    # on Windows when many async tests share one event loop/connection pool,
    # producing spurious "Event loop is closed" failures unrelated to the
    # code under test. The selector loop does not have this issue.
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


@pytest.fixture(autouse=True)
def signed_in_admin(request: pytest.FixtureRequest) -> Iterator[None]:
    """Most tests are about an endpoint, not about who may call it, so they run
    as an administrator without rate limits. Tests marked `real_auth` do not."""
    if request.node.get_closest_marker("real_auth"):
        yield
        return
    admin = User(id=uuid.uuid4(), email="admin@test", role=UserRole.ADMIN, is_active=True)
    app.dependency_overrides[get_current_user] = lambda: admin
    app.dependency_overrides[limit_requests] = lambda: None
    app.dependency_overrides[limit_jobs] = lambda: None
    yield
    app.dependency_overrides.clear()
