"""
Regression tests: the combined_view token lookup must bind the token as a
query parameter instead of interpolating it into the SQL string.
"""

import os
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

sys.path.insert(
    0, os.path.abspath("../../../..")
)  # Adds the parent directory to the system path

from litellm.proxy.utils import PrismaClient, ProxyLogging

INJECTION_PAYLOAD = "' OR pg_sleep(5)--"


@pytest.fixture(autouse=True)
def mock_prisma_binary():
    """Mock prisma.Prisma to avoid requiring generated Prisma binaries for unit tests."""
    mock_module = MagicMock()
    with patch.dict(sys.modules, {"prisma": mock_module}):
        yield


@pytest.fixture
def prisma_client():
    proxy_logging = AsyncMock(spec=ProxyLogging)
    proxy_logging.failure_handler = AsyncMock()
    client = PrismaClient(database_url="mock://test", proxy_logging_obj=proxy_logging)
    client.db = MagicMock()
    client.db.query_first = AsyncMock(return_value=None)
    return client


@pytest.mark.asyncio
async def test_combined_view_lookup_binds_token_as_parameter(prisma_client):
    with patch(
        "litellm.proxy.utils._lookup_deprecated_key",
        new_callable=AsyncMock,
        return_value=None,
    ):
        response = await prisma_client.get_data(
            token=INJECTION_PAYLOAD,
            table_name="combined_view",
            query_type="find_unique",
        )

    assert response is None
    prisma_client.db.query_first.assert_awaited_once()
    call = prisma_client.db.query_first.await_args
    sql_query = call.args[0]
    assert "WHERE v.token = $1" in sql_query
    assert INJECTION_PAYLOAD not in sql_query
    assert call.args[1:] == (INJECTION_PAYLOAD,)


@pytest.mark.asyncio
async def test_cached_plan_fallback_retry_keeps_bound_parameters(prisma_client):
    prisma_client.db.query_first = AsyncMock(
        side_effect=[Exception("cached plan must not change result type"), None]
    )

    await prisma_client._query_first_with_cached_plan_fallback(
        "SELECT * FROM t WHERE token = $1", INJECTION_PAYLOAD
    )

    assert prisma_client.db.query_first.await_count == 2
    retry_call = prisma_client.db.query_first.await_args_list[1]
    assert "cache_invalidated_" in retry_call.args[0]
    assert INJECTION_PAYLOAD not in retry_call.args[0]
    assert retry_call.args[1:] == (INJECTION_PAYLOAD,)
