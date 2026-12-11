import asyncio
import json
import os
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException, Request, status
from prisma import errors as prisma_errors
from prisma.errors import (
    ClientNotConnectedError,
    DataError,
    ForeignKeyViolationError,
    HTTPClientClosedError,
    MissingRequiredValueError,
    PrismaError,
    RawQueryError,
    RecordNotFoundError,
    TableNotFoundError,
    UniqueViolationError,
)

sys.path.insert(
    0, os.path.abspath("../../..")
)  # Adds the parent directory to the system path

from litellm._logging import verbose_proxy_logger
from litellm.proxy._types import ProxyErrorTypes, ProxyException, hash_token
from litellm.proxy.auth.auth_exception_handler import UserAPIKeyAuthExceptionHandler


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prisma_error",
    [
        PrismaError(),
        DataError(data={"user_facing_error": {"meta": {"table": "test_table"}}}),
        UniqueViolationError(
            data={"user_facing_error": {"meta": {"table": "test_table"}}}
        ),
        ForeignKeyViolationError(
            data={"user_facing_error": {"meta": {"table": "test_table"}}}
        ),
        MissingRequiredValueError(
            data={"user_facing_error": {"meta": {"table": "test_table"}}}
        ),
        RawQueryError(data={"user_facing_error": {"meta": {"table": "test_table"}}}),
        TableNotFoundError(
            data={"user_facing_error": {"meta": {"table": "test_table"}}}
        ),
        RecordNotFoundError(
            data={"user_facing_error": {"meta": {"table": "test_table"}}}
        ),
        HTTPClientClosedError(),
        ClientNotConnectedError(),
    ],
)
async def test_handle_authentication_error_db_unavailable(prisma_error):
    handler = UserAPIKeyAuthExceptionHandler()

    # Mock request and other dependencies
    mock_request = MagicMock()
    mock_request_data = {}
    mock_route = "/test"
    mock_span = None
    mock_api_key = "test-key"

    # Test with DB connection error when requests are allowed
    with patch(
        "litellm.proxy.proxy_server.general_settings",
        {"allow_requests_on_db_unavailable": True},
    ):
        result = await handler._handle_authentication_error(
            prisma_error,
            mock_request,
            mock_request_data,
            mock_route,
            mock_span,
            mock_api_key,
        )
        assert result.key_name == "failed-to-connect-to-db"
        assert result.token == "failed-to-connect-to-db"


@pytest.mark.asyncio
async def test_handle_authentication_error_budget_exceeded():
    handler = UserAPIKeyAuthExceptionHandler()

    # Mock request and other dependencies
    mock_request = MagicMock()
    mock_request_data = {}
    mock_route = "/test"
    mock_span = None
    mock_api_key = "test-key"

    # Test with budget exceeded error
    with pytest.raises(ProxyException) as exc_info:
        from litellm.exceptions import BudgetExceededError

        budget_error = BudgetExceededError(
            message="Budget exceeded", current_cost=100, max_budget=100
        )
        await handler._handle_authentication_error(
            budget_error,
            mock_request,
            mock_request_data,
            mock_route,
            mock_span,
            mock_api_key,
        )

    assert exc_info.value.type == ProxyErrorTypes.budget_exceeded


@pytest.mark.asyncio
async def test_route_passed_to_post_call_failure_hook():
    """
    This route is used by proxy track_cost_callback's async_post_call_failure_hook to check if the route is an LLM route
    """
    handler = UserAPIKeyAuthExceptionHandler()

    # Mock request and other dependencies
    mock_request = MagicMock()
    mock_request_data = {}
    test_route = "/custom/route"
    mock_span = None
    mock_api_key = "test-key"

    # Mock proxy_logging_obj.post_call_failure_hook
    with patch(
        "litellm.proxy.proxy_server.proxy_logging_obj.post_call_failure_hook",
        new_callable=AsyncMock,
    ) as mock_post_call_failure_hook:
        # Test with DB connection error
        with patch(
            "litellm.proxy.proxy_server.general_settings",
            {"allow_requests_on_db_unavailable": False},
        ):
            try:
                await handler._handle_authentication_error(
                    PrismaError(),
                    mock_request,
                    mock_request_data,
                    test_route,
                    mock_span,
                    mock_api_key,
                )
            except Exception as e:
                pass
            asyncio.sleep(1)
            # Verify post_call_failure_hook was called with the correct route
            mock_post_call_failure_hook.assert_called_once()
            call_args = mock_post_call_failure_hook.call_args[1]
            assert call_args["user_api_key_dict"].request_route == test_route


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "api_key, expected_api_key",
    [
        # raw non sk- bearer token (SQL injection payload) is hashed and marked
        # so it can never be looked up as a virtual key hash
        (
            "' OR pg_sleep(5)--",
            "hashed-unverified-" + hash_token("' OR pg_sleep(5)--"),
        ),
        # sk- keys are hashed exactly once by UserAPIKeyAuth
        ("sk-1234", hash_token("sk-1234")),
        # an already hashed token is passed through unchanged
        (hash_token("sk-1234"), hash_token("sk-1234")),
    ],
)
async def test_raw_api_key_not_passed_to_post_call_failure_hook(
    api_key, expected_api_key
):
    handler = UserAPIKeyAuthExceptionHandler()

    with patch(
        "litellm.proxy.proxy_server.proxy_logging_obj.post_call_failure_hook",
        new_callable=AsyncMock,
        return_value=None,
    ) as mock_post_call_failure_hook:
        with pytest.raises(ProxyException):
            await handler._handle_authentication_error(
                Exception("LiteLLM Virtual Key expected."),
                MagicMock(),
                {},
                "/chat/completions",
                None,
                api_key,
            )

    user_api_key_dict = mock_post_call_failure_hook.call_args[1]["user_api_key_dict"]
    assert user_api_key_dict.api_key == expected_api_key
    assert user_api_key_dict.token == expected_api_key


@pytest.mark.asyncio
async def test_rejected_raw_key_is_not_looked_up_or_cached_by_failure_logging():
    """
    Hashing a rejected non sk- key must not let failure logging fetch and cache
    it as a virtual key; a later request would then pass the cache-only check.
    """
    from litellm.proxy.hooks.proxy_track_cost_callback import _ProxyDBLogger

    raw_key = "legacy-key-without-sk-prefix"
    handler = UserAPIKeyAuthExceptionHandler()
    with patch(
        "litellm.proxy.proxy_server.proxy_logging_obj.post_call_failure_hook",
        new_callable=AsyncMock,
        return_value=None,
    ) as mock_post_call_failure_hook:
        with pytest.raises(ProxyException):
            await handler._handle_authentication_error(
                Exception("LiteLLM Virtual Key expected."),
                MagicMock(),
                {},
                "/chat/completions",
                None,
                raw_key,
            )
    logged_key = mock_post_call_failure_hook.call_args[1]["user_api_key_dict"].api_key

    mock_prisma_client = MagicMock()
    mock_prisma_client.get_data = AsyncMock()
    mock_cache = MagicMock()
    mock_cache.async_get_cache = AsyncMock(return_value=None)
    mock_cache.async_set_cache = AsyncMock()
    with patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client), patch(
        "litellm.proxy.proxy_server.user_api_key_cache", mock_cache
    ):
        await _ProxyDBLogger._enrich_failure_metadata_with_key_info(
            metadata={"user_api_key": logged_key}
        )

    assert raw_key not in logged_key
    mock_prisma_client.get_data.assert_not_called()
    mock_cache.async_set_cache.assert_not_called()


@pytest.mark.asyncio
async def test_non_sk_master_key_failure_keeps_master_key_alias():
    """
    A rejected request carrying a non sk- master key (e.g. an end-user budget
    rejection) must still be recognized as the master key by spend logging.
    """
    from litellm.proxy.spend_tracking.spend_tracking_utils import _is_master_key

    master_key = "my-master-key-without-sk-prefix"
    handler = UserAPIKeyAuthExceptionHandler()
    with patch("litellm.proxy.proxy_server.master_key", master_key), patch(
        "litellm.proxy.proxy_server.proxy_logging_obj.post_call_failure_hook",
        new_callable=AsyncMock,
        return_value=None,
    ) as mock_post_call_failure_hook:
        with pytest.raises(ProxyException):
            await handler._handle_authentication_error(
                Exception("Budget exceeded for end user"),
                MagicMock(),
                {},
                "/chat/completions",
                None,
                master_key,
            )
    logged_key = mock_post_call_failure_hook.call_args[1]["user_api_key_dict"].api_key

    assert logged_key == hash_token(master_key)
    assert _is_master_key(api_key=logged_key, _master_key=master_key)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "api_key, master_key",
    [("clé-non-ascii", "sk-master"), ("raw-key", "maître-clé")],
)
async def test_non_ascii_key_still_returns_auth_error(api_key, master_key):
    handler = UserAPIKeyAuthExceptionHandler()
    with patch("litellm.proxy.proxy_server.master_key", master_key), patch(
        "litellm.proxy.proxy_server.proxy_logging_obj.post_call_failure_hook",
        new_callable=AsyncMock,
        return_value=None,
    ) as mock_post_call_failure_hook:
        with pytest.raises(ProxyException) as exc_info:
            await handler._handle_authentication_error(
                Exception("LiteLLM Virtual Key expected."),
                MagicMock(),
                {},
                "/chat/completions",
                None,
                api_key,
            )
    assert exc_info.value.code == "401"
    logged_key = mock_post_call_failure_hook.call_args[1]["user_api_key_dict"].api_key
    assert logged_key == "hashed-unverified-" + hash_token(api_key)
