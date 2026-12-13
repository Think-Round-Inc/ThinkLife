"""Regression coverage for anonymous and authenticated rate limiting."""

import asyncio

import pytest

from brain.guardrails.security_manager import SecurityManager


@pytest.fixture
def security():
    return SecurityManager()


def anonymous_context(session_id, user_id="anonymous"):
    return {
        "user_id": user_id,
        "session_id": session_id,
        "authenticated": False,
        "is_authenticated": False,
        "roles": [],
        "permissions": [],
    }


def authenticated_context(user_id, session_id):
    return {
        "user_id": user_id,
        "session_id": session_id,
        "authenticated": True,
        "is_authenticated": True,
        "roles": ["thinklife_user"],
        "permissions": [],
    }


def test_70_distinct_anonymous_sessions(security):
    async def exercise():
        decisions = []

        for i in range(70):
            result = await security.validate_user(
                anonymous_context(
                    f"session-{i}", f"client-user-{i}"
                ),
                token=None,
            )

            assert result["valid"]
            context = result["user_context"]

            assert context["user_id"] == "anonymous"
            assert context["is_authenticated"] is False
            assert context["roles"] == []

            decisions.append(
                security.check_rate_limit(
                    context["user_id"], context
                )
            )

        assert sum(decisions) == 70

    asyncio.run(exercise())


def test_same_anonymous_session_is_rate_limited(security):
    context = anonymous_context("same-session")

    decisions = [
        security.check_rate_limit("anonymous", context)
        for _ in range(61)
    ]

    assert decisions == [True] * 60 + [False]


def test_anonymous_sessions_have_independent_limits(security):
    first = anonymous_context("session-first")
    second = anonymous_context("session-second")

    for _ in range(60):
        assert security.check_rate_limit("anonymous", first)

    assert not security.check_rate_limit("anonymous", first)
    assert security.check_rate_limit("anonymous", second)


def test_authenticated_users_have_independent_limits(security):
    first = authenticated_context("user-first", "session-first")
    second = authenticated_context("user-second", "session-second")

    for _ in range(60):
        assert security.check_rate_limit("user-first", first)

    assert not security.check_rate_limit("user-first", first)
    assert security.check_rate_limit("user-second", second)


def test_authenticated_user_cannot_reset_limit_by_session(security):
    first = authenticated_context("same-user", "session-first")
    second = authenticated_context("same-user", "session-second")

    for _ in range(60):
        assert security.check_rate_limit("same-user", first)

    assert not security.check_rate_limit("same-user", second)


def test_anonymous_hourly_limit_is_enforced(security):
    security.config["rate_limiting"]["max_requests_per_minute"] = 100
    security.config["rate_limiting"]["max_requests_per_hour"] = 3

    context = anonymous_context("hourly-session")

    for _ in range(3):
        assert security.check_rate_limit("anonymous", context)

    assert not security.check_rate_limit("anonymous", context)


def test_spoofed_user_id_cannot_reset_same_session_limit(security):
    async def exercise():
        for i in range(61):
            context = anonymous_context(
                "same-session", f"spoofed-user-{i}"
            )

            context.update({
                "authenticated": True,
                "is_authenticated": True,
                "roles": ["thinklife_user"],
                "permissions": ["tavily_search"],
            })

            result = await security.validate_user(
                context, token=None
            )

            assert result["valid"]
            validated = result["user_context"]

            assert validated["user_id"] == "anonymous"
            assert validated["authenticated"] is False
            assert validated["is_authenticated"] is False
            assert validated["roles"] == []
            assert validated["permissions"] == []

            allowed = security.check_rate_limit(
                validated["user_id"], validated
            )

            assert allowed == (i < 60)

    asyncio.run(exercise())


def test_disabled_rate_limiting_preserves_behavior(security):
    security.config["rate_limiting"]["enabled"] = False
    context = anonymous_context("disabled-limit-session")

    assert all(
        security.check_rate_limit("anonymous", context)
        for _ in range(70)
    )



def test_expired_anonymous_buckets_are_removed(security):
    from datetime import datetime, timedelta

    context = anonymous_context("expired-session")
    assert security.check_rate_limit("anonymous", context)

    expired = datetime.now() - timedelta(hours=2)

    security._anonymous_rate_limits["expired-session"] = {
        "minute": [expired],
        "hour": [expired],
    }

    security._anonymous_cleanup_at = expired

    assert security.check_rate_limit(
        "anonymous", anonymous_context("new-session")
    )

    assert "expired-session" not in security._anonymous_rate_limits
    assert "new-session" in security._anonymous_rate_limits


def test_cleanup_preserves_active_anonymous_quotas(security):
    from datetime import datetime, timedelta

    context = anonymous_context("active-session")

    for _ in range(60):
        assert security.check_rate_limit("anonymous", context)

    security._anonymous_cleanup_at = (
        datetime.now() - timedelta(seconds=1)
    )

    assert security.check_rate_limit(
        "anonymous", anonymous_context("new-session")
    )

    assert "active-session" in security._anonymous_rate_limits
    assert not security.check_rate_limit("anonymous", context)


def test_invalid_session_ids_share_restrictive_quota(security):
    invalid_ids = [
        None,
        "",
        "   ",
        123,
        [],
        {},
        "x" * 257,
    ]

    for i in range(60):
        context = anonymous_context(
            invalid_ids[i % len(invalid_ids)]
        )
        assert security.check_rate_limit("anonymous", context)

    for session_id in invalid_ids:
        assert not security.check_rate_limit(
            "anonymous", anonymous_context(session_id)
        )

    assert not security.check_rate_limit(
        "anonymous", {"user_id": "anonymous"}
    )

    assert security.check_rate_limit(
        "anonymous", anonymous_context("valid-session")
    )


def test_authenticated_and_anonymous_namespaces_are_isolated(security):
    anonymous = anonymous_context("shared-identifier")

    authenticated = authenticated_context(
        "shared-identifier", "authenticated-session"
    )

    for _ in range(60):
        assert security.check_rate_limit("anonymous", anonymous)

    assert not security.check_rate_limit("anonymous", anonymous)

    for _ in range(60):
        assert security.check_rate_limit(
            "shared-identifier", authenticated
        )

    assert not security.check_rate_limit(
        "shared-identifier", authenticated
    )


def test_cleanup_is_not_repeated_for_every_request(security):
    context = anonymous_context("cleanup-session")

    assert security.check_rate_limit("anonymous", context)

    cleanup_at = security._anonymous_cleanup_at

    assert cleanup_at is not None

    for _ in range(10):
        assert security.check_rate_limit("anonymous", context)

    assert security._anonymous_cleanup_at == cleanup_at


def test_concurrent_anonymous_requests_preserve_quota(security):
    async def request():
        await asyncio.sleep(0)

        context = anonymous_context("concurrent-session")

        result = await security.validate_user(
            context, token=None
        )

        assert result["valid"]

        validated = result["user_context"]

        return security.check_rate_limit(
            validated["user_id"], validated
        )

    async def exercise():
        decisions = await asyncio.gather(
            *(request() for _ in range(70))
        )

        assert sum(decisions) == 60
        assert decisions.count(False) == 10

    asyncio.run(exercise())
