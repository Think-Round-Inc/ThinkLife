"""Regression coverage for anonymous and authenticated rate limiting."""

import asyncio

import pytest

from brain.guardrails.security_manager import SecurityManager
from brain.guardrails.auth_context import request_client_ip


@pytest.fixture(autouse=True)
def trusted_client_ip():
    scope = request_client_ip.set("192.0.2.10")
    try:
        yield
    finally:
        request_client_ip.reset(scope)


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


def test_70_distinct_sessions_from_same_ip(security):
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

        assert sum(decisions) == 60
        assert decisions.count(False) == 10

    asyncio.run(exercise())


def test_same_anonymous_ip_is_rate_limited(security):
    context = anonymous_context("same-session")

    decisions = [
        security.check_rate_limit("anonymous", context)
        for _ in range(61)
    ]

    assert decisions == [True] * 60 + [False]


def test_anonymous_ips_have_independent_limits(security):
    context = anonymous_context("shared-session")

    for _ in range(60):
        assert security.check_rate_limit("anonymous", context)

    assert not security.check_rate_limit("anonymous", context)

    scope = request_client_ip.set("192.0.2.20")
    try:
        assert security.check_rate_limit("anonymous", context)
    finally:
        request_client_ip.reset(scope)

    assert not security.check_rate_limit("anonymous", context)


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

    scope = request_client_ip.set("192.0.2.20")
    try:
        assert not security.check_rate_limit("same-user", second)
    finally:
        request_client_ip.reset(scope)


def test_anonymous_hourly_limit_is_enforced(security):
    security.config["rate_limiting"]["max_requests_per_minute"] = 100
    security.config["rate_limiting"]["max_requests_per_hour"] = 3

    context = anonymous_context("hourly-session")

    for _ in range(3):
        assert security.check_rate_limit("anonymous", context)

    assert not security.check_rate_limit("anonymous", context)


def test_spoofed_user_id_cannot_reset_same_ip_limit(security):
    async def exercise():
        for i in range(61):
            context = anonymous_context(
                f"session-{i}", f"spoofed-user-{i}"
            )

            context.update({
                "authenticated": True,
                "is_authenticated": True,
                "roles": ["thinklife_user"],
                "permissions": ["tavily_search"],
                "client_ip": f"198.51.100.{i + 1}",
                "ip_address": f"198.51.100.{i + 1}",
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

    security._anonymous_rate_limits["192.0.2.10"] = {
        "minute": [expired],
        "hour": [expired],
    }

    security._anonymous_cleanup_at = expired

    scope = request_client_ip.set("192.0.2.20")
    try:
        assert security.check_rate_limit(
            "anonymous", anonymous_context("new-session")
        )
    finally:
        request_client_ip.reset(scope)

    assert "192.0.2.10" not in security._anonymous_rate_limits
    assert "192.0.2.20" in security._anonymous_rate_limits


def test_cleanup_preserves_active_anonymous_quotas(security):
    from datetime import datetime, timedelta

    context = anonymous_context("active-session")

    for _ in range(60):
        assert security.check_rate_limit("anonymous", context)

    security._anonymous_cleanup_at = (
        datetime.now() - timedelta(seconds=1)
    )

    scope = request_client_ip.set("192.0.2.20")
    try:
        assert security.check_rate_limit(
            "anonymous", anonymous_context("new-session")
        )
    finally:
        request_client_ip.reset(scope)

    assert "192.0.2.10" in security._anonymous_rate_limits
    assert not security.check_rate_limit("anonymous", context)


def test_invalid_ips_share_restrictive_quota(security):
    invalid_ips = [
        None,
        "",
        "   ",
        "not-an-ip",
        "999.999.999.999",
        "192.0.2.10:8080",
        "fe80::1%eth0",
    ]

    for i in range(60):
        scope = request_client_ip.set(
            invalid_ips[i % len(invalid_ips)]
        )
        try:
            assert security.check_rate_limit(
                "anonymous", anonymous_context(f"session-{i}")
            )
        finally:
            request_client_ip.reset(scope)

    for invalid_ip in invalid_ips:
        scope = request_client_ip.set(invalid_ip)
        try:
            assert not security.check_rate_limit(
                "anonymous", anonymous_context("new-session")
            )
        finally:
            request_client_ip.reset(scope)

    assert None in security._anonymous_rate_limits

    assert security.check_rate_limit(
        "anonymous", anonymous_context("valid-session")
    )


def test_authenticated_and_anonymous_namespaces_are_isolated(security):
    anonymous = anonymous_context("shared-session")

    authenticated = authenticated_context(
        "192.0.2.10", "authenticated-session"
    )

    for _ in range(60):
        assert security.check_rate_limit("anonymous", anonymous)

    assert not security.check_rate_limit("anonymous", anonymous)

    for _ in range(60):
        assert security.check_rate_limit(
            "192.0.2.10", authenticated
        )

    assert not security.check_rate_limit(
        "192.0.2.10", authenticated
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
    async def request(index):
        await asyncio.sleep(0)

        context = anonymous_context(f"concurrent-session-{index}")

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
            *(request(i) for i in range(70))
        )

        assert sum(decisions) == 60
        assert decisions.count(False) == 10

    asyncio.run(exercise())


def test_missing_session_ids_cannot_bypass_ip_quota(security):
    for _ in range(60):
        assert security.check_rate_limit(
            "anonymous", {"user_id": "anonymous"}
        )

    assert not security.check_rate_limit(
        "anonymous", {"user_id": "anonymous"}
    )


def test_invalid_session_ids_cannot_bypass_ip_quota(security):
    invalid_ids = [None, "", "   ", 123, [], {}, "x" * 257]

    for i in range(60):
        assert security.check_rate_limit(
            "anonymous",
            anonymous_context(invalid_ids[i % len(invalid_ids)]),
        )

    for session_id in invalid_ids:
        assert not security.check_rate_limit(
            "anonymous", anonymous_context(session_id)
        )

    assert not security.check_rate_limit(
        "anonymous", anonymous_context("valid-session")
    )


def test_client_supplied_ip_cannot_reset_quota(security):
    for i in range(61):
        context = anonymous_context(f"session-{i}")
        context["client_ip"] = f"198.51.100.{i + 1}"
        context["ip_address"] = f"203.0.113.{i + 1}"

        assert security.check_rate_limit(
            "anonymous", context
        ) == (i < 60)

    assert set(security._anonymous_rate_limits) == {
        "192.0.2.10"
    }


@pytest.mark.parametrize(
    "first_ip, equivalent_ip",
    [
        ("192.0.2.10", "::ffff:192.0.2.10"),
        ("2001:db8::1", "2001:0db8:0:0:0:0:0:1"),
    ],
)
def test_equivalent_ip_addresses_share_quota(
    security, first_ip, equivalent_ip
):
    scope = request_client_ip.set(first_ip)
    try:
        for _ in range(60):
            assert security.check_rate_limit(
                "anonymous", anonymous_context("first-session")
            )
    finally:
        request_client_ip.reset(scope)

    scope = request_client_ip.set(equivalent_ip)
    try:
        assert not security.check_rate_limit(
            "anonymous", anonymous_context("second-session")
        )
    finally:
        request_client_ip.reset(scope)

    assert len(security._anonymous_rate_limits) == 1
