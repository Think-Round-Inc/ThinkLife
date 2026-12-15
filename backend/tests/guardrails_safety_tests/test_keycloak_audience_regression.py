import asyncio

from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import jwt
import pytest

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from config import settings
from config.settings import Settings
from brain.guardrails.session_manager import SessionManager


DEFAULT_AUDIENCE = "thinklife-backend"
CUSTOM_AUDIENCE = "thinklife-custom-backend"


@pytest.fixture(scope="module")
def signing_keys():
    private_key = rsa.generate_private_key(
        public_exponent=65537,
        key_size=2048,
    )

    wrong_private_key = rsa.generate_private_key(
        public_exponent=65537,
        key_size=2048,
    )

    public_pem = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode("ascii")

    public_key_body = "".join(
        line
        for line in public_pem.splitlines()
        if not line.startswith("-----")
    )

    return {
        "private": private_key,
        "wrong_private": wrong_private_key,
        "public_body": public_key_body,
    }


def make_manager(monkeypatch, signing_keys, audience):
    monkeypatch.setattr(
        settings,
        "keycloak_audience",
        audience,
    )

    manager = SessionManager()

    assert manager.keycloak_audience == audience

    monkeypatch.setattr(
        manager,
        "_get_public_key",
        AsyncMock(
            return_value=signing_keys["public_body"]
        ),
    )

    return manager


def make_token(
    manager,
    signing_keys,
    audience,
    *,
    include_audience=True,
    wrong_signature=False,
    wrong_issuer=False,
    expired=False,
):
    now = datetime.now(timezone.utc)

    issuer = (
        f"{manager.keycloak_url}/realms/"
        f"{manager.keycloak_realm}"
    )

    if wrong_issuer:
        issuer = "https://invalid.example/realms/test"

    claims = {
        "iss": issuer,
        "sub": "synthetic-test-user",
        "iat": now - timedelta(minutes=10),
        "exp": (
            now - timedelta(minutes=1)
            if expired
            else now + timedelta(minutes=5)
        ),
        "realm_access": {
            "roles": ["thinklife_user"]
        },
        "session_state": "synthetic-test-session",
    }

    if include_audience:
        claims["aud"] = audience

    key = (
        signing_keys["wrong_private"]
        if wrong_signature
        else signing_keys["private"]
    )

    return jwt.encode(
        claims,
        key,
        algorithm="RS256",
    )


def test_default_audience_setting():
    fields = getattr(Settings, "model_fields", None)

    if fields is None:
        fields = Settings.__fields__

    assert (
        fields["keycloak_audience"].default
        == DEFAULT_AUDIENCE
    )


def test_environment_audience_configuration(monkeypatch):
    monkeypatch.setenv(
        "KEYCLOAK_AUDIENCE",
        CUSTOM_AUDIENCE,
    )

    configured = Settings()

    assert (
        configured.keycloak_audience
        == CUSTOM_AUDIENCE
    )


@pytest.mark.parametrize(
    "configured_audience, token_audience, "
    "include_audience, expected_valid",
    [
        pytest.param(
            DEFAULT_AUDIENCE,
            DEFAULT_AUDIENCE,
            True,
            True,
            id="correct-default-audience",
        ),
        pytest.param(
            CUSTOM_AUDIENCE,
            CUSTOM_AUDIENCE,
            True,
            True,
            id="correct-custom-audience",
        ),
        pytest.param(
            CUSTOM_AUDIENCE,
            DEFAULT_AUDIENCE,
            True,
            False,
            id="old-audience-rejected-after-configuration",
        ),
        pytest.param(
            DEFAULT_AUDIENCE,
            "unrelated-service",
            True,
            False,
            id="incorrect-audience",
        ),
        pytest.param(
            DEFAULT_AUDIENCE,
            None,
            False,
            False,
            id="missing-audience-claim",
        ),
        pytest.param(
            DEFAULT_AUDIENCE,
            "",
            True,
            False,
            id="empty-token-audience",
        ),
        pytest.param(
            DEFAULT_AUDIENCE,
            [DEFAULT_AUDIENCE, "account"],
            True,
            True,
            id="multiple-audiences-with-expected",
        ),
        pytest.param(
            DEFAULT_AUDIENCE,
            ["account", "unrelated-service"],
            True,
            False,
            id="multiple-audiences-without-expected",
        ),
    ],
)
def test_configured_audience_validation(
    monkeypatch,
    signing_keys,
    configured_audience,
    token_audience,
    include_audience,
    expected_valid,
):
    manager = make_manager(
        monkeypatch,
        signing_keys,
        configured_audience,
    )

    token = make_token(
        manager,
        signing_keys,
        token_audience,
        include_audience=include_audience,
    )

    result = asyncio.run(
        manager.validate_token(token)
    )

    assert result["valid"] is expected_valid, result

    manager._get_public_key.assert_awaited_once()

    if expected_valid:
        assert (
            result["user"]["user_id"]
            == "synthetic-test-user"
        )

        assert (
            result["user"]["roles"]
            == ["thinklife_user"]
        )

        assert (
            result["user"]["session_state"]
            == "synthetic-test-session"
        )
    else:
        assert "user" not in result


@pytest.mark.parametrize(
    "configured_audience",
    [
        pytest.param("", id="empty-configuration"),
        pytest.param("   ", id="whitespace-configuration"),
        pytest.param("\t\n", id="blank-configuration"),
    ],
)
def test_invalid_audience_configuration_fails_closed(
    monkeypatch,
    signing_keys,
    configured_audience,
):
    manager = make_manager(
        monkeypatch,
        signing_keys,
        configured_audience,
    )

    token = make_token(
        manager,
        signing_keys,
        DEFAULT_AUDIENCE,
    )

    result = asyncio.run(
        manager.validate_token(token)
    )

    assert result["valid"] is False

    assert result["error"] == (
        "Invalid Keycloak audience configuration"
    )

    assert "user" not in result

    manager._get_public_key.assert_not_awaited()


@pytest.mark.parametrize(
    "token_options",
    [
        pytest.param(
            {"wrong_signature": True},
            id="invalid-signature",
        ),
        pytest.param(
            {"wrong_issuer": True},
            id="incorrect-issuer",
        ),
        pytest.param(
            {"expired": True},
            id="expired-token",
        ),
    ],
)
def test_other_jwt_security_checks_preserved(
    monkeypatch,
    signing_keys,
    token_options,
):
    manager = make_manager(
        monkeypatch,
        signing_keys,
        CUSTOM_AUDIENCE,
    )

    token = make_token(
        manager,
        signing_keys,
        CUSTOM_AUDIENCE,
        **token_options,
    )

    result = asyncio.run(
        manager.validate_token(token)
    )

    assert result["valid"] is False, result
    assert "user" not in result


def test_missing_token_rejected(
    monkeypatch,
    signing_keys,
):
    manager = make_manager(
        monkeypatch,
        signing_keys,
        DEFAULT_AUDIENCE,
    )

    result = asyncio.run(
        manager.validate_token("")
    )

    assert result["valid"] is False
    assert result["error"] == "No token"

    manager._get_public_key.assert_not_awaited()
