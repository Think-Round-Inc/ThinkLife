# Keycloak Setup (Local via Docker)

This guide covers setting up Keycloak locally using Docker for ThinkLife authentication.

## Quick Start

If you have the `docker-compose.yml` file in the root or backend directory, simply run:

```bash
docker-compose up -d keycloak
```

This will typically start Keycloak on `http://localhost:8080`.

## Configuration Steps

### 1. Verify Container Status

Check if Keycloak is running:

```bash
docker ps | grep keycloak
```

You should see a container listening on port `8080`.

### 2. Access Admin Console

1.  Open browser: `http://localhost:8080`
2.  Click **"Administration Console"**.
3.  Login with default credentials (check your `docker-compose.yml`):
    *   **Username:** `admin`
    *   **Password:** `admin`

### 3. Create Realm and Client

You need to configure a Realm and a Client for the frontend application.

1.  **Create Realm:**
    *   Hover over "Master" in the top-left dropdown.
    *   Click **"Create Realm"**.
    *   Name: `thinklife` (or your preferred name).
    *   Click **Create**.

2.  **Create Client:**
    *   Go to **Clients** in the left menu.
    *   Click **Create client**.
    *   **Client ID:** `thinklife-frontend`
    *   **Client type:** `OpenID Connect`
    *   Click **Next**.

3.  **Client Settings:**
    *   **Standard Flow:** Enabled (checked).
    *   **Direct Access Grants:** Enabled (checked).
    *   **Valid Redirect URIs:** `http://localhost:3000/*` (allows redirects to frontend).
    *   **Web Origins:** `http://localhost:3000` (allows CORS from frontend).
    *   **Valid Post Logout Redirect URIs:** `http://localhost:3000/*`
    *   Click **Save**.

### 4. Environment Variables

Update your `frontend/.env.local` file to match these settings:

```env
# Keycloak Configuration
NEXT_PUBLIC_KEYCLOAK_URL=http://localhost:8080
NEXT_PUBLIC_KEYCLOAK_REALM=thinklife
NEXT_PUBLIC_KEYCLOAK_CLIENT_ID=thinklife-frontend
```

### 5. Configure Backend Audience Mapper

The backend requires the audience `thinklife-backend` in access
tokens issued to the `thinklife-frontend` client.

Without this audience, otherwise valid tokens will be rejected.

#### Audience Mapper Configuration

In the Keycloak Administration Console:

1. Select the `thinklife` realm.
2. Navigate to Clients and select `thinklife-frontend`.
3. Open the Client scopes tab.
4. Select `thinklife-frontend-dedicated`.
5. Open the Mappers tab.
6. Check whether an equivalent Audience mapper already exists.
7. If absent, select Add mapper, By configuration, and Audience.
8. Configure the following settings:

   | Setting | Value |
   | --- | --- |
   | Name | thinklife-backend-audience |
   | Mapper Type | Audience |
   | Included Custom Audience | thinklife-backend |
   | Add to access token | ON |

9. Save the mapper and obtain a fresh access token.

Do not create a duplicate mapper if the required audience
is already included in access tokens.

#### Expected Access Token Claims

- Issuer: http://localhost:8080/realms/thinklife
- Audience: must include thinklife-backend
- Authorized client: thinklife-frontend
- Realm roles: thinklife_user for users assigned that role

Additional audiences, such as account, may be present.

#### Authentication Verification

Local runtime verification using Keycloak 24.0.1 confirmed:

- Real Keycloak login successful.
- Required backend audience present.
- Valid token and session accepted.
- Trusted roles extracted from the verified token.
- Tampered and invalid tokens rejected.
- Untrusted client identity and roles ignored.
- Tokenless role spoofing prevented.

Isolated JWT regression checks using temporary RSA keys confirmed:

- Correct audience accepted.
- Correctly signed token with incorrect audience rejected.
- Expired token rejected.

Only public key retrieval was mocked in the isolated checks.

Signature, issuer, audience and expiration validation remain
enabled. Authentication fails closed if the public key cannot
be retrieved or token verification fails.

#### Deployment Requirement

Shared staging and other deployment environments must also
issue access tokens containing the required backend audience.

Local verification does not establish that shared staging
already has the required mapper configured.

Deployment administrators should verify the audience claim
in freshly issued access tokens.

Never expose complete access tokens or user credentials
in documentation, logs or pull request comments.

## Common Commands

**Check logs:**
```bash
docker logs <container_name>
```

**Check env vars inside container:**
```bash
docker exec <container_name> env | grep KEYCLOAK
```

## Troubleshooting

*   **Connection Refused:** Ensure nothing else is using port 8080.
*   **CORS Errors:** Double-check **Web Origins** in the Client settings. It must match your frontend URL exactly (`http://localhost:3000` with no trailing slash).
*   **Infinite Redirect Loop:** Check **Valid Redirect URIs**. Ensure it includes `/*`.


## Configurable backend JWT audience

The backend reads its expected JWT audience from the
`keycloak_audience` application setting.

The default remains `thinklife-backend` for backward
compatibility. Deployments can override this setting using
the following environment variable:

```env
KEYCLOAK_AUDIENCE=thinklife-backend
```

Set this variable to the audience configured for the backend
in the corresponding Keycloak environment. Restart the
backend after changing the configuration.

Audience verification remains enabled. Tokens with missing,
empty, or incorrect audience claims are rejected. Empty or
whitespace-only backend audience configuration also causes
token validation to fail closed.

Existing JWT signature, issuer, and expiration verification
remain unchanged.

### Shared staging verification before merging

The following deployment checks must be completed before
merging the audience configuration changes:

1. Confirm the expected backend audience in the shared
   staging backend configuration.
2. Confirm that the Keycloak audience mapper for the
   frontend client includes the same backend audience
   in issued access tokens.
3. If using a custom audience mapper, ensure that the
   configured audience matches `KEYCLOAK_AUDIENCE` and
   that inclusion in access tokens is enabled.
4. Obtain a fresh access token through the normal staging
   authentication flow.
5. Verify that its `aud` claim contains the configured
   backend audience without exposing the token in logs,
   screenshots, or pull request comments.
6. Verify that an authenticated staging request succeeds
   and that existing role-based authorization is preserved.
7. Verify that a token with an incorrect audience is rejected.

Do not disable JWT audience verification to work around
a missing or incorrectly configured audience mapper.

Local regression tests use signed synthetic JWTs to verify
default and custom audiences, invalid audience rejection,
invalid configuration handling, and preservation of existing
JWT security checks.

Local regression testing does not establish that the shared
staging audience mapper is configured correctly. Shared
staging verification remains a pre-merge requirement.
