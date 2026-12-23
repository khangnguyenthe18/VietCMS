import pytest


def test_returns_working_credentials(register):
    data = register()
    assert data["api_key"].startswith("sk_live_")
    assert data["hmac_secret"].startswith("whsec_")


def test_rejects_duplicate_email(api, register):
    register("same@example.com")
    response = api.post("/register", json={
        "organization_name": "Another", "email": "same@example.com",
        "password": "a-long-password", "webhook_url": "https://example.com/hook",
    })
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "EMAIL_EXISTS"


@pytest.mark.parametrize("field, value", [
    ("email", "not-an-email"),
    ("password", "short"),
    ("webhook_url", "not-a-url"),
    ("organization_name", "ab"),
])
def test_rejects_invalid_input(api, field, value):
    payload = {
        "organization_name": "Test Organization", "email": "client@example.com",
        "password": "a-long-password", "webhook_url": "https://example.com/webhook",
    }
    assert api.post("/register", json={**payload, field: value}).status_code == 422
