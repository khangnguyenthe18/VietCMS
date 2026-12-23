import jwt
import pytest

from app.config import settings
from app.models import Admin


@pytest.fixture
def admin(db):
    # Same shape as the row that migration 002 creates: plain-text password.
    db.add(Admin(email="admin@example.com", password_hash="admin123", name="Admin"))
    db.commit()
    return {"email": "admin@example.com", "password": "admin123"}


def login(api, credentials):
    return api.post("/api/v1/admin/login", json=credentials)


def test_login_gives_access_to_admin_pages(api, admin):
    token = login(api, admin).json()["token"]
    response = api.get("/api/v1/admin/clients", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 200


def test_first_login_replaces_a_plain_text_password_with_a_hash(api, admin, db):
    assert login(api, admin).status_code == 200
    stored = db.query(Admin).one().password_hash
    assert stored.startswith("$2") and "admin123" not in stored
    assert login(api, admin).status_code == 200


def test_login_rejects_wrong_credentials(api, admin):
    assert login(api, {**admin, "password": "wrong"}).status_code == 401
    assert login(api, {**admin, "email": "nobody@example.com"}).status_code == 401


def test_stored_hash_cannot_be_used_as_the_password(api, admin, db):
    login(api, admin)
    stored = db.query(Admin).one().password_hash
    assert login(api, {**admin, "password": stored}).status_code == 401


@pytest.mark.parametrize("token", [
    "not-a-token",
    jwt.encode({"sub": "admin@example.com", "admin_id": 1}, "another-secret", algorithm="HS256"),
    jwt.encode({"sub": "admin@example.com", "admin_id": 1, "exp": 1}, settings.JWT_SECRET_KEY, algorithm="HS256"),
])
def test_invalid_tokens_are_rejected(api, admin, token):
    response = api.get("/api/v1/admin/clients", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 401
