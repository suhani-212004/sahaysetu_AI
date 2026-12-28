import os
import tempfile

# Point the app at a throwaway database and configure test-only admin credentials
# before any app module is imported.
_tmp = tempfile.mkdtemp(prefix="collegeflow-tests-")
os.environ["DATABASE_URL"] = f"sqlite:///{os.path.join(_tmp, 'test.db')}"
os.environ["APP_ENV"] = "test"
os.environ["ADMIN_USERNAME"] = "test-admin"
os.environ["ADMIN_PASSWORD"] = "test-secret-password-123"
os.environ["AUTH_SECRET"] = "test-auth-signing-secret-for-pytest-only"
os.environ["RATE_LIMIT_SYNC_PER_MIN"] = "100"
os.environ["RATE_LIMIT_LOGIN_PER_MIN"] = "100"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402


@pytest.fixture
def auth_headers() -> dict[str, str]:
    client = TestClient(app)
    resp = client.post(
        "/api/auth/login",
        json={"username": os.environ["ADMIN_USERNAME"], "password": os.environ["ADMIN_PASSWORD"]},
    )
    assert resp.status_code == 200, resp.text
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}
