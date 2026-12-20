"""Verify that replyclerk works when installed non-editably outside the repo."""

from __future__ import annotations

from fastapi.testclient import TestClient

from replyclerk.api import create_app
from replyclerk.config import Settings
from replyclerk.fakes import FakeLLM

EXPECTED_EXAMPLE_IDS = ["r01", "r20", "r29", "r37", "r47"]


def main() -> None:
    """Create the FastAPI app with FakeLLM and verify GET /examples returns all 5 examples."""
    app = create_app(Settings(), FakeLLM.default())
    client = TestClient(app)

    response = client.get("/examples")
    assert response.status_code == 200, f"Expected 200, got {response.status_code}: {response.text}"

    rows = response.json()
    actual_ids = [row["id"] for row in rows]
    assert actual_ids == EXPECTED_EXAMPLE_IDS, (
        f"Expected {EXPECTED_EXAMPLE_IDS}, got {actual_ids}"
    )
    print(f"OK: GET /examples returned {len(rows)} examples: {actual_ids}")


if __name__ == "__main__":
    main()
