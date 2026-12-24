"""Authentication middleware, consent validation and bulk database operations of the API."""

from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient
from sqlalchemy import Column, Integer, String
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import declarative_base

from api.compliance.consent_validation import ConsentStatus, ConsentValidator
from api.database.batch_operations import (
    BatchInsertError,
    BatchOperationError,
    bulk_delete,
    bulk_fetch,
    bulk_insert,
    bulk_update,
)
from api.exceptions import ExpiredTokenError, InvalidTokenError
from api.middleware.authentication import AuthenticationMiddleware
from api.services.auth_manager import TokenPayload

Base = declarative_base()


class Item(Base):  # type: ignore[misc,valid-type]
    __tablename__ = "items"
    id = Column(Integer, primary_key=True)
    name = Column(String)


def payload(**changes):
    values = {
        "user_id": "user123",
        "username": "tester",
        "roles": ["user"],
        "exp": datetime.utcnow() + timedelta(hours=1),
    }
    return TokenPayload(**{**values, **changes})


class TestAuthenticationMiddleware:
    @pytest.fixture
    def client(self):
        app = FastAPI()
        app.add_middleware(AuthenticationMiddleware)

        @app.get("/health")
        async def health():
            return {"status": "ok"}

        @app.get("/v1/data")
        async def data(request: Request):
            user = getattr(request.state, "user", None)
            if user is None:
                raise HTTPException(status_code=401, detail="Not authenticated")
            return {"user": user.user_id}

        return TestClient(app)

    @staticmethod
    def verify_with(monkeypatch, outcome):
        async def verify(self, token):
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        monkeypatch.setattr(AuthenticationMiddleware, "_verify_token", verify)

    def test_public_path_ignores_the_token(self, client, monkeypatch):
        self.verify_with(monkeypatch, InvalidTokenError("bad"))
        response = client.get("/health", headers={"Authorization": "Bearer bad"})
        assert response.json() == {"status": "ok"}

    @pytest.mark.parametrize("headers", [{}, {"Authorization": "no-bearer-prefix"}])
    def test_missing_or_malformed_token_attaches_no_user(self, client, headers):
        assert client.get("/v1/data", headers=headers).status_code == 401

    def test_valid_token_attaches_the_user(self, client, monkeypatch):
        self.verify_with(monkeypatch, payload())
        response = client.get("/v1/data", headers={"Authorization": "Bearer good"})
        assert response.json() == {"user": "user123"}

    @pytest.mark.parametrize(
        "error,status,code",
        [
            (ExpiredTokenError("Token has expired"), 401, "TOKEN_EXPIRED"),
            (InvalidTokenError("Invalid token"), 401, "INVALID_TOKEN"),
            (RuntimeError("database password: x"), 500, "INTERNAL_SERVER_ERROR"),
        ],
    )
    def test_failed_verification(self, client, monkeypatch, error, status, code):
        self.verify_with(monkeypatch, error)
        response = client.get("/v1/data", headers={"Authorization": "Bearer token"})
        assert response.status_code == status
        assert response.json()["error"]["code"] == code
        assert "password" not in response.text


class TestConsentValidation:
    @pytest.fixture
    def validator(self):
        return ConsentValidator()

    def test_granted_purpose_is_valid(self, validator):
        validator.record_consent("s1", ["research"], ["eeg"], expiry_days=30)
        result = validator.validate_consent("s1", ["research"], "eeg")
        assert result.is_valid and result.missing_purposes == []

    def test_purpose_that_was_not_granted(self, validator):
        validator.record_consent("s1", ["research"], ["eeg"])
        result = validator.validate_consent("s1", ["marketing"])
        assert not result.is_valid and result.missing_purposes == ["marketing"]

    def test_no_record(self, validator):
        assert not validator.validate_consent("nobody", ["research"]).is_valid

    def test_expired_consent(self, validator):
        record = validator.record_consent("s1", ["research"], ["eeg"], expiry_days=1)
        record.expires_at = datetime.utcnow() - timedelta(days=1)
        assert not validator.validate_consent("s1", ["research"], "eeg").is_valid

    def test_revoked_consent(self, validator):
        record = validator.record_consent("s1", ["research"], ["eeg"])
        assert validator.revoke_consent("s1", revoked_by="s1") == [record.consent_id]
        assert record.status is ConsentStatus.REVOKED
        assert not validator.validate_consent("s1", ["research"], "eeg").is_valid

    def test_new_consent_supersedes_the_old_one(self, validator):
        first = validator.record_consent("s1", ["research"], ["eeg"])
        second = validator.record_consent("s1", ["analytics"], ["eeg"])
        assert first.status is ConsentStatus.SUPERSEDED
        assert first.superseded_by == second.consent_id
        assert not validator.validate_consent("s1", ["research"], "eeg").is_valid


class TestBatchOperations:
    @staticmethod
    def session(rowcount=1):
        session = AsyncMock()
        session.execute.return_value = MagicMock(rowcount=rowcount)
        return session

    async def test_insert_splits_into_batches(self):
        session = self.session()
        session.execute.side_effect = [MagicMock(rowcount=n) for n in (2, 2, 1)]
        records = [{"id": i, "name": f"n{i}"} for i in range(5)]
        assert await bulk_insert(session, Item, records, batch_size=2) == 5
        assert session.execute.await_count == 3

    async def test_empty_input_touches_nothing(self):
        session = self.session()
        assert await bulk_insert(session, Item, []) == 0
        assert await bulk_fetch(session, Item, "id", []) == []
        session.execute.assert_not_awaited()

    async def test_update_and_delete(self):
        session = self.session(rowcount=2)
        assert await bulk_update(session, Item, "id", [1, 2], {"name": "x"}) == 2
        assert await bulk_delete(session, Item, "id", [1, 2]) == 2

    async def test_values_are_bound_not_interpolated(self):
        session = self.session()
        hostile = "test'; DROP TABLE users; --"
        await bulk_fetch(session, Item, "name", [hostile])
        statement = session.execute.await_args.args[0].compile(dialect=postgresql.dialect())
        assert "DROP TABLE" not in str(statement)
        assert [hostile] in statement.params.values()

    async def test_database_failure_is_wrapped(self):
        session = self.session()
        session.execute.side_effect = ConnectionError("down")
        with pytest.raises(BatchInsertError):
            await bulk_insert(session, Item, [{"id": 1, "name": "a"}])
        with pytest.raises(BatchOperationError):
            await bulk_fetch(session, Item, "id", [1])
