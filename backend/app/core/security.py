import hashlib
import uuid
from datetime import UTC, datetime, timedelta

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

from app.core.config import get_settings

ALGORITHM = "HS256"
ISSUER = "modelbench-api"
AUDIENCE = "modelbench-web"

_hasher = PasswordHasher()
# Verified when the account does not exist, so both cases take equally long.
_DUMMY_HASH = _hasher.hash("no-such-account")


class InvalidTokenError(Exception):
    pass


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password: str, hashed: str | None) -> bool:
    try:
        matches = _hasher.verify(hashed or _DUMMY_HASH, password)
    except (VerificationError, InvalidHashError):
        return False
    return matches and hashed is not None


def password_version(hashed_password: str | None) -> str:
    """Stored in each token, so changing a password ends existing sessions."""
    return hashlib.sha256((hashed_password or "").encode()).hexdigest()[:16]


def create_access_token(user_id: uuid.UUID, hashed_password: str | None) -> tuple[str, datetime]:
    settings = get_settings()
    now = datetime.now(UTC)
    expires_at = now + timedelta(minutes=settings.jwt_ttl_minutes)
    claims = {
        "sub": str(user_id),
        "ver": password_version(hashed_password),
        "iss": ISSUER,
        "aud": AUDIENCE,
        "iat": now,
        "exp": expires_at,
    }
    token = jwt.encode(claims, settings.jwt_secret.get_secret_value(), algorithm=ALGORITHM)
    return token, expires_at


def read_access_token(token: str) -> tuple[uuid.UUID, str]:
    """The user id and password version of a valid token."""
    try:
        claims = jwt.decode(
            token,
            get_settings().jwt_secret.get_secret_value(),
            algorithms=[ALGORITHM],
            issuer=ISSUER,
            audience=AUDIENCE,
            options={"require": ["sub", "ver", "iss", "aud", "exp"]},
        )
        return uuid.UUID(claims["sub"]), str(claims["ver"])
    except (jwt.PyJWTError, ValueError) as exc:
        raise InvalidTokenError from exc


def has_valid_token(authorization: str) -> bool:
    """Only checks the token itself, without the database. Endpoints use
    `get_current_user`, which also checks the account."""
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer":
        return False
    try:
        read_access_token(token.strip())
    except InvalidTokenError:
        return False
    return True
