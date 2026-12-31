from typing import Annotated

from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.exceptions import ForbiddenError, UnauthorizedError
from app.core.rate_limit import enforce_rate_limit
from app.core.security import InvalidTokenError, password_version, read_access_token
from app.crud import users
from app.db.session import get_db
from app.models import User
from app.models.enums import UserRole

_bearer = HTTPBearer(auto_error=False)


async def get_current_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> User:
    if credentials is None:
        raise UnauthorizedError("Sign in to continue")
    try:
        user_id, version = read_access_token(credentials.credentials)
    except InvalidTokenError as exc:
        raise UnauthorizedError("Your session has expired. Sign in again.") from exc
    # Loaded on every request, so disabling an account takes effect at once.
    user = await users.get_user(db, user_id)
    if user is None or not user.is_active or password_version(user.hashed_password) != version:
        raise UnauthorizedError("Your session has expired. Sign in again.")
    # Gives the connection back until the endpoint needs one, because some wait
    # for another service first.
    await db.commit()
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]


async def require_admin(user: CurrentUser) -> User:
    if user.role != UserRole.ADMIN:
        raise ForbiddenError("Only an administrator can do this")
    return user


async def limit_requests(user: CurrentUser) -> None:
    await enforce_rate_limit("api", str(user.id), get_settings().rate_limit_per_minute)


async def limit_jobs(user: CurrentUser) -> None:
    """For endpoints that put work on a worker, which is far more expensive."""
    await enforce_rate_limit("jobs", str(user.id), get_settings().rate_limit_jobs_per_minute)
