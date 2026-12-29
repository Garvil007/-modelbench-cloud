from fastapi import APIRouter, Depends, Request
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import CurrentUser
from app.core.config import get_settings
from app.core.exceptions import UnauthorizedError
from app.core.rate_limit import enforce_rate_limit
from app.core.security import create_access_token, verify_password
from app.crud import users
from app.db.session import get_db
from app.schemas.auth import LoginRequest, LoginResult, UserRead
from app.schemas.common import ApiEnvelope

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/login", response_model=ApiEnvelope[LoginResult])
async def login(
    payload: LoginRequest, request: Request, db: AsyncSession = Depends(get_db)
) -> ApiEnvelope[LoginResult]:
    """Limited per address and per account, so neither one address trying many
    accounts nor many addresses trying one account can guess passwords quickly."""
    limit = get_settings().rate_limit_login_per_minute
    address = request.client.host if request.client else "unknown"
    await enforce_rate_limit("login-address", address, limit, fail_closed=True)
    await enforce_rate_limit(
        "login-account", users.normalize_email(payload.email), limit, fail_closed=True
    )

    user = await users.get_user_by_email(db, payload.email)
    # Hashing is slow on purpose; keep it off the event loop.
    is_valid = await run_in_threadpool(
        verify_password, payload.password, user.hashed_password if user else None
    )
    if user is None or not is_valid or not user.is_active:
        raise UnauthorizedError("Incorrect email or password")

    token, expires_at = create_access_token(user.id, user.hashed_password)
    return ApiEnvelope(
        success=True,
        data=LoginResult(
            access_token=token, expires_at=expires_at, user=UserRead.model_validate(user)
        ),
    )


@router.get("/me", response_model=ApiEnvelope[UserRead])
async def get_me(user: CurrentUser) -> ApiEnvelope[UserRead]:
    return ApiEnvelope(success=True, data=UserRead.model_validate(user))
