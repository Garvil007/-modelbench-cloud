import uuid

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import ConflictError, NotFoundError
from app.models import User
from app.models.enums import UserRole


def normalize_email(email: str) -> str:
    return email.strip().lower()


async def get_user(db: AsyncSession, user_id: uuid.UUID) -> User | None:
    return await db.get(User, user_id)


async def get_user_by_email(db: AsyncSession, email: str) -> User | None:
    result = await db.execute(select(User).where(func.lower(User.email) == normalize_email(email)))
    return result.scalar_one_or_none()


async def create_user(
    db: AsyncSession, email: str, hashed_password: str, role: UserRole, full_name: str | None = None
) -> User:
    if await get_user_by_email(db, email):
        raise ConflictError(f"A user with the email {normalize_email(email)} already exists")
    user = User(
        email=normalize_email(email),
        hashed_password=hashed_password,
        role=role,
        full_name=full_name,
    )
    db.add(user)
    await db.commit()
    await db.refresh(user)
    return user


async def update_user(db: AsyncSession, email: str, **changes: object) -> User:
    user = await get_user_by_email(db, email)
    if user is None:
        raise NotFoundError(f"No user with the email {normalize_email(email)}")
    for name, value in changes.items():
        setattr(user, name, value)
    await db.commit()
    await db.refresh(user)
    return user
