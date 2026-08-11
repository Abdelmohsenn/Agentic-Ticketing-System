from collections.abc import AsyncIterator
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.core.config import Settings, get_settings
from app.core.db import create_engine, create_session_factory, session_scope


@dataclass(slots=True)
class Container:
    """Holds process-wide resources so modules receive dependencies instead of
    importing the engine directly."""

    settings: Settings
    engine: AsyncEngine
    session_factory: async_sessionmaker[AsyncSession]

    @classmethod
    def create(cls, settings: Settings | None = None) -> "Container":
        settings = settings or get_settings()
        engine = create_engine(settings)
        return cls(
            settings=settings,
            engine=engine,
            session_factory=create_session_factory(engine),
        )

    def session(self):
        return session_scope(self.session_factory)

    async def dispose(self) -> None:
        await self.engine.dispose()


_container: Container | None = None


def get_container() -> Container:
    global _container
    if _container is None:
        _container = Container.create()
    return _container


async def get_session() -> AsyncIterator[AsyncSession]:
    """Request-scoped session, usable as a FastAPI dependency."""
    async with get_container().session() as session:
        yield session
