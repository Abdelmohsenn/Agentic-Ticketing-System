"""Connectivity smoke test: verifies DATABASE_URL works and pgvector is enabled.

Usage: uv run python scripts/check_db.py
"""

import asyncio

from sqlalchemy import text

from app.core.container import Container


async def main() -> int:
    container = Container.create()
    try:
        async with container.engine.connect() as conn:
            version = (await conn.execute(text("SELECT version()"))).scalar_one()
            has_vector = (
                await conn.execute(
                    text("SELECT 1 FROM pg_extension WHERE extname = 'vector'")
                )
            ).scalar_one_or_none()

        print(f"connected: {version}")
        print(f"pgvector: {'enabled' if has_vector else 'MISSING'}")
        return 0 if has_vector else 1
    except Exception as exc:
        print(f"connection failed: {exc}")
        return 1
    finally:
        await container.dispose()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
