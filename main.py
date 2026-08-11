import asyncio
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from app.assistant import ITI_Assistant
from app.core.container import get_container
from app.rag.ingestion.pipeline import ingest_directory

KB_DIR = Path(__file__).resolve().parent / "data" / "kb_sources"


async def main() -> None:
    print("Ingesting knowledge base from", KB_DIR)
    await ingest_directory(KB_DIR)

    assistant = ITI_Assistant()
    session_id = str(uuid.uuid4())

    try:
        while True:
            try:
                question = input("\nQuestion: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting.")
                break

            if not question:
                continue

            print("Answer:", await assistant.answer(question, session_id=session_id))
    finally:
        # The loop runs until the user quits, so disposing has to happen here
        # rather than after a single question.
        await get_container().dispose()


if __name__ == "__main__":
    asyncio.run(main())
