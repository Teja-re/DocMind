"""Seed a demo user and sample document directly into the configured database."""

import asyncio
import hashlib
from pathlib import Path
from uuid import uuid4

from app.core.config import get_settings
from app.core.security import hash_password
from app.db.models.document import Document
from app.db.models.user import User
from app.db.session import worker_session_scope
from app.services.embeddings.base import get_embedding_provider
from app.services.ingestion.pipeline import run_ingestion_pipeline
from app.services.storage.base import get_storage_backend
from sqlalchemy import select

DEMO_EMAIL = "demo@example.com"
DEMO_PASSWORD = "demo-password-123"


async def main() -> None:
    settings = get_settings()
    storage = get_storage_backend(settings)
    embedder = get_embedding_provider(settings)

    sample_path = Path("tests/fixtures/sample.txt")
    raw_bytes = await asyncio.to_thread(sample_path.read_bytes)
    content_hash = hashlib.sha256(raw_bytes).hexdigest()

    async with worker_session_scope(settings.database_url) as db:
        user = await db.scalar(select(User).where(User.email == DEMO_EMAIL))
        if user is None:
            user = User(email=DEMO_EMAIL, password_hash=hash_password(DEMO_PASSWORD))
            db.add(user)
            await db.commit()
            await db.refresh(user)

        existing_doc = await db.scalar(
            select(Document).where(
                Document.user_id == user.id,
                Document.content_hash == content_hash,
            )
        )
        if existing_doc is None:
            doc_id = uuid4()
            storage_key = f"{user.id}/{doc_id}/{uuid4()}.txt"
            await storage.put(storage_key, raw_bytes, content_type="text/plain")
            doc = Document(
                id=doc_id,
                user_id=user.id,
                filename="sample.txt",
                content_type="text/plain",
                size_bytes=len(raw_bytes),
                storage_key=storage_key,
                status="queued",
                chunk_count=0,
                content_hash=content_hash,
            )
            db.add(doc)
            await db.commit()
            await run_ingestion_pipeline(
                db,
                document_id=doc.id,
                storage=storage,
                embedder=embedder,
                settings=settings,
            )
            await db.refresh(doc)
            print(f"Seeded user={DEMO_EMAIL} document_id={doc.id} status={doc.status}")
        else:
            print(f"Demo document already exists: document_id={existing_doc.id}")


if __name__ == "__main__":
    asyncio.run(main())
