"""End-to-end WebSocket streaming chat demo against a running DocMind API."""

import asyncio
import json
import os
import sys
from pathlib import Path

import httpx
import websockets

BASE_URL = os.environ.get("DOCMIND_BASE_URL", "http://localhost:8000")
WS_BASE_URL = BASE_URL.replace("http://", "ws://").replace("https://", "wss://")
DEMO_EMAIL = os.environ.get("DOCMIND_DEMO_EMAIL", "demo@example.com")
DEMO_PASSWORD = os.environ.get("DOCMIND_DEMO_PASSWORD", "demo-password-123")


def _load_sample_payload() -> tuple[str, bytes]:
    sample_file = Path("tests/fixtures/sample.txt")
    if not sample_file.exists():
        sample_file = Path("README.md")
    return sample_file.name, sample_file.read_bytes()


async def main() -> None:
    filename, file_bytes = await asyncio.to_thread(_load_sample_payload)

    async with httpx.AsyncClient(base_url=BASE_URL, timeout=30.0) as client:
        await client.post(
            "/api/v1/auth/register",
            json={"email": DEMO_EMAIL, "password": DEMO_PASSWORD},
        )
        login_resp = await client.post(
            "/api/v1/auth/login",
            json={"email": DEMO_EMAIL, "password": DEMO_PASSWORD},
        )
        login_resp.raise_for_status()
        token = login_resp.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        upload_resp = await client.post(
            "/api/v1/documents",
            headers=headers,
            files={"file": (filename, file_bytes, "text/plain")},
        )
        if upload_resp.status_code == 409:
            doc_id = upload_resp.json()["error"]["existing_document_id"]
        else:
            upload_resp.raise_for_status()
            doc_id = upload_resp.json()["id"]

        for _ in range(30):
            status_resp = await client.get(f"/api/v1/documents/{doc_id}/status", headers=headers)
            status_resp.raise_for_status()
            doc_status = status_resp.json()["status"]
            if doc_status == "ready":
                break
            if doc_status == "failed":
                print(f"Ingestion failed: {status_resp.json()['error_message']}", file=sys.stderr)
                sys.exit(1)
            await asyncio.sleep(1)
        else:
            print("Timed out waiting for document ingestion.", file=sys.stderr)
            sys.exit(1)

    ws_url = f"{WS_BASE_URL}/api/v1/ws/documents/{doc_id}/chat?token={token}"
    async with websockets.connect(ws_url) as ws:
        await ws.send(
            json.dumps(
                {
                    "type": "question",
                    "question": "What does this document say about risks?",
                    "conversation_id": None,
                }
            )
        )
        while True:
            raw = await ws.recv()
            frame = json.loads(raw)
            frame_type = frame.get("type")
            if frame_type == "token":
                print(frame["text"], end="", flush=True)
            elif frame_type == "end":
                print("\n\nCitations:", json.dumps(frame["citations"], indent=2))
                print("Usage:", frame["usage"], "Cached:", frame["cached"])
                break
            elif frame_type == "error":
                print(f"\nError [{frame['code']}]: {frame['message']}", file=sys.stderr)
                break


if __name__ == "__main__":
    asyncio.run(main())
