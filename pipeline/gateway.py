"""Fans Redis pub/sub (or the in-process local detector) out to WebSocket clients.

Each client gets its own bounded queue so one slow browser can't stall the rest;
when a queue is full the oldest message for that client is dropped.
"""
import asyncio
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import orjson
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles

MODE = os.getenv("MODE", "redis" if os.getenv("REDIS") else "local")
clients: set[asyncio.Queue] = set()


def broadcast(ch, payload):
    msg = orjson.dumps({"ch": ch, **payload}) if isinstance(payload, dict) else \
        b'{"ch":"%s",' % ch.encode() + payload[1:]
    for q in clients:
        if q.full():
            q.get_nowait()
        q.put_nowait(msg)


async def from_redis():
    import redis.asyncio as redis
    r = redis.from_url(os.getenv("REDIS", "redis://redis:6379"))
    ps = r.pubsub()
    await ps.subscribe("alerts", "stats")
    async for m in ps.listen():
        if m["type"] == "message":
            broadcast(m["channel"].decode(), m["data"])


def start_local(loop):
    from .detector import run_local
    emit = lambda ch, d: loop.call_soon_threadsafe(broadcast, ch, d)
    eps = int(os.getenv("EPS", 10000))
    threading.Thread(target=run_local, args=(emit, eps, float(os.getenv("DAY_SECONDS", 720))), daemon=True).start()


@asynccontextmanager
async def lifespan(app):
    if MODE == "local":
        start_local(asyncio.get_running_loop())
        task = None
    else:
        task = asyncio.create_task(from_redis())
    yield
    if task:
        task.cancel()


app = FastAPI(lifespan=lifespan)


@app.get("/healthz")
def health():
    return {"ok": True, "clients": len(clients), "mode": MODE}


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    q = asyncio.Queue(maxsize=500)
    clients.add(q)
    try:
        while True:
            await sock.send_text((await q.get()).decode())
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        clients.discard(q)


app.mount("/", StaticFiles(directory=Path(__file__).parent.parent / "web", html=True), name="web")
