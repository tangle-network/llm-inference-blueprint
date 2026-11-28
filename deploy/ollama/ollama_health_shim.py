#!/usr/bin/env python3
"""L7 shim in front of Ollama: answers /health with 200 (what the Tangle
operator-lite backend probe expects) and reverse-proxies everything else,
including SSE streaming, to Ollama on 127.0.0.1:11434."""
import asyncio
from aiohttp import web, ClientSession, ClientTimeout

UPSTREAM = "http://127.0.0.1:11434"
LISTEN = ("127.0.0.1", 11435)

async def handle(request: web.Request) -> web.StreamResponse:
    if request.path == "/health":
        # Consider healthy only if Ollama itself answers.
        try:
            async with ClientSession() as s:
                async with s.get(f"{UPSTREAM}/api/version", timeout=ClientTimeout(total=3)) as r:
                    if r.status == 200:
                        return web.json_response({"status": "ok", "backend": "ollama"})
        except Exception:
            pass
        return web.json_response({"status": "unavailable"}, status=503)

    url = f"{UPSTREAM}{request.rel_url}"
    data = await request.read()
    headers = {k: v for k, v in request.headers.items()
               if k.lower() not in ("host", "content-length", "transfer-encoding")}
    timeout = ClientTimeout(total=None, sock_read=600)
    async with ClientSession(timeout=timeout) as session:
        async with session.request(request.method, url, headers=headers, data=data) as up:
            resp = web.StreamResponse(status=up.status, headers={
                k: v for k, v in up.headers.items()
                if k.lower() not in ("content-length", "transfer-encoding", "content-encoding", "connection")
            })
            await resp.prepare(request)
            async for chunk in up.content.iter_any():
                await resp.write(chunk)
            await resp.write_eof()
            return resp

app = web.Application()
app.router.add_route("*", "/{tail:.*}", handle)

if __name__ == "__main__":
    web.run_app(app, host=LISTEN[0], port=LISTEN[1], print=None)
