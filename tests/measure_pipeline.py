"""Measures the whole pipeline: submit -> worker -> database -> signed webhook.

Submits a burst of jobs, receives their webhooks on a local server and reports how fast the
backlog is worked off. The dispatcher must be able to reach --webhook-host, and refuses internal
addresses: start it with WEBHOOK_ALLOWED_PRIVATE_ORIGINS=http://127.0.0.1:9000.

    python tests/measure_pipeline.py --base-url http://localhost --jobs 1000
"""
import argparse
import asyncio
import hashlib
import hmac
import json
import time
import uuid

import aiohttp
from aiohttp import web

from sample_comments import COMMENTS


def sign(secret: str, body: bytes) -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


async def register(session, base_url, webhook_url):
    async with session.post(f"{base_url}/register", json={
        "organization_name": "Pipeline Test",
        "email": f"pipeline_{uuid.uuid4().hex}@example.com",
        "password": uuid.uuid4().hex,
        "webhook_url": webhook_url,
    }) as response:
        assert response.status == 201, await response.text()
        return (await response.json())["data"]


async def submit(session, base_url, credentials, number, limit):
    body = json.dumps({"text": COMMENTS[number % len(COMMENTS)]}, ensure_ascii=False).encode()
    async with limit, session.post(f"{base_url}/api/v1/submit", data=body, headers={
        "X-API-Key": credentials["api_key"],
        "X-Hub-Signature-256": sign(credentials["hmac_secret"], body),
        "Content-Type": "application/json",
    }) as response:
        assert response.status == 202, await response.text()
        return (await response.json())["data"]["job_id"]


async def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://localhost")
    parser.add_argument("--jobs", type=int, default=1000)
    parser.add_argument("--webhook-host", default="127.0.0.1", help="this machine, as the dispatcher sees it")
    parser.add_argument("--webhook-port", type=int, default=9000)
    parser.add_argument("--bind", default="127.0.0.1", help="address the webhook server listens on")
    parser.add_argument("--timeout", type=int, default=600, help="seconds to wait for all webhooks")
    args = parser.parse_args()

    received, bad_signatures, finished = {}, 0, asyncio.Event()
    credentials = {}

    async def hook(request):
        nonlocal bad_signatures
        body = await request.read()
        if request.headers.get("X-Hub-Signature-256") != sign(credentials["hmac_secret"], body):
            bad_signatures += 1
        received.setdefault(json.loads(body)["job_id"], time.monotonic())
        if len(received) >= args.jobs:
            finished.set()
        return web.Response()

    server = web.Application()
    server.router.add_post("/hook", hook)
    runner = web.AppRunner(server, access_log=None)
    await runner.setup()
    await web.TCPSite(runner, args.bind, args.webhook_port).start()

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as session:
        webhook_url = f"http://{args.webhook_host}:{args.webhook_port}/hook"
        credentials.update(await register(session, args.base_url, webhook_url))
        limit = asyncio.Semaphore(50)
        start = time.monotonic()
        job_ids = await asyncio.gather(*(
            submit(session, args.base_url, credentials, number, limit) for number in range(args.jobs)
        ))
        submitted = time.monotonic()
        try:
            await asyncio.wait_for(finished.wait(), args.timeout)
        except asyncio.TimeoutError:
            print(f"TIMED OUT after {args.timeout}s")
    await runner.cleanup()

    arrived = sorted(received.values())
    print(f"submitted           {len(job_ids)} jobs in {submitted - start:.1f}s")
    print(f"webhooks received   {len(received)} ({len(set(job_ids) - received.keys())} missing)")
    print(f"bad signatures      {bad_signatures}")
    if arrived:
        elapsed = arrived[-1] - start
        print(f"first / last after  {arrived[0] - start:.1f}s / {elapsed:.1f}s")
        print(f"throughput          {len(arrived) / elapsed:.1f} jobs/s ({len(arrived) / elapsed * 60:.0f} jobs/minute)")


if __name__ == "__main__":
    asyncio.run(main())
