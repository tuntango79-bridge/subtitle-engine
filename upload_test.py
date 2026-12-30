#!/usr/bin/env python3
"""Parallel vs serial MTProto chunk-upload test (upload-only).

Uploads the same file's 512KB parts via upload.saveBigFilePart twice:
serial (1 connection) and parallel (N connections, default 8).
NO message is sent: parts are never assembled into a message, they
expire on Telegram's side. Nothing reaches any user chat.
Quality: bytes are uploaded exactly as-is, no re-encode.
Env: TG_API_ID, TG_API_HASH, BOT_TOKEN, TEST_FILE, TEST_MB (default 60),
     CONNECTIONS (default 8).
"""
import asyncio, hashlib, os, random, sys, time

PART = 512 * 1024

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

async def upload_parts(client, path, connections):
    from telethon.network import MTProtoSender
    from telethon.tl.functions.upload import SaveBigFilePartRequest
    size = os.path.getsize(path)
    total = -(-size // PART)
    file_id = random.getrandbits(63)
    dc = await client._get_dc(client.session.dc_id)
    senders = []
    for _ in range(connections):
        s = MTProtoSender(client.session.auth_key, loggers=client._log)
        conn = client._connection(dc.ip_address, dc.port, dc.id,
                                  loggers=client._log, proxy=client._proxy)
        await s.connect(conn)
        senders.append(s)
    queue = asyncio.Queue()
    for i in range(total):
        queue.put_nowait(i)
    fd = os.open(path, os.O_RDONLY)
    done = [0]
    async def worker(s):
        while not queue.empty():
            i = queue.get_nowait()
            chunk = os.pread(fd, PART, i * PART)
            for attempt in range(6):
                try:
                    if await s.send(SaveBigFilePartRequest(
                            file_id, i, total, chunk)):
                        break
                except Exception as e:
                    wait = getattr(e, "seconds", None)
                    await asyncio.sleep(wait + 1 if wait else 2 ** attempt)
            else:
                raise RuntimeError(f"part {i} failed 6 times")
            done[0] += 1
    t0 = time.time()
    try:
        await asyncio.gather(*(worker(s) for s in senders))
    finally:
        os.close(fd)
        for s in senders:
            try:
                await s.disconnect()
            except Exception:
                pass
    wall = time.time() - t0
    assert done[0] == total, (done[0], total)
    return wall, total

async def main():
    from telethon import TelegramClient
    path = os.environ.get("TEST_FILE", "test.bin")
    mb = int(os.environ.get("TEST_MB", "60"))
    conns = int(os.environ.get("CONNECTIONS", "8"))
    if not os.path.exists(path):
        with open(path, "wb") as f:
            f.write(os.urandom(mb * 1024 * 1024))
    size = os.path.getsize(path)
    print(f"file {path} {size} bytes sha256 {sha256(path)}", flush=True)
    client = TelegramClient("upload-test", int(os.environ["TG_API_ID"]),
                            os.environ["TG_API_HASH"])
    await client.start(bot_token=os.environ["BOT_TOKEN"])
    for label, n in (("serial-1", 1), (f"parallel-{conns}", conns)):
        wall, total = await upload_parts(client, path, n)
        print(f"{label}: {total} parts, {wall:.1f}s, "
              f"{size/1048576/wall:.3f} MB/s", flush=True)
    await client.disconnect()
    print("no message sent; uploaded parts expire unused", flush=True)

if __name__ == "__main__":
    asyncio.run(main())
