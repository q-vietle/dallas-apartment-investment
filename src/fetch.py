"""HTTP download with on-disk caching, retries and polite spacing."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import requests

from .config import RAW

UA = {"User-Agent": "apartment-market-research/1.0 (academic research script)"}
_last_call: dict[str, float] = {}

# Minimum seconds between requests to the same host. Keyless endpoints (FRED's CSV
# download, BLS API v1, Census files) throttle bursts, so calls are spaced out instead
# of requiring API keys.
HOST_SPACING = {
    "fred.stlouisfed.org": 8.0,
    "api.bls.gov": 2.0,
    "www2.census.gov": 0.3,
    "www.census.gov": 1.0,
    "home.treasury.gov": 0.5,
}


def _space(host: str, min_interval: float = 0.0) -> None:
    gap = max(min_interval, HOST_SPACING.get(host, 0.0))
    wait = gap - (time.time() - _last_call.get(host, 0.0))
    if wait > 0:
        time.sleep(wait)


def _cache_path(url: str, suffix: str, name: str | None) -> Path:
    if name:
        return RAW / name
    h = hashlib.sha1(url.encode()).hexdigest()[:16]
    return RAW / f"{h}{suffix}"


def get(url: str, *, name: str | None = None, suffix: str = ".bin", refresh: bool = False,
        min_interval: float = 0.0, retries: int = 3, timeout: int = 60,
        block_backoff: tuple[float, ...] = ()) -> Path:
    """Download `url` to data/raw (cached). Returns the local path.

    block_backoff: seconds to wait before each retry after a 403/429 (rate-limit block).
    Empty = give up at once on a block so the caller can use a fallback source.
    """
    path = _cache_path(url, suffix, name)
    if path.exists() and path.stat().st_size > 0 and not refresh:
        return path
    host = url.split("/")[2]
    err: Exception | None = None
    blocks = 0
    for attempt in range(retries):
        _space(host, min_interval)
        try:
            r = requests.get(url, headers=UA, timeout=timeout)
            _last_call[host] = time.time()
            if r.status_code == 200 and not r.content.lstrip().startswith(b"<HTML"):
                path.write_bytes(r.content)
                return path
            err = RuntimeError(f"HTTP {r.status_code} for {url}")
            if r.status_code == 404:
                break  # not published (yet)
            if r.status_code in (403, 429) or r.content.lstrip().startswith(b"<HTML"):
                if blocks >= len(block_backoff):
                    break  # still blocked: let the caller fall back
                pause = block_backoff[blocks]
                blocks += 1
                print(f"  {host} is throttling requests; waiting {pause:.0f}s before retrying")
                time.sleep(pause)
                continue
        except requests.RequestException as e:  # pragma: no cover - network
            err = e
        time.sleep(2 * (attempt + 1))
    raise err or RuntimeError(url)


def post_json(url: str, payload: dict, *, name: str, refresh: bool = False) -> dict:
    """POST a JSON payload (BLS API); cache the JSON response under `name`."""
    path = RAW / name
    if path.exists() and not refresh:
        return json.loads(path.read_text())
    host = url.split("/")[2]
    _space(host)
    r = requests.post(url, json=payload, headers=UA, timeout=120)
    _last_call[host] = time.time()
    r.raise_for_status()
    data = r.json()
    if data.get("status") != "REQUEST_SUCCEEDED":
        raise RuntimeError(f"BLS API: {data.get('status')} {data.get('message')}")
    path.write_text(json.dumps(data))
    return data
