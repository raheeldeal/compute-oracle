from __future__ import annotations

import time

import requests

HEADERS = {"User-Agent": "compute-oracle/0.1", "Accept-Encoding": "gzip"}


def get_json(url: str, params: dict | None = None, tries: int = 3):
    for i in range(tries):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=30)
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError):
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))
