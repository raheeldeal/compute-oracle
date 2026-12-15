from datetime import datetime, timezone

from oracle import index


def obs(ts, venue, kind, price, gpu="h100"):
    return {"ts": ts, "gpu": gpu, "venue": venue, "kind": kind, "price": price, "source_date": None}


NOW = datetime(2026, 12, 15, 12, tzinfo=timezone.utc)


def test_median_of_fresh_venues_and_floor():
    o = [obs("2026-12-15T10:00:00Z", "vast", "index", 3.3), obs("2026-12-15T10:00:00Z", "vast", "floor", 2.1),
         obs("2026-12-15T10:00:00Z", "runpod_secure", "index", 4.4),
         obs("2026-12-15T10:00:00Z", "spheron", "index", 2.85), obs("2026-12-15T10:00:00Z", "spheron", "floor", 1.3),
         obs("2026-12-10T10:00:00Z", "runpod_community", "index", 1.0)]  # stale: excluded
    c = index.current(o, "h100", NOW)
    assert c["index"] == 3.3 and c["floor"] == 1.3 and len(c["venues"]) == 3


def test_needs_two_venues():
    c = index.current([obs("2026-12-15T10:00:00Z", "vast", "index", 3.3)], "h100", NOW)
    assert c["index"] is None


def test_latest_observation_wins_and_daily_median():
    o = [obs("2026-12-15T01:00:00Z", "vast", "index", 3.0), obs("2026-12-15T09:00:00Z", "vast", "index", 3.4),
         obs("2026-12-15T09:00:00Z", "spheron", "index", 2.8)]
    assert index.current(o, "h100", NOW)["index"] == 3.1
    d = index.daily(o, "h100")
    assert d[0]["index"] == round((3.2 + 2.8) / 2, 3)


def test_spheron_parse():
    from oracle.sources import spheron
    html = '<script id="__NEXT_DATA__" type="application/json">{"props":{"pageProps":{"onDemandPrice":"$2.85/hr","spotPrice":"$1.30/hr","offerCount":86,"lastModified":"2026-12-12"}}}</script>'
    assert spheron.parse(html) == {"on_demand": 2.85, "spot": 1.3, "offers": 86, "source_date": "2026-12-12"}
