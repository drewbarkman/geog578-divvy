#!/usr/bin/env python3
"""
3-minute walking walkshed analysis for CTA rail station entrances
using the Mapbox Isochrone API (generalize=0, i.e. no polygon simplification).

Usage:
    export MAPBOX_TOKEN="pk.your_token_here"
    python cta_walkshed.py cta_entrances.geojson

    # or pass the token directly
    python cta_walkshed.py cta_entrances.geojson --token pk.your_token_here

Outputs (in --outdir, default ./walkshed_output):
    walkshed_entrances.geojson   one 3-min polygon per entrance
    walkshed_stations.geojson    entrance polygons dissolved per station (needs shapely)
    walkshed_union.geojson       all walksheds dissolved into one systemwide area (needs shapely)
    cache/                       raw API responses, so re-runs don't re-request

Requirements:
    pip install requests shapely
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import requests

try:
    from shapely.geometry import mapping, shape
    from shapely.ops import unary_union
    HAVE_SHAPELY = True
except ImportError:
    HAVE_SHAPELY = False

API_URL = "https://api.mapbox.com/isochrone/v1/mapbox/walking/{lon},{lat}"
MINUTES = 3
# Isochrone API limit is 300 requests/minute; stay safely under it.
MIN_SECONDS_BETWEEN_REQUESTS = 0.25
MAX_RETRIES = 5
# Entrances with the same name + line farther apart than this are treated as
# separate stations (e.g. the two Blue Line "Harlem" stations on different branches).
STATION_CLUSTER_METERS = 800


# ---------------------------------------------------------------- helpers

def haversine_m(lon1, lat1, lon2, lat2):
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def load_entrances(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    entrances = []
    for i, feat in enumerate(data["features"]):
        geom = feat.get("geometry") or {}
        if geom.get("type") != "Point":
            print(f"  skipping feature {i}: not a Point", file=sys.stderr)
            continue
        lon, lat = geom["coordinates"][:2]
        props = dict(feat.get("properties") or {})
        props["entrance_id"] = i
        entrances.append({"lon": lon, "lat": lat, "props": props})
    return entrances


def assign_station_ids(entrances):
    """Group entrances by name + line, then split groups that are geographically
    far apart (single-linkage clustering) so distinct stations sharing a name
    are not merged."""
    groups = {}
    for e in entrances:
        key = (e["props"].get("name", ""), e["props"].get("line", ""))
        groups.setdefault(key, []).append(e)

    for (name, line), members in groups.items():
        # single-linkage clustering
        cluster_of = list(range(len(members)))

        def find(i):
            while cluster_of[i] != i:
                cluster_of[i] = cluster_of[cluster_of[i]]
                i = cluster_of[i]
            return i

        for a in range(len(members)):
            for b in range(a + 1, len(members)):
                d = haversine_m(members[a]["lon"], members[a]["lat"],
                                members[b]["lon"], members[b]["lat"])
                if d <= STATION_CLUSTER_METERS:
                    cluster_of[find(a)] = find(b)

        roots = sorted({find(i) for i in range(len(members))})
        for idx, m in enumerate(members):
            n = roots.index(find(idx))
            suffix = f" #{n + 1}" if len(roots) > 1 else ""
            m["props"]["station_id"] = f"{name} ({line}){suffix}"


def fetch_isochrone(session, lon, lat, token, cache_dir):
    cache_file = cache_dir / f"{lon:.6f}_{lat:.6f}_{MINUTES}min.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text()), True

    params = {
        "contours_minutes": MINUTES,
        "polygons": "true",
        "generalize": 0,          # no generalization / simplification
        "access_token": token,
    }
    url = API_URL.format(lon=f"{lon:.6f}", lat=f"{lat:.6f}")

    for attempt in range(1, MAX_RETRIES + 1):
        resp = session.get(url, params=params, timeout=30)
        if resp.status_code == 200:
            data = resp.json()
            cache_file.write_text(json.dumps(data))
            return data, False
        if resp.status_code == 429 or resp.status_code >= 500:
            wait = 2 ** attempt
            print(f"    HTTP {resp.status_code}, retrying in {wait}s...", file=sys.stderr)
            time.sleep(wait)
            continue
        # 401/403/422 etc. won't fix themselves
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
    raise RuntimeError(f"Gave up after {MAX_RETRIES} retries")


def write_fc(path, features):
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": features}, f)
    print(f"  wrote {path} ({len(features)} features)")


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="3-minute walkshed analysis for CTA entrances")
    ap.add_argument("geojson", help="input GeoJSON of entrance points")
    ap.add_argument("--token", default=os.environ.get("MAPBOX_TOKEN"),
                    help="Mapbox access token (default: $MAPBOX_TOKEN)")
    ap.add_argument("--outdir", default="walkshed_output")
    args = ap.parse_args()

    if not args.token:
        sys.exit("No Mapbox token. Set MAPBOX_TOKEN or pass --token.")

    outdir = Path(args.outdir)
    cache_dir = outdir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    entrances = load_entrances(args.geojson)
    assign_station_ids(entrances)
    print(f"Loaded {len(entrances)} entrances, "
          f"{len({e['props']['station_id'] for e in entrances})} stations")

    session = requests.Session()
    entrance_features = []
    failures = []
    last_call = 0.0

    for n, e in enumerate(entrances, 1):
        label = f"[{n}/{len(entrances)}] {e['props']['station_id']}"
        try:
            # throttle only real API calls, not cache hits
            wait = MIN_SECONDS_BETWEEN_REQUESTS - (time.time() - last_call)
            cached_path = cache_dir / f"{e['lon']:.6f}_{e['lat']:.6f}_{MINUTES}min.json"
            if wait > 0 and not cached_path.exists():
                time.sleep(wait)
            data, from_cache = fetch_isochrone(session, e["lon"], e["lat"], args.token, cache_dir)
            if not from_cache:
                last_call = time.time()
        except Exception as exc:
            print(f"{label}  FAILED: {exc}", file=sys.stderr)
            failures.append(e["props"]["entrance_id"])
            continue

        feats = data.get("features", [])
        if not feats:
            print(f"{label}  no polygon returned", file=sys.stderr)
            failures.append(e["props"]["entrance_id"])
            continue

        geom = feats[0]["geometry"]
        props = dict(e["props"])
        props.update({
            "minutes": MINUTES,
            "profile": "walking",
            "origin_lon": e["lon"],
            "origin_lat": e["lat"],
        })
        if HAVE_SHAPELY:
            props["area_m2_approx"] = None  # filled below with a projected area
        entrance_features.append({"type": "Feature", "properties": props, "geometry": geom})
        print(f"{label}  ok{' (cached)' if from_cache else ''}")

    print("\nWriting outputs...")
    write_fc(outdir / "walkshed_entrances.geojson", entrance_features)

    if not HAVE_SHAPELY:
        print("shapely not installed; skipping station and systemwide dissolves.")
    else:
        # Equal-area-ish projection for area figures: simple local scaling around Chicago.
        lat0 = 41.88
        kx = 111320 * math.cos(math.radians(lat0))
        ky = 110540

        def area_m2(g):
            from shapely.ops import transform
            return transform(lambda x, y, z=None: (x * kx, y * ky), g).area

        for f in entrance_features:
            f["properties"]["area_m2_approx"] = round(area_m2(shape(f["geometry"])))

        by_station = {}
        for f in entrance_features:
            by_station.setdefault(f["properties"]["station_id"], []).append(f)

        station_features = []
        for sid, feats in sorted(by_station.items()):
            merged = unary_union([shape(f["geometry"]) for f in feats])
            p0 = feats[0]["properties"]
            station_features.append({
                "type": "Feature",
                "properties": {
                    "station_id": sid,
                    "name": p0.get("name"),
                    "line": p0.get("line"),
                    "agency": p0.get("agency"),
                    "entrance_count": len(feats),
                    "minutes": MINUTES,
                    "area_m2_approx": round(area_m2(merged)),
                },
                "geometry": mapping(merged),
            })
        write_fc(outdir / "walkshed_stations.geojson", station_features)

        system = unary_union([shape(f["geometry"]) for f in entrance_features])
        write_fc(outdir / "walkshed_union.geojson", [{
            "type": "Feature",
            "properties": {
                "minutes": MINUTES,
                "entrance_count": len(entrance_features),
                "area_m2_approx": round(area_m2(system)),
            },
            "geometry": mapping(system),
        }])

    if failures:
        print(f"\n{len(failures)} entrance(s) failed: ids {failures}. "
              "Re-run the script to retry; successful ones are cached.")
    print("Done.")


if __name__ == "__main__":
    main()