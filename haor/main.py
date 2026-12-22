import traceback
from datetime import date, datetime, timedelta, timezone
from statistics import mean, median
from pathlib import Path
import requests
from fastapi import Body, FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles

app = FastAPI()
FLOOD_URL = "https://flood-api.open-meteo.com/v1/flood"
BD_TZ = timezone(timedelta(hours=6))
_FLOOD_CACHE = {}


def get(url, **params):
    try:
        r = requests.get(url, params=params, timeout=60)
        r.raise_for_status()
    except requests.RequestException as e:
        raise HTTPException(502, f"{url} -> {e}")
    return r.json()


@app.get("/api/geocode")
def geocode(q: str, lang: str = "bn"):
    query = q.strip()
    if len(query) < 2:
        return []

    results = []
    seen = set()

    def add_result(name, lat, lon):
        key = (round(float(lat), 4), round(float(lon), 4))
        if key not in seen:
            seen.add(key)
            results.append({"name": name, "lat": float(lat), "lon": float(lon)})

    # 1. ArcGIS World Geocoder (fuzzy POI & building search in Bangladesh)
    try:
        r_arc = requests.get(
            "https://geocode.arcgis.com/arcgis/rest/services/World/GeocodeServer/findAddressCandidates",
            params={
                "SingleLine": query,
                "countryCode": "BGD",
                "maxLocations": 6,
                "f": "json",
            },
            timeout=8,
        )
        if r_arc.ok:
            for c in r_arc.json().get("candidates", []):
                loc = c.get("location", {})
                if "y" in loc and "x" in loc:
                    add_result(c["address"], loc["y"], loc["x"])
    except Exception:
        pass

    # 2. Photon Geocoder (fuzzy OpenStreetMap search centered on Bangladesh)
    try:
        r_ph = requests.get(
            "https://photon.komoot.io/api/",
            params={
                "q": query,
                "lat": 23.81,
                "lon": 90.41,
                "limit": 6,
            },
            headers={"User-Agent": "HaorCast-FloodMonitor/1.0"},
            timeout=8,
        )
        if r_ph.ok:
            for feat in r_ph.json().get("features", []):
                props = feat.get("properties", {})
                if props.get("countrycode") != "BD":
                    continue
                coords = feat.get("geometry", {}).get("coordinates", [])
                if len(coords) == 2:
                    parts = [
                        props.get("name"),
                        props.get("street"),
                        props.get("district") or props.get("city") or props.get("county"),
                        props.get("state"),
                    ]
                    full_name = ", ".join(dict.fromkeys(p for p in parts if p))
                    if full_name:
                        add_result(full_name, coords[1], coords[0])
    except Exception:
        pass

    # 3. OpenStreetMap Nominatim (with spelling normalization fallback)
    for variant in dict.fromkeys([query, query.replace("barishal", "barisal").replace("Barishal", "Barisal")]):
        if len(results) >= 8:
            break
        try:
            r_nom = requests.get(
                "https://nominatim.openstreetmap.org/search",
                params={
                    "format": "json",
                    "q": variant,
                    "countrycodes": "bd",
                    "limit": 5,
                    "accept-language": lang,
                },
                headers={"User-Agent": "HaorCast-FloodMonitor/1.0 (contact@haorcast.local)"},
                timeout=8,
            )
            if r_nom.ok:
                for item in r_nom.json():
                    add_result(item["display_name"], item["lat"], item["lon"])
        except Exception:
            pass

    return results[:10]


@app.get("/api/weather")
def weather(lat: float, lon: float):
    return get("https://api.open-meteo.com/v1/forecast",
               latitude=lat, longitude=lon, timezone="auto", forecast_days=8,
               current="temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code,is_day",
               hourly="temperature_2m,precipitation_probability,wind_speed_10m",
               daily="weather_code,temperature_2m_max,temperature_2m_min")


def years_back(d, k):
    try:
        return d.replace(year=d.year - k)
    except ValueError:  # 29 February
        return d.replace(year=d.year - k, day=28)


def window(series, first, last):
    days = (last - first).days + 1
    values = [series.get(first + timedelta(days=i)) for i in range(days)]
    return [v for v in values if v is not None]


def analyse(
    series,
    start,
    end,
    today,
    pnet_flood_pct: float = 0.0,
    humidity: float = 75.0,
    temp: float = 26.0,
    wind_speed: float = 8.0,
):
    yearly = {}
    for d, q in series.items():
        if d.year < today.year:
            yearly[d.year] = max(q, yearly.get(d.year, 0))
    period = window(series, start, end)
    if not yearly or not period:
        return None
    threshold = median(yearly.values())
    if threshold <= 0:
        return None

    past = []
    for k in range(1, end.year - 1995):
        s, e = years_back(start, k), years_back(end, k)
        before = window(series, s, e)
        after = window(series, e + timedelta(days=1), e + timedelta(days=30))
        if s.year >= 1996 and e + timedelta(days=30) < today and before and after:
            past.append((abs(mean(before) - mean(period)), max(after) >= threshold))
    similar = sorted(past)[:10]
    if not similar:
        return None

    river_peak_pct = round(max(period) / threshold * 100)
    river_crossed = max(period) >= threshold

    # 1. Satellite flood threshold: ONLY PNet++ (triggers when >= 1.5%)
    sat_crossed = pnet_flood_pct >= 1.5
    period_flood = river_crossed or sat_crossed

    # 2. Historical river discharge probability
    base_chance = round(100 * sum(hit for _, hit in similar) / len(similar))

    # 3. Satellite contribution: 100% PNet++
    sat_score = pnet_flood_pct * 4.5

    # 4. Weather contribution (Humidity, Wind Speed, Temperature)
    weather_score = 0.0
    if humidity >= 70:
        weather_score += (humidity - 65) * 0.45
    if wind_speed >= 10:
        weather_score += (wind_speed - 8) * 0.45
    if temp <= 29 and humidity >= 75:
        weather_score += 4.0

    # 5. River proximity boost (when river peak is near or above 75%)
    river_proximity = max(0.0, (river_peak_pct - 75) * 0.4)

    # Combine all parameters into final 30-day flood chance (%)
    raw_chance = max(base_chance, sat_score) + weather_score + river_proximity
    next_chance = max(0, min(98, round(raw_chance)))

    return {
        "period_flood": period_flood,
        "river_crossed": river_crossed,
        "sat_crossed": sat_crossed,
        "period_peak_percent": river_peak_pct,
        "pnet_flood_percent": round(pnet_flood_pct, 1),
        "humidity": round(humidity, 1),
        "temp": round(temp, 1),
        "wind_speed": round(wind_speed, 1),
        "next_chance": next_chance,
        "similar_years": len(similar),
    }


@app.get("/api/flood-risk")
def flood_risk(
    lat: float,
    lon: float,
    start: date,
    end: date,
    pnet_flood_pct: float = 0.0,
    humidity: float = 75.0,
    temp: float = 26.0,
    wind_speed: float = 8.0,
):
    today = datetime.now(BD_TZ).date()
    if not date(1997, 1, 1) <= start < end <= today or (end - start).days > 365:
        raise HTTPException(400, "dates")

    cache_key = (round(lat, 2), round(lon, 2), start.isoformat(), end.isoformat())
    if cache_key in _FLOOD_CACHE:
        series = _FLOOD_CACHE[cache_key]
    else:
        raw = None
        try:
            raw = get(
                FLOOD_URL,
                latitude=lat,
                longitude=lon,
                daily="river_discharge",
                start_date="1996-01-01",
                end_date=today.isoformat(),
            )["daily"]
        except Exception as exc:
            print(f"FLOOD_URL full range failed: {exc}; retrying shorter range")
            try:
                fallback_start = (start - timedelta(days=365)).isoformat()
                raw = get(
                    FLOOD_URL,
                    latitude=lat,
                    longitude=lon,
                    daily="river_discharge",
                    start_date=fallback_start,
                    end_date=end.isoformat(),
                )["daily"]
            except Exception as exc2:
                print(f"FLOOD_URL shorter range failed: {exc2}")
                raise HTTPException(
                    429,
                    "Open-Meteo rate limit reached on server IP. Please try again in a minute.",
                )

        series = {
            date.fromisoformat(d): q
            for d, q in zip(raw["time"], raw["river_discharge"])
            if q is not None
        }
        _FLOOD_CACHE[cache_key] = series

    result = analyse(
        series,
        start,
        end,
        today,
        pnet_flood_pct=pnet_flood_pct,
        humidity=humidity,
        temp=temp,
        wind_speed=wind_speed,
    )
    if result is None:
        raise HTTPException(404, "nodata")
    return result


@app.get("/api/prepare")
def prepare(lat: float, lon: float, start: date, end: date):
    today = datetime.now(BD_TZ).date()
    if not start < end <= today:
        raise HTTPException(400, "dates")
    try:
        from . import detector
        return detector.prepare(lat, lon, start.isoformat(), end.isoformat())
    except Exception:
        traceback.print_exc()
        raise HTTPException(500, "modelerror")


@app.post("/api/finish/{job}")
def finish(job: str, body: bytes = Body(..., media_type="application/octet-stream")):
    try:
        from . import detector
        return detector.finish(job, body)
    except Exception:
        traceback.print_exc()
        raise HTTPException(500, "modelerror")


# Must remain at the very bottom
app.mount("/", StaticFiles(directory=str(Path(__file__).resolve().parent / "static"), html=True))