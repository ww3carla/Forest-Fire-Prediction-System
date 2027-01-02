"""Tests for GET /weather. OpenWeather is replaced by a fake, so no key or network is needed."""
import io
import json
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlparse

import pytest
from fastapi.testclient import TestClient

from app import main

KEY = "fake-key-for-tests"
REPLY = {
    "main": {"temp": 7.68, "humidity": 66}, "wind": {"speed": 3.62}, "name": "Cluj-Napoca",
    "coord": {"lat": 46.77, "lon": 23.6}, "weather": [{"description": "clear sky", "icon": "01d"}],
}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("OPENWEATHER_API_KEY", KEY)
    return TestClient(main.app)


@pytest.fixture
def openweather(monkeypatch):
    """Call it with a reply or an exception; returns the list of requested URLs."""
    def install(result):
        urls = []

        def fake_urlopen(url, timeout):
            urls.append(url)
            if isinstance(result, Exception):
                raise result
            return io.BytesIO(result)

        monkeypatch.setattr(main, "urlopen", fake_urlopen)
        return urls
    return install


def test_returns_weather_in_the_shape_used_by_the_frontend(client, openweather):
    openweather(json.dumps(REPLY).encode())
    response = client.get("/weather", params={"city": "Cluj-Napoca"})
    assert response.status_code == 200
    assert response.json() == {
        "temp": 7.7, "wind": 3.6, "humidity": 66, "city": "Cluj-Napoca",
        "lat": 46.77, "lon": 23.6, "description": "clear sky", "icon": "01d",
    }


def test_city_is_escaped_and_cannot_change_other_parameters(client, openweather):
    urls = openweather(json.dumps(REPLY).encode())
    client.get("/weather", params={"city": " Iași&appid=other "})
    assert parse_qs(urlparse(urls[0]).query) == {
        "q": ["Iași&appid=other"], "units": ["metric"], "appid": [KEY]}


@pytest.mark.parametrize("params", [{}, {"city": ""}, {"city": "   "}, {"city": "x" * 101}])
def test_invalid_city_is_rejected_without_calling_openweather(client, openweather, params):
    urls = openweather(json.dumps(REPLY).encode())
    assert client.get("/weather", params=params).status_code == 422
    assert urls == []


def test_missing_key_returns_503(client, openweather, monkeypatch):
    urls = openweather(json.dumps(REPLY).encode())
    monkeypatch.delenv("OPENWEATHER_API_KEY")
    assert client.get("/weather", params={"city": "Cluj"}).status_code == 503
    assert urls == []


@pytest.mark.parametrize("failure, status, detail", [
    (HTTPError(f"https://x/?appid={KEY}", 404, "Not Found", {}, None), 404, "City not found"),
    (HTTPError(f"https://x/?appid={KEY}", 401, "Unauthorized", {}, None), 502, "OpenWeather rejected the API key"),
    (HTTPError(f"https://x/?appid={KEY}", 429, "Too Many Requests", {}, None), 502, "OpenWeather answered with status 429"),
    (URLError(ConnectionRefusedError()), 502, "Could not connect to OpenWeather (ConnectionRefusedError)"),
    (TimeoutError(), 502, "OpenWeather request failed (TimeoutError)"),
    (b"not json", 502, "OpenWeather request failed (JSONDecodeError)"),
    (b"{}", 502, "OpenWeather request failed (KeyError)"),
])
def test_failures_are_reported_without_leaking_the_key(client, openweather, capsys, failure, status, detail):
    openweather(failure)
    response = client.get("/weather", params={"city": "Cluj"})
    assert response.status_code == status
    assert response.json()["detail"] == detail
    assert KEY not in response.text
    assert KEY not in capsys.readouterr().out
