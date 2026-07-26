import json
import requests

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    )
}
BASE_URL = "https://integration.jps.go.cr/api/App/nuevostiempos"

# -------------------------------------------------------------
# TEST A: Sorteo individual por número oficial (Sorteo #23838)
# -------------------------------------------------------------
print("\n🔍 PROBANDO: Sorteo Específico (#23838)")
try:
    res = requests.get(f"{BASE_URL}/23838", headers=HEADERS, timeout=5)
    print(f"Status Code: {res.status_code}")
    if res.status_code == 200:
        print(
            " Respuesta:",
            json.dumps(res.json(), indent=2, ensure_ascii=False)[:300],
        )
except Exception as e:
    print(f"❌ Error o Timeout: {e}")

# -------------------------------------------------------------
# TEST B: Paginación (/page)
# -------------------------------------------------------------
print("\n🔍 PROBANDO: Paginación (/page)")
try:
    res = requests.get(f"{BASE_URL}/page", headers=HEADERS, timeout=5)
    print(f"Status Code: {res.status_code}")
    if res.status_code == 200:
        data = res.json()
        print(
            f" Respuesta: Lista con {len(data) if isinstance(data, list) else 'Objeto'} elementos."
        )
except Exception as e:
    print(f"❌ Error o Timeout: {e}")

# -------------------------------------------------------------
# TEST C: Histórico por Rango de Fechas (/historical)
# -------------------------------------------------------------
print("\n🔍 PROBANDO: Histórico (/historical para 2 días)")
params = {
    "fechaInicio": "2026-07-20T00:00:00",
    "fechaFin": "2026-07-22T23:59:59",
}
try:
    res = requests.get(
        f"{BASE_URL}/historical", params=params, headers=HEADERS, timeout=5
    )
    print(f"Status Code: {res.status_code}")
    if res.status_code == 200:
        data = res.json()
        print(
            f" Respuesta: Lista con {len(data) if isinstance(data, list) else 'Objeto'} elementos."
        )
except Exception as e:
    print(f"❌ Error o Timeout: {e}")