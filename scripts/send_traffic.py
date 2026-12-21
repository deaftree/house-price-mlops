"""Kirim request acak ke API supaya grafik Prometheus/Grafana terisi (untuk demo/video).

    python scripts/send_traffic.py            # 60 request
    python scripts/send_traffic.py --n 200 --url http://127.0.0.1:8000
"""
import argparse
import json
import random
import time
import urllib.error
import urllib.request

NEIGHBORHOODS = ["CollgCr", "OldTown", "NAmes", "Edwards", "Somerst", "NridgHt"]


def post(url, payload):
    req = urllib.request.Request(url, json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--delay", type=float, default=0.2)
    args = ap.parse_args()
    counts = {}
    for _ in range(args.n):
        payload = {"LotArea": random.randint(3000, 20000), "OverallQual": random.randint(2, 10),
                   "GrLivArea": random.randint(600, 3500), "YearBuilt": random.randint(1920, 2008),
                   "Neighborhood": random.choice(NEIGHBORHOODS), "GarageCars": random.randint(0, 3)}
        if random.random() < 0.1:          # ~10% request sengaja salah -> muncul status 422
            payload["OverallQual"] = 99
        code = post(f"{args.url}/predict", payload)
        counts[code] = counts.get(code, 0) + 1
        time.sleep(args.delay)
    print("Selesai. Hasil per status code:", counts)


if __name__ == "__main__":
    main()
