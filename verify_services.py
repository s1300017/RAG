import requests
import time

SERVICES = {
    "embedding": "http://localhost:8001/docs",
    "llm": "http://localhost:8002/docs",
    "reranker": "http://localhost:8003/docs",
    "doc_parsing": "http://localhost:8004/docs",
    "docling_serve": "http://localhost:8005/docs" # Mapped to 8005:5001
}

def check_services():
    print("Checking services...")
    for name, url in SERVICES.items():
        try:
            resp = requests.get(url, timeout=5)
            if resp.status_code == 200:
                print(f"[OK] {name} is up.")
            else:
                print(f"[FAIL] {name} returned {resp.status_code}")
        except Exception as e:
            print(f"[FAIL] {name} is unreachable: {e}")

if __name__ == "__main__":
    # Wait a bit for startup if running immediately after compose up
    # time.sleep(10) 
    check_services()
