import requests

r = requests.get("http://localhost:8000/questions", params={"limit": 3})
data = r.json()

for q in data:
    print(f"[{q['id']}] {q['question'][:60]}...")
