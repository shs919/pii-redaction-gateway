import requests, pathlib
line = [l for l in pathlib.Path(__file__).with_name(".env").read_text(encoding="utf-8-sig").splitlines() if l.startswith("ANTHROPIC_API_KEY=")]
if not line:
    print("No ANTHROPIC_API_KEY line found in .env"); raise SystemExit
key = line[0].split("=", 1)[1].strip().strip('"').strip("'")
print("Key starts with:", key[:12] + "...", " length:", len(key))
r = requests.post("https://api.anthropic.com/v1/messages", timeout=60,
    headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
    json={"model": "claude-haiku-5-5", "max_tokens": 10, "messages": [{"role": "user", "content": "Say OK"}]})
print("Status:", r.status_code)
print("Reply:", r.text[:400])
print("\nRESULT:", "KEY WORKS" if r.ok else "KEY DOES NOT WORK - send Claude a screenshot")
