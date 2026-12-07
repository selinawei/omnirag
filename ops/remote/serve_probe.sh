#!/bin/bash
# In the GPU job: exit 0 when the server on PORT answers /v1/models with our key; print the served model ids.
port=${1:-30000}
out=$(curl -s -m 5 -H "Authorization: Bearer $(cat ~/a4/serve.key)" "http://127.0.0.1:$port/v1/models") || exit 1
echo "$out" | python3 -c 'import sys,json; print(" ".join(m["id"] for m in json.load(sys.stdin)["data"]))'
