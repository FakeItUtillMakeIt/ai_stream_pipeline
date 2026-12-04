#!/usr/bin/env bash
# API 冒烟（依赖运行中的 8080 服务；无服务时 SKIP=77）
set -u
B=http://127.0.0.1:8080
H='Authorization: Bearer yanfa'
curl -s -m 3 -o /dev/null "$B/health" || exit 77
fail=0
chk() {
  local name=$1 want=$2 url=$3; shift 3
  local tok=$H
  if [ "${1:-}" = "-T" ]; then tok="Authorization: Bearer $2"; shift 2; fi
  local got
  got=$(curl -s -o /dev/null -w '%{http_code}' -m 5 -H "$tok" "$@" "$B$url")
  if [ "$got" != "$want" ]; then echo "FAIL $name: got $got want $want"; fail=1; else echo "ok $name"; fi
}
chk health 200 /health
chk metrics 200 /api/v1/metrics
chk models_detect 200 '/api/v1/models?category=detect'
chk models_bad 400 '/api/v1/models?category=xxx'
chk upload_impl_forbidden 403 '/api/v1/models/upload?category=detect&name=x.onnx' -T shishi -X POST --data-binary 'x'
chk upload_badname 400 '/api/v1/models/upload?category=detect&name=../evil.onnx' -X POST --data-binary 'x'
chk alerts 200 '/api/v1/alerts?limit=1'
exit $fail
