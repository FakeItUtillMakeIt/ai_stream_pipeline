#!/usr/bin/env bash
# API 冒烟（依赖运行中的服务；无服务时 SKIP=77）
# 默认打 8080；可用 API_BASE 指向其他实例，例如：
#   API_BASE=http://127.0.0.1:18080 bash tests/smoke/api_smoke.sh
set -u
B=${API_BASE:-http://127.0.0.1:8080}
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
now=$(date +%s%3N); from=$((now - 86400000))
chk history_stats 200 "/api/v1/alerts/history/stats?from=$from&to=$now"
chk history_stats_bad 400 '/api/v1/alerts/history/stats?from=100&to=1'
chk history_stats_range_bad 400 '/api/v1/alerts/history/stats?from=1&to=2678400002'
chk history_stats_range_31d 200 '/api/v1/alerts/history/stats?from=1&to=2678400001'
chk logs_dev_global 200 '/api/v1/logs?limit=1'
# 实施角色只能查询已知运行时管线；动态选一个真实 pipeline，没有则跳过 200 用例。
PIPE_ID=$(curl -s -m 5 -H "$H" "$B/api/v1/pipeline/list" 2>/dev/null \
  | grep -o '"id":"[^"]*"' | head -1 | cut -d'"' -f4)
if [ -n "$PIPE_ID" ]; then
  chk logs_impl_pipeline 200 "/api/v1/logs?pipeline=$PIPE_ID&limit=1" -T shishi
else
  echo "skip logs_impl_pipeline: no runtime pipeline registered"
fi
chk logs_impl_empty_pipeline 403 '/api/v1/logs?pipeline=&limit=1' -T shishi
chk logs_impl_global 403 '/api/v1/logs?limit=1' -T shishi
chk logs_impl_reserved_info 403 '/api/v1/logs?pipeline=info&limit=5' -T shishi
chk logs_impl_reserved_http 403 '/api/v1/logs?pipeline=http&limit=5' -T shishi
exit $fail
