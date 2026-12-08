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
chk alerts 200 '/api/v1/alerts?limit=1'
now=$(date +%s%3N); from=$((now - 86400000))
chk history_stats 200 "/api/v1/alerts/history/stats?from=$from&to=$now"
chk history_stats_bad 400 '/api/v1/alerts/history/stats?from=100&to=1'
chk history_stats_range_bad 400 '/api/v1/alerts/history/stats?from=1&to=2678400002'
chk history_stats_range_31d 200 '/api/v1/alerts/history/stats?from=1&to=2678400001'
chk logs_dev_global 200 '/api/v1/logs?limit=1'
chk logs_impl_pipeline 200 '/api/v1/logs?pipeline=media_ai_demo&limit=1' -T shishi
chk logs_impl_empty_pipeline 403 '/api/v1/logs?pipeline=&limit=1' -T shishi
chk logs_impl_global 403 '/api/v1/logs?limit=1' -T shishi
exit $fail
