#!/usr/bin/env bash
# 用法和备份要求见 docker/README.md。只接管由本脚本创建的服务。
set -euo pipefail
umask 077
fail() { echo "ERROR: $*" >&2; exit 1; }
[[ $# == 1 && $1 != -* ]] || fail "用法: docker/deploy-jp72.sh IMAGE"
: "${AI_STREAM_API_TOKEN:?请设置研发令牌}" "${AI_STREAM_DATA_DIR:?请设置持久化目录}"
[[ $AI_STREAM_DATA_DIR == /* ]] || fail "持久化目录需要绝对路径"
[[ -z "${AI_STREAM_STATE_DIR:-}${AGENT_STATE_DIR:-}${AGENT_AUDIT_DIR:-}" ]] ||
    fail "托管部署统一使用 AI_STREAM_DATA_DIR，请去掉单独的状态目录设置"
name=${CONTAINER_NAME:-ai_stream}
[[ $name =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]+$ ]] || fail "容器名无效"
image=$(docker image inspect --format '{{.Id}}' "$1")
[[ $image == sha256:* ]] || fail "本地镜像无效"
mkdir -p "$AI_STREAM_DATA_DIR"
data=$(realpath "$AI_STREAM_DATA_DIR")
[[ $data != / && $data != *:* ]] || fail "持久化目录无效"
exec 9<"$data"
flock -n 9 || fail "此目录已有部署任务"

# 先锁定旧容器 ID，避免切换时按名称误操作其他容器。
containers=$(docker container ls -a --no-trunc --format '{{.Names}} {{.ID}}')
old=$(awk -v n="$name" '$1 == n {print $2}' <<<"$containers")
inspect() { docker container inspect --format "$2" "$1"; }
if [[ -n $old ]]; then
    [[ $(inspect "$old" '{{ index .Config.Labels "ai-stream.deployment" }}') == "$name" &&
       $(inspect "$old" '{{ index .Config.Labels "ai-stream.data" }}') == "$data" ]] ||
        fail "同名容器未受本脚本管理或持久化目录不一致"
    [[ $(inspect "$old" '{{.State.Running}}') == true ]] || fail "旧服务未运行，请先确认状态"
fi

suffix=$(date +%Y%m%d%H%M%S)-$$
candidate=$name.candidate-$suffix
IMAGE=$image NO_MOUNT=1 AI_STREAM_DATA_DIR=$data AGENT_STATE_DIR=$data/agent_state \
    DEPLOYMENT_NAME=$name CONTAINER_NAME=$candidate "$(dirname "$0")/run-jp72.sh"
new=$(inspect "$candidate" '{{.Id}}')
[[ -n $new ]] || fail "候选容器创建失败"

# 保留失败容器及日志。只回退容器，不回写共享目录。
rollback() {
    trap - EXIT
    echo "切换失败，检查 docker logs $new" >&2
    if [[ $(inspect "$new" '{{.State.Running}}') != false ]]; then
        docker stop -t 30 "$new" >/dev/null || fail "无法停止候选容器，请手动检查 $new 和 $old"
    fi
    if [[ $(inspect "$new" '{{.Name}}') == "/$name" ]]; then
        docker rename "$new" "$name.failed-$suffix"
    fi
    if [[ -n $old ]]; then
        if [[ $(inspect "$old" '{{.Name}}') != "/$name" ]]; then docker rename "$old" "$name"; fi
        docker start "$old"
        echo "已重新启动旧容器 $old，请检查其健康状态" >&2
    fi
    exit 1
}
trap rollback EXIT
trap 'exit 1' INT TERM HUP
if [[ -n $old ]]; then
    docker stop -t 30 "$old"
    docker rename "$old" "$name.previous-$suffix"
fi
docker rename "$new" "$name"
docker start "$new"
deadline=$((SECONDS + 90))
while (( SECONDS < deadline )); do
    case $(inspect "$new" '{{.State.Status}} {{.State.Health.Status}}') in
        'running healthy')
            docker update --restart unless-stopped "$new"
            trap - EXIT
            echo "部署完成 $name $image"
            exit 0 ;;
        'running starting') sleep 2 ;;
        *) break ;;
    esac
done
fail "服务未通过健康检查"
