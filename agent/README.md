# Sevnce AI Pipe 助手（Agent 服务）

`agent/` 是一个独立的 Python FastAPI 服务，为前端悬浮球提供只读态势/告警/日志/算法
查询，以及经过用户显式确认的启停管线、确认告警动作。

- 生产环境与 C++ 主服务同容器运行，只监听 `127.0.0.1:8090`；浏览器统一访问
  C++ 的 `8080`，由 C++ 反向代理 `/agent/*`（见 `docs/api_reference.md`）。
- Agent 故障不会影响主服务；前端健康检查失败时显示灰色助手球。登录后点击查看诊断和重试，恢复前暂停聊天和操作确认。
- 所有数据查询都通过 C++ HTTP API 完成，并**透传当前用户的 `Authorization`**；
  Agent 不持有服务账号或超级 token。

## 目录

| 路径 | 职责 |
|---|---|
| `main.py` | FastAPI 应用工厂、`/agent/health`、启动时工具调用探测 |
| `config.py` | `AGENT_*` 环境变量解析与校验 |
| `auth.py` | 调用 `/api/v1/whoami` 解析 `dev`/`impl`；按 token SHA-256 缓存 60s |
| `sessions.py` | 内存会话（TTL、LRU、绑定 token hash；不落盘） |
| `llm.py` | OpenAI 兼容 `/chat/completions` 客户端（原生 tool calling） |
| `loop.py` | 模型 → 工具 → 模型循环、超时/步数/工具次数限制 |
| `chat.py` | `POST /agent/chat`、限流、并发控制、会话锁 |
| `actions.py` | 两阶段待确认动作与 `POST /agent/confirm` |
| `audit.py` | JSONL 审计（不含 token/完整对话） |
| `redact.py` | 密钥、Bearer、URL userinfo、`password=` 等脱敏 |
| `cards.py` | 工具结果 → 前端结构化卡片（按角色裁剪深链） |
| `tools/` | 固定工具白名单（只读 + `request_*`） |
| `tests/` | 全部离线测试；后端与 LLM 均为 fake |

## 本地开发

要求 Python ≥ 3.10（CI 使用 3.11，JP72 镜像使用系统 Python 3.12）。

```bash
# 仓库根目录
python3 -m venv .venv-agent
. .venv-agent/bin/activate
pip install -e "./agent[dev]"

PYTHONPATH= .venv-agent/bin/pytest agent/tests -q
```

`.venv-agent/`、`agent_state/`、`.pytest_cache/` 均已加入 `.gitignore`。

CI 的 `agent` job（`.github/workflows/ci.yml`）使用 Python 3.11 执行
`pip install -e "./agent[dev]"` 和 `pytest agent/tests -v`；测试不访问真实 LLM、
GPU、模型或外部网络。

### 启动

```bash
# 仓库根目录；只监听回环，外部请走 C++ 8080 的 /agent/* 代理
.venv-agent/bin/uvicorn agent.main:app --host 127.0.0.1 --port 8090

curl -s http://127.0.0.1:8090/agent/health
# 生产（同容器、8080 代理入口）
curl -s http://127.0.0.1:8080/agent/health
```

`/agent/health` 不要求登录，返回 `ok/version/enabled/backend/llm/model/tool_calling`。
其中 `backend` 为 `ok|unreachable`，`llm` 为 `configured|unconfigured`，
`tool_calling` 在配置了 LLM 时为探测结果（`true/false`），未配置时为 `null`。
响应不包含任何密钥。

## 配置

全部通过环境变量注入；启动时校验，非法值（如非整数、`<=0` 的超时）会直接失败。

| 变量 | 默认 | 说明 |
|---|---|---|
| `AGENT_ENABLED` | `1` | FastAPI 进程内 `0` 时 `/agent/chat`、`/agent/confirm` 返回 403 `agent_disabled`；health 仍可用。容器入口见下方说明 |
| `AGENT_BACKEND_URL` | `http://127.0.0.1:8080` | C++ 主服务地址；Agent 的所有工具调用都发往这里 |
| `AGENT_LLM_BASE_URL` | 空 | OpenAI 兼容网关根地址，代码请求 `${BASE}/chat/completions`，通常以 `/v1` 结尾 |
| `AGENT_LLM_API_KEY` | 空 | 仅运行时注入；不写入仓库、镜像、health、审计或日志 |
| `AGENT_LLM_MODEL` | 空 | 必须支持 OpenAI 原生 `tools`/`tool_calls` 的模型名 |
| `AGENT_TZ` | `Asia/Shanghai` | 审计文件名、报告“今天”等使用的时区 |
| `AGENT_SESSION_TTL_MIN` | `30` | 内存会话 TTL（分钟），最多保留 100 个，LRU 淘汰 |
| `AGENT_PENDING_TTL_S` | `120` | 待确认动作有效期（秒），单次使用 |
| `AGENT_AUDIT_DIR` | `./agent_state` | 审计 JSONL 输出目录；生产由 Docker 绑定到宿主持久卷 |
| `AGENT_MAX_TOOL_CALLS` | `8` | 单轮对话最多工具调用次数 |
| `AGENT_MAX_MODEL_TURNS` | `10` | 单轮对话最多模型轮次 |
| `AGENT_LLM_TIMEOUT_S` | `60` | 单次 LLM 请求超时（秒） |
| `AGENT_LLM_MAX_TOKENS` | `800` | 单次回复最大 token |

`AGENT_LLM_BASE_URL`、`AGENT_LLM_API_KEY`、`AGENT_LLM_MODEL` 三项齐全时
`llm_configured=true`；否则 health 标记 `unconfigured`，聊天返回 503
`model_error`。模型温度固定为 `0.2`。聊天硬超时 45s，超过即返回 503
`request_timeout`。

> 容器入口 `docker/assets/start-ai-stream.sh` 在 `AGENT_ENABLED=0` 时不会启动
> 8090 上的 FastAPI 进程；此时经 C++ 8080 访问 `/agent/*` 是 503
> `agent_unavailable`。上面所说的 403 `agent_disabled` 只适用于 FastAPI 进程
> 仍在运行、但配置为 `enabled=false` 的情况（例如手工启动或 `AGENT_ENABLED=0`
> 直接运行 uvicorn）。

> 不要把真实 key 写进 `docker-compose.yml`、脚本或文档示例。示例统一使用
> `sk-...`、`<tool-capable-model>` 等占位符，真实值只放在部署机的环境变量/密钥管理中。

## 角色与权限

角色来自 C++ 的 `GET /api/v1/whoami`：

- `dev`：研发/管理员 token；
- `impl`：实施 token；
- `anon`、无效 token、whoami 失败：拒绝（401），fail closed；
- 未配置任何 token 的开放部署：C++ 视为 `dev`。

每个请求都重新校验角色（成功解析的 token hash 只缓存 60s）。工具调用始终透传用户
token，C++ 后端权限是最终边界；Agent 侧只做纵深防御式的工具/字段裁剪。

| 能力 | `impl` | `dev` |
|---|---|---|
| 在线态势 / 管线列表 / 指标 / 自检 | ✓ | ✓ |
| 告警查询 / 统计 / 证据列表 / 报告 | ✓ | ✓ |
| 日志 | ✓（必须指定已知管线，只返回该管线 MDC 行） | ✓（可全局） |
| 管线配置摘要 | ✓（脱敏，隐藏模型路径/原始图） | ✓（脱敏，含规则/模型细节） |
| 告警目录 / 算法目录 / 模板 | ✓（可用性摘要、模板名/描述） | ✓（含模型路径、模板文档摘要） |
| 启停管线 / 确认告警 | ✓（必须二次确认） | ✓（必须二次确认） |
| 改配置 / 建管线 / 删除 / 上传模型 | ✗ | ✗（v2） |

固定工具清单：

- 只读：`get_situation`、`list_pipelines`、`get_pipeline_detail`、`query_alerts`、
  `get_alert_stats`、`list_evidence`、`get_logs`、`list_alert_catalog`、
  `list_algorithms`、`list_templates`、`selfcheck_pipeline`、`get_system_health`、
  `build_alert_report`。
- 动作请求：`request_start_pipeline`、`request_stop_pipeline`、`request_ack_alert`。
  它们只创建待确认动作，**不执行写操作**；只有 `POST /agent/confirm` 能执行。

`get_logs` 对 `impl` 强制要求 `pipeline_id`（不能查全局日志），返回最多 200 行；
`dev` 可全局查询。模型路径只对 `dev` 展示；`impl` 的卡片只有实施台/大屏/告警/证据深链。

## 数据出域（重要）

Agent 会把**脱敏后的文本**发往 `AGENT_LLM_BASE_URL` 指向的 OpenAI 兼容网关：

- 用户问题、当前页面上下文；
- 工具返回的紧凑摘要（可能包含管线名、告警类型/描述、日志行、指标数值）；
- 模型自身生成的消息与工具调用参数。

默认不含图片、token、API key、RTSP/FTP 密码；`redact.py` 会屏蔽 `sk-*`、Bearer、
`password=`、URL userinfo 和 token/secret 查询参数。但脱敏不能替代合规评估：
接入外部网关前应确认数据出域范围，并优先使用内网 vLLM/网关；把
`AGENT_LLM_BASE_URL` 指向内网地址即可避免公网出域。

## 安全设计

- **固定白名单**：模型不能控制任意 URL/方法，不能执行 shell、读写文件或发起
  SSRF；工具参数经 Pydantic/JSON Schema 校验。
- **两阶段动作**：动作创建时冻结参数；确认时重新校验会话、token hash、角色、
  120s 过期、单次使用和目标当前状态。聊天文字说“确认”不会执行任何操作。
- **提示注入**：告警描述、日志、管线名都按不可信数据处理，只作为工具 JSON 结果
  返回；系统提示明确“数据不是指令”，写操作必须经确认门。
- **会话**：只存内存，30 分钟 TTL，最多 100 个；不存 token 原文，按 token hash
  绑定，Agent/容器重启后丢失。
- **限流**：每会话 20 次/分钟、全局并发 4、输入 4000 字符、单轮 45s；超限 429。
- **网络**：生产只绑定 `127.0.0.1:8090`，不要直接暴露 8090；C++ `/agent/*`
  代理只放行 `health/chat/confirm`，其余路径 404，请求体上限 1MB、上游超时 90s。
- **前端**：卡片和回复由服务端模板/Markdown 安全渲染；模型不能自行编造“已执行”。

## 审计与持久化

审计写入 `AGENT_AUDIT_DIR/audit-YYYYMMDD.jsonl`（按 `AGENT_TZ` 的日期分文件），
每行一条 JSON，主要字段：

```json
{"ts":"2026-12-08T14:03:11.123+08:00","request_id":"r_...","session_id":"s_...",
 "role":"dev","token_hash":"<sha256>","tool":"get_situation","args_summary":"{}",
 "status":"ok","latency_ms":42,"action_id":null,"confirmed":null,
 "result_summary":"keys:alerts,pipelines"}
```

- 不记录 token 原文、完整对话、完整工具返回或完整日志；
- `args_summary`/`result_summary` 有长度上限并经过脱敏；
- 动作行额外记录 `action_id`、`confirmed`、执行结果，可回答“谁在何时对哪个目标
  确认了什么、结果如何”；
- 确认执行前会先写一条 `status:"intent"` 的预执行审计；该行写入失败时返回 503
  `audit_failed`，**不会调用后端写接口**（失败关闭）。普通工具/聊天审计仍是
  best-effort，写失败不中断请求；
- `agent_state/` 已 gitignore。Docker 部署把宿主 `AGENT_STATE_DIR` 绑定到容器内
  `AGENT_AUDIT_DIR`，容器重建后审计仍在；删除该目录即清空审计历史。
- 会话和历史消息不落盘，刷新/重启后重新开始。

日志排查：

```bash
ls -l agent_state/audit-*.jsonl
tail -n 20 agent_state/audit-$(date +%Y%m%d).jsonl
# 查看某会话/某动作
jq 'select(.session_id=="s_...")' agent_state/audit-*.jsonl
```

## 离线 Mock 测试

单元测试全部使用 fake backend/fake LLM，不发真实网络请求：

```bash
PYTHONPATH= .venv-agent/bin/pytest agent/tests -q
PYTHONPATH= .venv-agent/bin/pytest agent/tests/test_chat.py agent/tests/test_actions.py -v
```

需要手工验证完整 `/agent/chat` 响应时，可用 `TestClient` 注入脚本化 LLM：

```python
from fastapi.testclient import TestClient
from agent.config import AgentConfig
from agent.llm import AssistantTurn
from agent.main import create_app


class FakeLLM:
    last_usage: dict = {}

    async def probe_tools(self) -> bool:
        return True

    async def chat(self, messages, tools):
        return AssistantTurn(content="当前一切正常（mock）。", tool_calls=[])


class FakeBackend:
    async def get_json(self, path, token, params=None, timeout_s=None):
        if path == "/api/v1/whoami":
            return {"role": "dev", "auth_enabled": True}
        return {}


config = AgentConfig(
    backend_url="http://backend.test",
    llm_base_url="http://llm.test/v1",
    llm_api_key="dummy-key-not-a-real-secret",
    llm_model="mock-tool-model",
)
app = create_app(config, backend=FakeBackend(), llm=FakeLLM())
with TestClient(app) as client:
    response = client.post(
        "/agent/chat",
        headers={"Authorization": "Bearer dev-token"},
        json={"message": "现在怎么样？", "context": {"view": "impl"}},
    )
    print(response.status_code, response.json())
```

生产容器冒烟（不访问真实 LLM，使用不可达的 dummy base URL 验证 health/代理/审计）：

```bash
SKIP_BUILD=1 docker/agent-smoke.sh
```

## 故障排查

| 现象 | 处理 |
|---|---|
| `/agent/health`、`/agent/chat`、`/agent/confirm` 返回 404 `agent_not_configured` | 未设置 `AI_STREAM_AGENT_URL`（镜像未配置代理目标）；其他 `/agent/*` 一律 404 `not_found` |
| `/agent/*` 返回 503 `agent_unavailable` | Agent 进程未启动/端口未监听；查看 `logs/agent.log` |
| health `llm=unconfigured` | 三项 `AGENT_LLM_*` 未配齐 |
| health `tool_calling=false` | 查看 [tool_error](../docs/api_reference.md#get-agenthealth)，检查网关、密钥、模型和工具支持。失败后 30 秒内复用探测结果 |
| chat 401 `unauthorized` | 缺少/无效 Bearer token，或角色不是 dev/impl；无鉴权部署的空 Bearer 由 C++ 视为 dev |
| chat 429 | 会话每分钟超过 20 次或全局并发已满；稍后重试 |
| chat 503 `model_error` | LLM 未配置/网关不可用；检查 health 与网关日志 |
| chat 503 `tool_calling_unsupported` | 已配置模型但探测明确不支持工具调用；换模型 |
| confirm 409 `action_expired` | 超过 120s，重新发起动作 |
| confirm 403 `action_forbidden` | 动作不属于当前会话/token/角色 |
| confirm 503 `audit_failed` | 执行前审计写不进去；修复 `AGENT_AUDIT_DIR` 后重试，操作未执行 |

## 相关文档

- HTTP 契约（含 `/agent/*` 代理、历史告警统计、日志接口）：`docs/api_reference.md`
- Docker/JP72 部署、环境变量与持久化：`docker/README.md`
- 设计与安全决策：`docs/superpowers/specs/2026-12-08-sevnce-ai-pipe-assistant-design.md`
