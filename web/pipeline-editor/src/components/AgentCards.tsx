import { streamHealth } from '../api/streamHealth';
import type { ReactNode } from 'react';
import type { AgentCard, AgentLink, AgentPendingAction } from '../api/agent';
import type { AgentUiState } from './agentState';
import { remainingSeconds, safeHref } from './agentState';

// ===== 通用安全渲染辅助：只输出 React 文本节点，不拼 HTML =====

type Rec = Record<string, unknown>;

function isRecord(value: unknown): value is Rec {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function records(value: unknown): Rec[] {
  return Array.isArray(value) ? value.filter(isRecord) : [];
}

function numberValue(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

function textValue(value: unknown, maxLength = 180): string {
  if (value === null || value === undefined) return '—';
  if (typeof value === 'string') return value;
  if (typeof value === 'number') {
    return Number.isFinite(value) ? String(value) : '—';
  }
  if (typeof value === 'boolean') return value ? '是' : '否';
  try {
    const raw = JSON.stringify(value);
    if (!raw) return '—';
    return raw.length > maxLength ? `${raw.slice(0, maxLength)}…` : raw;
  } catch {
    return '—';
  }
}

function formatTime(value: unknown): string {
  const ms = numberValue(value);
  if (ms === null || ms <= 0) return '—';
  try {
    return new Date(ms).toLocaleString();
  } catch {
    return '—';
  }
}

function statusText(value: unknown): string {
  const raw = typeof value === 'string' ? value : '';
  const labels: Record<string, string> = {
    ok: '成功',
    noop: '无需操作',
    failed: '失败',
    expired: '已过期',
    cancelled: '已取消',
    pending: '待确认',
    pending_confirmation: '待确认',
  };
  return labels[raw] || raw || '—';
}

function evidenceHref(pipeline: unknown): string | null {
  if (typeof pipeline !== 'string') return null;
  const id = pipeline.trim();
  if (!id) return null;
  return safeHref(`#/alerts?pipeline=${encodeURIComponent(id)}&tab=evidence`);
}

function evidenceExpiredReasonText(value: unknown): string {
  if (value === 'range_exceeds_retention') return '查询范围超出证据保留期';
  if (value === 'files_expired') return '部分证据文件已过期';
  return typeof value === 'string' && value ? value : '证据已过期或超出保留期';
}

function toneForStatus(value: unknown): 'ok' | 'warn' | 'err' | undefined {
  const raw = typeof value === 'string' ? value : '';
  if (raw === 'ok') return 'ok';
  if (raw === 'noop' || raw === 'pending' || raw === 'pending_confirmation') return 'warn';
  if (raw === 'failed' || raw === 'expired') return 'err';
  if (raw === 'cancelled') return 'warn';
  return undefined;
}

// ===== 基础展示组件 =====

function StatGrid({
  items,
}: {
  items: Array<{ label: string; value: unknown; tone?: 'ok' | 'warn' | 'err' }>;
}) {
  return (
    <div className="agent-stats">
      {items.map((item) => (
        <div className="agent-stat" key={item.label}>
          <label>{item.label}</label>
          <b className={item.tone || ''}>{textValue(item.value)}</b>
        </div>
      ))}
    </div>
  );
}

interface Column {
  key: string;
  label: string;
  render?: (row: Rec) => ReactNode;
}

function DataTable({
  columns,
  rows,
  empty = '暂无数据',
  limit = 100,
}: {
  columns: Column[];
  rows: Rec[];
  empty?: string;
  limit?: number;
}) {
  if (rows.length === 0) return <div className="agent-note">{empty}</div>;
  const shown = rows.slice(0, limit);
  return (
    <>
      <div className="agent-table-wrap">
        <table className="agent-table">
          <thead>
            <tr>
              {columns.map((col) => (
                <th key={col.key}>{col.label}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {shown.map((row, index) => (
              <tr key={index}>
                {columns.map((col) => (
                  <td key={col.key}>
                    {col.render ? col.render(row) : textValue(row[col.key])}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {rows.length > limit && (
        <div className="agent-note">仅显示前 {limit} 行，共 {rows.length} 行</div>
      )}
    </>
  );
}

function KeyValues({
  data,
  keys,
}: {
  data: Rec;
  keys?: Array<[string, string]>;
}) {
  const entries: Array<[string, unknown]> = keys
    ? keys.map(([key, label]) => [label, data[key]])
    : Object.entries(data);
  if (entries.length === 0) return <div className="agent-note">暂无数据</div>;
  return (
    <div className="agent-kv">
      {entries.map(([label, value], index) => (
        <div className="agent-kv-row" key={`${label}-${index}`}>
          <span className="agent-kv-k">{label}</span>
          <span className="agent-kv-v">{textValue(value)}</span>
        </div>
      ))}
    </div>
  );
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="agent-section">
      <div className="agent-section-title">{title}</div>
      {children}
    </div>
  );
}

function Warnings({ value }: { value: unknown }) {
  const warnings = records(value);
  if (warnings.length === 0) return null;
  return (
    <div className="agent-warnings">
      <div className="agent-warnings-title">数据提示</div>
      <ul>
        {warnings.map((warning, index) => {
          const source = textValue(warning.source ?? warning.name ?? '');
          const message = textValue(warning.error ?? warning.message ?? '');
          return (
            <li key={index}>
              {source ? `${source}：` : ''}
              {message || '未知问题'}
            </li>
          );
        })}
      </ul>
    </div>
  );
}

function MappingTable({ value, keyLabel }: { value: unknown; keyLabel: string }) {
  const rowSource = isRecord(value) ? value : {};
  const rows = Object.entries(rowSource).map(([key, count]) => ({ key, count }));
  return (
    <DataTable
      columns={[
        { key: 'key', label: keyLabel },
        { key: 'count', label: '数量' },
      ]}
      rows={rows}
    />
  );
}

function pipeColumns(): Column[] {
  return [
    { key: 'id', label: '管线' },
    { key: 'state', label: '状态' },
    { key: 'fps', label: 'FPS' },
    { key: 'streams', label: '连接', render: row => {
      const stream = streamHealth(row.streams);
      return stream ? <span title={stream.detail}>{stream.label}</span> : '—';
    } },
    { key: 'encoder', label: '编码' },
    { key: 'last_error', label: '最近错误' },
  ];
}

// ===== 已知卡片 =====

function ResourceTable({ rows }: { rows: unknown }) {
  const resources = records(rows);
  if (!resources.length) return null;
  return <Section title="近 5 分钟资源使用率（%）">
    <DataTable rows={resources} columns={[
      { key: 'resource', label: '资源' },
      { key: 'current', label: '当前' },
      { key: 'avg', label: '均值' },
      { key: 'peak', label: '峰值' },
      { key: 'samples', label: '采样数' },
      { key: 'warning', label: '预警', render: row => row.warning === true ? '持续超限' : '—' },
    ]} />
  </Section>;
}

function SituationCard({ data }: { data: unknown }) {
  const d = isRecord(data) ? data : {};
  const health = isRecord(d.health) ? d.health : null;
  const system = isRecord(d.system) ? d.system : null;
  const pipelines = records(d.pipelines);
  const recent = records(d.recent_alerts);
  return (
    <>
      <StatGrid
        items={[
          { label: '总管线', value: d.total },
          { label: '运行', value: d.running, tone: 'ok' },
          { label: '停止', value: d.stopped },
          { label: '加载失败', value: d.load_failed, tone: 'err' },
          { label: '今日告警', value: d.alerts_today, tone: 'warn' },
        ]}
      />
      {health && (
        <Section title="服务健康">
          <KeyValues
            data={health}
            keys={[
              ['status', '状态'],
              ['mode', '模式'],
              ['hls', 'HLS'],
              ['rtmp', 'RTMP'],
            ]}
          />
        </Section>
      )}
      {system && (
        <Section title="系统负载">
          <KeyValues data={system} />
        </Section>
      )}
      <ResourceTable rows={d.resources_5min} />
      {pipelines.length > 0 && (
        <Section title="管线状态">
          <DataTable columns={pipeColumns()} rows={pipelines} limit={50} />
        </Section>
      )}
      {recent.length > 0 && (
        <Section title="最近告警">
          <DataTable
            columns={[
              { key: 'pipeline', label: '管线' },
              { key: 'ts', label: '时间', render: (row) => formatTime(row.ts) },
              { key: 'type', label: '类型' },
              { key: 'level', label: '级别' },
            ]}
            rows={recent}
            limit={10}
          />
        </Section>
      )}
      <Warnings value={d.warnings} />
    </>
  );
}

function PipelinesCard({ data }: { data: unknown }) {
  const d = isRecord(data) ? data : {};
  const pipelines = records(d.pipelines);
  return (
    <>
      <StatGrid
        items={[
          { label: '总管线', value: d.total },
          { label: '运行', value: d.running, tone: 'ok' },
          { label: '停止', value: d.stopped },
          { label: '加载失败', value: d.load_failed, tone: 'err' },
          { label: '其他', value: d.other },
        ]}
      />
      <Section title="管线列表">
        <DataTable columns={pipeColumns()} rows={pipelines} limit={100} />
      </Section>
      <Warnings value={d.warnings} />
    </>
  );
}

function PipelineDetailCard({ data }: { data: unknown }) {
  const d = isRecord(data) ? data : {};
  const sources = records(d.sources);
  const rules = records(d.rules);
  const models = records(d.models);
  const push = isRecord(d.push) ? d.push : null;
  return (
    <>
      <StatGrid
        items={[
          { label: '状态', value: d.state },
          { label: '运行', value: d.running, tone: d.running === true ? 'ok' : undefined },
          { label: '节点', value: d.node_count },
          { label: '连线', value: d.edge_count },
          { label: '规则', value: d.rule_count },
          { label: '模型', value: d.model_count },
        ]}
      />
      <KeyValues
        data={d}
        keys={[
          ['id', '管线'],
          ['play_url', '播放地址'],
          ['last_error', '最近错误'],
          ['problem_reasons', '问题原因'],
        ]}
      />
      {records(d.streams).length > 0 && (
        <Section title="流诊断">
          <DataTable columns={[
            { key: 'node_name', label: '节点' },
            { key: 'stream_state', label: '连接', render: row => streamHealth([row])?.label || '—' },
            { key: 'fps', label: 'FPS' },
            { key: 'last_packet_age_ms', label: '距上次收发 (ms)' },
            { key: 'reconnect_attempts', label: '重连次数' },
            { key: 'dropped_packets', label: '累计丢包' },
            { key: 'drop_percent', label: '累计丢包率 (%)' },
          ]} rows={records(d.streams)} />
        </Section>
      )}
      {records(d.inference).length > 0 && (
        <Section title="推理性能">
          <DataTable rows={records(d.inference)} columns={[
            { key: 'node', label: '节点' },
            { key: 'target_fps', label: '预算 FPS' },
            { key: 'actual_fps', label: '实际 FPS' },
            { key: 'skip_fps', label: '跳过 FPS' },
            { key: 'latency_ms', label: '耗时 (ms)' },
            { key: 'ingress_p95_ms', label: '入流至检测 P95 (ms)' },
          ]} />
        </Section>
      )}
      {Array.isArray(d.diagnostics) && d.diagnostics.map((hint, i) =>
        typeof hint === 'string' && <div className="agent-note" key={i}>{hint}</div>)}
      {sources.length > 0 && (
        <Section title="源">
          <DataTable
            columns={[
              { key: 'node', label: '节点' },
              { key: 'type', label: '类型' },
              { key: 'url', label: '地址' },
            ]}
            rows={sources}
            limit={20}
          />
        </Section>
      )}
      {push && (
        <Section title="推流">
          <KeyValues
            data={push}
            keys={[
              ['enabled', '启用'],
              ['output_url', '输出地址'],
            ]}
          />
        </Section>
      )}
      {rules.length > 0 && (
        <Section title="告警规则">
          <DataTable
            columns={[
              { key: 'node', label: '节点' },
              { key: 'type', label: '类型' },
              { key: 'name', label: '名称' },
            ]}
            rows={rules}
            limit={50}
          />
        </Section>
      )}
      {models.length > 0 && (
        <Section title="模型">
          <DataTable
            columns={[
              { key: 'node', label: '节点' },
              { key: 'type', label: '类型' },
              { key: 'model_path', label: '路径' },
            ]}
            rows={models}
            limit={50}
          />
        </Section>
      )}
      <Warnings value={d.warnings} />
    </>
  );
}

function SelfcheckCard({ data }: { data: unknown }) {
  const d = isRecord(data) ? data : {};
  const counts = isRecord(d.counts) ? d.counts : {};
  const checks = records(d.checks);
  return (
    <>
      <StatGrid
        items={[
          { label: '通过', value: counts.ok, tone: 'ok' },
          { label: '警告', value: counts.warn, tone: 'warn' },
          { label: '错误', value: counts.err, tone: 'err' },
          { label: '未检查', value: counts.idle },
        ]}
      />
      <Section title="自检项">
        <DataTable
          columns={[
            { key: 'label', label: '检查' },
            { key: 'level', label: '结果' },
            { key: 'detail', label: '详情' },
          ]}
          rows={checks}
          limit={100}
        />
      </Section>
      <Warnings value={d.warnings} />
    </>
  );
}

function HealthCard({ data }: { data: unknown }) {
  const d = isRecord(data) ? data : {};
  const system = isRecord(d.system) ? d.system : null;
  const encoder = isRecord(d.encoder) ? d.encoder : null;
  return (
    <>
      <StatGrid
        items={[
          { label: '状态', value: d.status, tone: d.status === 'ok' ? 'ok' : undefined },
          { label: '模式', value: d.mode },
          { label: 'HLS', value: d.hls, tone: d.hls === true ? 'ok' : 'err' },
          { label: 'RTMP', value: d.rtmp, tone: d.rtmp === true ? 'ok' : 'err' },
        ]}
      />
      {system && (
        <Section title="系统">
          <KeyValues data={system} />
        </Section>
      )}
      <ResourceTable rows={d.resources_5min} />
      {encoder && (
        <Section title="编码器">
          <KeyValues data={encoder} />
        </Section>
      )}
      <Warnings value={d.warnings} />
    </>
  );
}

function AlertsCard({ data }: { data: unknown }) {
  const d = isRecord(data) ? data : {};
  const items = records(d.items);
  return (
    <>
      <StatGrid
        items={[
          { label: '匹配', value: d.total },
          { label: '返回', value: d.returned },
          { label: '上限', value: d.limit },
        ]}
      />
      <DataTable
        columns={[
          { key: 'ts', label: '时间', render: (row) => formatTime(row.ts) },
          { key: 'pipeline', label: '管线' },
          { key: 'type', label: '类型' },
          { key: 'level', label: '级别' },
          { key: 'proc', label: '处理' },
          { key: 'description', label: '描述' },
        ]}
        rows={items}
        limit={100}
      />
      {typeof d.caveat === 'string' && d.caveat && (
        <div className="agent-note">{d.caveat}</div>
      )}
      <Warnings value={d.warnings} />
    </>
  );
}

function AlertStatsCard({ data }: { data: unknown }) {
  const d = isRecord(data) ? data : {};
  const days = records(d.by_day);
  return (
    <>
      <StatGrid
        items={[
          { label: '告警总数', value: d.total, tone: 'warn' },
          { label: '开始', value: formatTime(d.from_ms) },
          { label: '结束', value: formatTime(d.to_ms) },
        ]}
      />
      {d.truncated === true && <div className="agent-note">统计数据已截断，实际数量可能更多。</div>}
      <Section title="处理状态">
        <MappingTable value={d.by_status} keyLabel="状态" />
      </Section>
      <Section title="告警类型">
        <MappingTable value={d.by_type} keyLabel="类型" />
      </Section>
      <Section title="管线">
        <MappingTable value={d.by_pipeline} keyLabel="管线" />
      </Section>
      <Section title="按天">
        <DataTable
          columns={[
            { key: 'date', label: '日期' },
            { key: 'total', label: '数量' },
          ]}
          rows={days}
          limit={60}
        />
      </Section>
      <Warnings value={d.warnings} />
    </>
  );
}

function EvidenceCard({ data }: { data: unknown }) {
  const d = isRecord(data) ? data : {};
  const files = records(d.files);
  return (
    <>
      <StatGrid
        items={[
          { label: '返回', value: d.returned },
          { label: '保留', value: d.retained_count, tone: 'ok' },
          { label: '已过期', value: d.expired_count, tone: 'warn' },
          { label: '总数', value: d.total },
          { label: '保留小时', value: d.retention_hours },
        ]}
      />
      {typeof d.notice === 'string' && d.notice && (
        <div className="agent-note">{d.notice}</div>
      )}
      <DataTable
        columns={[
          { key: 'pipeline', label: '管线' },
          { key: 'dir', label: '目录' },
          {
            key: 'name',
            label: '文件',
            render: (row) => {
              const href = evidenceHref(row.pipeline);
              const label = textValue(row.name);
              return href ? <a className="agent-link" href={href}>{label}</a> : label;
            },
          },
        ]}
        rows={files}
        empty="没有可展示的证据文件"
        limit={100}
      />
      {d.has_more === true && <div className="agent-note">还有更多证据未展示。</div>}
      <Warnings value={d.warnings} />
    </>
  );
}

function LogsCard({ data }: { data: unknown }) {
  const d = isRecord(data) ? data : {};
  const rawLines = Array.isArray(d.lines) ? d.lines : [];
  const lines = rawLines
    .map((line) => (typeof line === 'string' ? line : textValue(line, 400)))
    .join('\n');
  return (
    <>
      <StatGrid
        items={[
          { label: '匹配', value: d.matched },
          { label: '返回', value: d.returned },
          { label: '级别', value: d.levels },
        ]}
      />
      <Section title={typeof d.file === 'string' && d.file ? `日志：${d.file}` : '日志'}>
        <pre className="agent-logs">{lines || '暂无日志行'}</pre>
      </Section>
      {d.truncated === true && <div className="agent-note">日志已截断，可缩小时间范围或增加过滤条件。</div>}
      <Warnings value={d.warnings} />
    </>
  );
}

function AlgorithmsCard({ data }: { data: unknown }) {
  const d = isRecord(data) ? data : {};
  const summary = isRecord(d.summary) ? d.summary : {};
  const models = records(d.models);
  const categories = records(d.categories);
  const backends = isRecord(d.backends) ? d.backends : null;
  return (
    <>
      <StatGrid
        items={[
          { label: '模型类别', value: summary.model_category_count },
          { label: '可用类别', value: Array.isArray(summary.available_model_categories) ? summary.available_model_categories.length : undefined, tone: 'ok' },
          { label: '缺失类别', value: Array.isArray(summary.missing_model_categories) ? summary.missing_model_categories.length : undefined, tone: 'warn' },
          { label: '规则', value: summary.rule_count },
          { label: '可用规则', value: summary.available_rule_count, tone: 'ok' },
        ]}
      />
      {d.models_endpoint_unavailable === true && (
        <div className="agent-note">
          模型目录接口不可用：算法/规则可用性未知，不能视为已受支持。
        </div>
      )}
      {d.models_endpoint_unavailable !== true && d.degraded === true && (
        <div className="agent-note">部分模型目录不可用：相关算法/规则可用性未知。</div>
      )}
      <Section title="模型类别">
        <DataTable
          columns={[
            { key: 'category', label: '类别' },
            { key: 'available', label: '可用' },
            { key: 'model_count', label: '模型数' },
          ]}
          rows={models}
          limit={20}
        />
      </Section>
      <Section title="告警场景">
        <DataTable
          columns={[
            { key: 'label', label: '分类' },
            { key: 'rule_count', label: '规则数' },
            { key: 'available', label: '可用' },
            { key: 'availability_scope', label: '判定依据' },
            {
              key: 'missing_models',
              label: '缺失模型',
              render: (row) => (Array.isArray(row.missing_models) ? row.missing_models.join('、') : '—'),
            },
          ]}
          rows={categories}
          limit={50}
        />
      </Section>
      {backends && (
        <Section title="后端能力">
          <KeyValues data={backends} />
        </Section>
      )}
      <Warnings value={d.warnings} />
    </>
  );
}

function TemplatesCard({ data }: { data: unknown }) {
  const d = isRecord(data) ? data : {};
  const templates = records(d.templates);
  return (
    <>
      <StatGrid items={[{ label: '模板数', value: d.total }]} />
      <DataTable
        columns={[
          { key: 'name', label: '名称' },
          { key: 'version', label: '版本' },
          { key: 'available', label: '可用' },
          { key: 'description', label: '描述' },
          {
            key: 'doc',
            label: '节点/连线',
            render: (row) => {
              const doc = isRecord(row.doc) ? row.doc : null;
              if (!doc) return '—';
              return `${textValue(doc.node_count)} / ${textValue(doc.edge_count)}`;
            },
          },
        ]}
        rows={templates}
        limit={100}
      />
      <Warnings value={d.warnings} />
    </>
  );
}

// ===== 报告导出（纯前端，从结构化数据生成 Markdown/CSV） =====

function csvCell(value: string): string {
  // Excel/Sheets 公式注入：首字符为 = + - @ 或制表/回车时加单引号前缀。
  const text = /^[=+\-@\t\r]/.test(value) ? `'${value}` : value;
  return `"${text.replace(/"/g, '""')}"`;
}

function mapEntries(value: unknown): Array<[string, number]> {
  if (!isRecord(value)) return [];
  const out: Array<[string, number]> = [];
  for (const [key, raw] of Object.entries(value)) {
    const n = numberValue(raw);
    if (n !== null) out.push([key, n]);
  }
  return out;
}

function markdownCell(value: unknown): string {
  return textValue(value)
    .replace(/\\/g, '\\\\')
    .replace(/\|/g, '\\|')
    .replace(/([`*_{}\[\]()#+!<>])/g, '\\$1')
    .replace(/\s+/g, ' ')
    .trim();
}

export function reportMarkdown(data: unknown): string {
  const d = isRecord(data) ? data : {};
  const lines: string[] = ['# 告警统计报告', ''];
  lines.push(`- 总计：${numberValue(d.total) ?? 0}`);
  if (typeof d.pipeline_id === 'string' && d.pipeline_id) {
    lines.push(`- 管线：${markdownCell(d.pipeline_id)}`);
  }
  if (typeof d.group_by === 'string' && d.group_by) {
    lines.push(`- 分组：${markdownCell(d.group_by)}`);
  }
  if (numberValue(d.from_ms) !== null && numberValue(d.to_ms) !== null) {
    lines.push(`- 时间范围：${formatTime(d.from_ms)} ~ ${formatTime(d.to_ms)}`);
  }
  const asOf = typeof d.as_of === 'string' && d.as_of ? d.as_of : formatTime(d.as_of_ms);
  lines.push(`- 数据截止：${markdownCell(asOf)}`);
  if (d.truncated === true) {
    lines.push('- 部分数据：统计超过 200k 条上限，实际数量可能更多');
  }
  if (d.evidence_expired === true) {
    lines.push(`- 证据已过期：${markdownCell(evidenceExpiredReasonText(d.evidence_expired_reason))}`);
  }
  const evidenceSummary = isRecord(d.evidence) ? d.evidence : null;
  if (evidenceSummary) {
    lines.push(
      `- 证据摘要：保留 ${textValue(evidenceSummary.retention_hours)} 小时，` +
        `已过期 ${textValue(evidenceSummary.expired_count)}，` +
        `缺失 ${evidenceSummary.missing === true ? '是' : '否'}，` +
        `返回 ${textValue(evidenceSummary.returned)}，` +
        `保留 ${textValue(evidenceSummary.retained_count)}，` +
        `总计 ${textValue(evidenceSummary.total)}` +
        (evidenceSummary.has_more === true ? '（还有更多未展示）' : ''),
    );
  }
  if (typeof d.evidence_note === 'string' && d.evidence_note) {
    lines.push(`- 证据说明：${markdownCell(d.evidence_note)}`);
  }

  const maps: Array<[string, string, string]> = [
    ['处理状态', 'by_status', '状态'],
    ['告警类型', 'by_type', '类型'],
    ['管线', 'by_pipeline', '管线'],
  ];
  for (const [title, key, label] of maps) {
    const entries = mapEntries(d[key]);
    if (entries.length === 0) continue;
    lines.push('', `## ${title}`, '', `| ${label} | 数量 |`, '| --- | --- |');
    for (const [entryKey, count] of entries) {
      lines.push(`| ${markdownCell(entryKey)} | ${count} |`);
    }
  }

  const days = records(d.by_day);
  if (days.length > 0) {
    lines.push('', '## 按天', '', '| 日期 | 数量 |', '| --- | --- |');
    for (const day of days) {
      lines.push(`| ${markdownCell(day.date)} | ${textValue(day.total)} |`);
    }
  }

  const evidence = records(d.top_evidence);
  if (evidence.length > 0) {
    lines.push('', '## 证据', '', '| 管线 | 目录 | 文件 |', '| --- | --- | --- |');
    for (const item of evidence) {
      lines.push(
        `| ${markdownCell(item.pipeline)} | ${markdownCell(item.dir)} | ${markdownCell(item.name)} |`,
      );
    }
  }

  const warnings = records(d.warnings);
  if (warnings.length > 0) {
    lines.push('', '## 数据提示', '');
    for (const warning of warnings) {
      lines.push(
        `- ${markdownCell(warning.source ?? warning.name ?? '')} ${markdownCell(warning.error ?? warning.message ?? '')}`.trim(),
      );
    }
  }
  return `${lines.join('\n').trim()}\n`;
}

export function reportCsv(data: unknown): string {
  const d = isRecord(data) ? data : {};
  const rows: string[][] = [['分组', '键', '值']];
  const add = (group: string, key: string, value: unknown) => {
    rows.push([group, key, textValue(value)]);
  };
  add('总计', '', numberValue(d.total) ?? 0);
  if (typeof d.pipeline_id === 'string' && d.pipeline_id) {
    add('管线过滤', '', d.pipeline_id);
  }
  if (numberValue(d.from_ms) !== null) add('时间范围', 'from_ms', numberValue(d.from_ms) ?? '');
  if (numberValue(d.to_ms) !== null) add('时间范围', 'to_ms', numberValue(d.to_ms) ?? '');
  const asOf = typeof d.as_of === 'string' && d.as_of ? d.as_of : formatTime(d.as_of_ms);
  add('数据截止', 'as_of', asOf);
  add('数据质量', 'truncated', d.truncated === true ? '是' : '否');
  if (d.truncated === true) add('数据质量', 'truncated_note', '部分数据（超过 200k 条上限）');
  add('证据', 'evidence_expired', d.evidence_expired === true ? '是' : '否');
  if (d.evidence_expired === true) {
    add('证据', 'evidence_expired_reason', evidenceExpiredReasonText(d.evidence_expired_reason));
  }
  const evidence = isRecord(d.evidence) ? d.evidence : null;
  if (evidence) {
    for (const key of [
      'retention_hours',
      'expired',
      'expired_count',
      'missing',
      'returned',
      'retained_count',
      'total',
      'has_more',
    ]) {
      if (key in evidence) add('证据摘要', key, evidence[key]);
    }
  }
  if (typeof d.evidence_note === 'string' && d.evidence_note) {
    add('证据说明', '', d.evidence_note);
  }
  const maps: Array<[string, string]> = [
    ['状态', 'by_status'],
    ['类型', 'by_type'],
    ['管线', 'by_pipeline'],
  ];
  for (const [label, key] of maps) {
    for (const [entryKey, count] of mapEntries(d[key])) add(label, entryKey, count);
  }
  for (const day of records(d.by_day)) {
    add('日期', textValue(day.date), day.total);
  }
  // UTF-8 BOM 让 Excel 正确识别中文表头/名称。
  return `\uFEFF${rows.map((row) => row.map((cell) => csvCell(String(cell))).join(',')).join('\n')}\n`;
}

function downloadText(filename: string, text: string, mime: string): void {
  const blob = new Blob([text], { type: mime });
  const href = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = href;
  anchor.download = filename;
  anchor.click();
  window.setTimeout(() => URL.revokeObjectURL(href), 1000);
}

function ReportCard({ data }: { data: unknown }) {
  const d = isRecord(data) ? data : {};
  const topEvidence = records(d.top_evidence);
  const evidence = isRecord(d.evidence) ? d.evidence : null;
  const asOf = typeof d.as_of === 'string' && d.as_of ? d.as_of : formatTime(d.as_of_ms);
  const stamp = Date.now();
  return (
    <>
      <StatGrid
        items={[
          { label: '告警总数', value: d.total, tone: 'warn' },
          { label: '开始', value: formatTime(d.from_ms) },
          { label: '结束', value: formatTime(d.to_ms) },
          { label: '数据截止', value: asOf },
          { label: '分组', value: d.group_by },
          {
            label: '部分数据',
            value: d.truncated === true ? '是' : '否',
            tone: d.truncated === true ? 'warn' : undefined,
          },
        ]}
      />
      {d.truncated === true && (
        <div className="agent-note">部分数据：统计超过 200k 条上限，实际数量可能更多。</div>
      )}
      {d.evidence_expired === true && (
        <div className="agent-note">
          证据已过期：{evidenceExpiredReasonText(d.evidence_expired_reason)}，仅有保留期内的证据可查看。
        </div>
      )}
      {typeof d.evidence_note === 'string' && d.evidence_note && (
        <div className="agent-note">{d.evidence_note}</div>
      )}
      {evidence && (
        <Section title="证据摘要">
          <KeyValues
            data={evidence}
            keys={[
              ['retention_hours', '保留小时'],
              ['expired', '已过期'],
              ['expired_count', '过期数量'],
              ['missing', '缺失'],
              ['returned', '返回'],
              ['retained_count', '保留'],
              ['total', '总数'],
              ['has_more', '还有更多'],
            ]}
          />
        </Section>
      )}
      <div className="agent-card-actions">
        <button
          type="button"
          className="btn tiny"
          onClick={() => downloadText(`agent-report-${stamp}.md`, reportMarkdown(data), 'text/markdown;charset=utf-8')}
        >
          导出 Markdown
        </button>
        <button
          type="button"
          className="btn tiny"
          onClick={() => downloadText(`agent-report-${stamp}.csv`, reportCsv(data), 'text/csv;charset=utf-8')}
        >
          导出 CSV
        </button>
      </div>
      <Section title="处理状态">
        <MappingTable value={d.by_status} keyLabel="状态" />
      </Section>
      <Section title="告警类型">
        <MappingTable value={d.by_type} keyLabel="类型" />
      </Section>
      <Section title="管线">
        <MappingTable value={d.by_pipeline} keyLabel="管线" />
      </Section>
      <Section title="按天">
        <DataTable
          columns={[
            { key: 'date', label: '日期' },
            { key: 'total', label: '数量' },
          ]}
          rows={records(d.by_day)}
          limit={60}
        />
      </Section>
      {topEvidence.length > 0 && (
        <Section title="证据">
          <DataTable
            columns={[
              { key: 'pipeline', label: '管线' },
              { key: 'dir', label: '目录' },
              {
                key: 'name',
                label: '文件',
                render: (row) => {
                  const href = evidenceHref(row.pipeline);
                  const label = textValue(row.name);
                  return href ? <a className="agent-link" href={href}>{label}</a> : label;
                },
              },
            ]}
            rows={topEvidence}
            limit={50}
          />
        </Section>
      )}
      <Warnings value={d.warnings} />
    </>
  );
}

function ActionResultCard({ data }: { data: unknown }) {
  const d = isRecord(data) ? data : {};
  return (
    <>
      <StatGrid
        items={[
          { label: '状态', value: statusText(d.status), tone: toneForStatus(d.status) },
          { label: '目标', value: d.target },
        ]}
      />
      {typeof d.message === 'string' && d.message && (
        <div className="agent-note">{d.message}</div>
      )}
      <KeyValues
        data={d}
        keys={[
          ['tool', '操作'],
          ['action_id', '操作 id'],
          ['target', '目标'],
        ]}
      />
    </>
  );
}

// ===== 确认卡 =====

function pendingFromData(value: unknown): AgentPendingAction | null {
  if (!isRecord(value)) return null;
  const actionId = value.action_id;
  const expiresAt = numberValue(value.expires_at);
  if (typeof actionId !== 'string' || !actionId || expiresAt === null) return null;
  return {
    action_id: actionId,
    tool: typeof value.tool === 'string' ? value.tool : '',
    target: typeof value.target === 'string' ? value.target : '',
    title: typeof value.title === 'string' ? value.title : '确认操作',
    detail: typeof value.detail === 'string' ? value.detail : '',
    expires_at: expiresAt,
  };
}

function ReadonlyConfirm({ data }: { data: unknown }) {
  const pending = pendingFromData(data);
  if (!pending) return <GenericData data={data} />;
  const rawStatus = isRecord(data) ? data.status : undefined;
  return (
    <>
      <KeyValues
        data={data as Rec}
        keys={[
          ['target', '目标'],
          ['detail', '详情'],
          ['tool', '操作'],
        ]}
      />
      <div className="agent-note">
        有效期至 {formatTime(pending.expires_at)}（
        {rawStatus ? statusText(rawStatus) : '历史确认，已处理或已过期'}）
      </div>
    </>
  );
}

export function AgentConfirmCard({
  pending,
  state,
  now,
  onConfirm,
  onCancel,
}: {
  pending: AgentPendingAction;
  state: AgentUiState | null;
  now: number;
  onConfirm: () => void;
  onCancel: () => void;
}) {
  const status = state?.status || 'pending';
  const busy = state?.busy === true;
  const waiting = status === 'pending';
  const left = remainingSeconds(pending.expires_at, now);
  const active = waiting && left > 0;
  const stateLabel: Record<string, string> = {
    pending: '等待确认',
    confirmed: '已确认执行',
    cancelled: '已取消',
    expired: '已过期',
    failed: '执行失败',
  };
  return (
    <section className="agent-card agent-confirm" aria-label="确认操作">
      <div className="agent-card-title">{pending.title || '确认操作'}</div>
      <div className="agent-kv">
        <div className="agent-kv-row">
          <span className="agent-kv-k">目标</span>
          <span className="agent-kv-v">{pending.target || '—'}</span>
        </div>
        <div className="agent-kv-row">
          <span className="agent-kv-k">操作</span>
          <span className="agent-kv-v">{pending.tool || '—'}</span>
        </div>
        <div className="agent-kv-row">
          <span className="agent-kv-k">详情</span>
          <span className="agent-kv-v">{pending.detail || '—'}</span>
        </div>
      </div>
      <div className={`agent-expiry${waiting && left <= 0 ? ' expired' : ''}`}>
        {waiting
          ? `有效期至 ${formatTime(pending.expires_at)}，剩余 ${left} 秒`
          : `状态：${stateLabel[status] || status}`}
      </div>
      {state?.error && <div className="agent-error">{state.error}</div>}
      {state?.result && <div className="agent-note">{state.result}</div>}
      <div className="agent-confirm-buttons">
        <button
          type="button"
          className="btn danger sm"
          onClick={onCancel}
          disabled={!active || busy}
        >
          取消
        </button>
        <button
          type="button"
          className="btn primary sm"
          onClick={onConfirm}
          disabled={!active || busy}
        >
          {busy ? '执行中…' : '确认执行'}
        </button>
      </div>
      {!active && <div className="agent-confirm-state">该确认已结束，不能再次执行。</div>}
    </section>
  );
}

// ===== 通用兜底与卡片入口 =====

function GenericTable({ rows }: { rows: Rec[] }) {
  const keys = Array.from(new Set(rows.flatMap((row) => Object.keys(row)))).slice(0, 8);
  return (
    <DataTable
      columns={keys.map((key) => ({ key, label: key }))}
      rows={rows}
      limit={100}
    />
  );
}

function GenericData({ data }: { data: unknown }) {
  if (isRecord(data)) {
    const nested = Object.entries(data).filter(
      ([, value]) => Array.isArray(value) && records(value).length === value.length && value.length > 0,
    );
    return (
      <>
        <KeyValues data={data} />
        {nested.map(([key, value]) => (
          <Section title={key} key={key}>
            <GenericTable rows={records(value)} />
          </Section>
        ))}
      </>
    );
  }
  if (Array.isArray(data)) {
    const rows = records(data);
    if (rows.length === data.length && rows.length > 0) {
      return <GenericTable rows={rows} />;
    }
    return (
      <ul className="agent-list">
        {data.map((item, index) => (
          <li key={index}>{textValue(item)}</li>
        ))}
      </ul>
    );
  }
  return <div className="agent-note">{textValue(data)}</div>;
}

const DEFAULT_TITLES: Record<string, string> = {
  situation: '在线态势',
  pipelines: '管线列表',
  pipeline_detail: '管线详情',
  selfcheck: '自检结果',
  health: '系统健康',
  alerts: '最近告警',
  alert_stats: '告警统计',
  evidence: '证据',
  logs: '日志',
  algorithms: '算法与模型目录',
  templates: '模板库',
  report: '告警统计报告',
  confirm: '确认操作',
  action_result: '操作结果',
};

function CardBody({ card }: { card: AgentCard }) {
  switch (card.type) {
    case 'situation':
      return <SituationCard data={card.data} />;
    case 'pipelines':
      return <PipelinesCard data={card.data} />;
    case 'pipeline_detail':
      return <PipelineDetailCard data={card.data} />;
    case 'selfcheck':
      return <SelfcheckCard data={card.data} />;
    case 'health':
      return <HealthCard data={card.data} />;
    case 'alerts':
      return <AlertsCard data={card.data} />;
    case 'alert_stats':
      return <AlertStatsCard data={card.data} />;
    case 'evidence':
      return <EvidenceCard data={card.data} />;
    case 'logs':
      return <LogsCard data={card.data} />;
    case 'algorithms':
      return <AlgorithmsCard data={card.data} />;
    case 'templates':
      return <TemplatesCard data={card.data} />;
    case 'report':
      return <ReportCard data={card.data} />;
    case 'confirm':
      return <ReadonlyConfirm data={card.data} />;
    case 'action_result':
      return <ActionResultCard data={card.data} />;
    default:
      return <GenericData data={card.data} />;
  }
}

/** 卡片链接白名单：所有服务端 href 都必须经过 safeHref。 */
export function safeCardLinks(actions: AgentLink[] | undefined): AgentLink[] {
  const out: AgentLink[] = [];
  for (const action of actions || []) {
    if (!action || typeof action.label !== 'string' || !action.label) continue;
    const href = safeHref(action.href);
    if (href) out.push({ label: action.label, href });
  }
  return out;
}

function CardActions({ actions }: { actions: AgentLink[] | undefined }) {
  const links = safeCardLinks(actions);
  if (links.length === 0) return null;
  return (
    <div className="agent-card-actions">
      {links.map((link) => {
        const external = !link.href.startsWith('#');
        return (
          <a
            key={`${link.label}:${link.href}`}
            className="agent-link"
            href={link.href}
            target={external ? '_blank' : undefined}
            rel={external ? 'noopener noreferrer' : undefined}
          >
            {link.label}
          </a>
        );
      })}
    </div>
  );
}

export default function AgentCards({
  cards,
  skipActionId,
}: {
  cards: AgentCard[];
  skipActionId?: string;
}) {
  const shown = cards.filter((card) => {
    if (card.type !== 'confirm' || !skipActionId) return true;
    const pending = pendingFromData(card.data);
    return !pending || pending.action_id !== skipActionId;
  });
  if (shown.length === 0) return null;
  return (
    <div className="agent-cards">
      {shown.map((card, index) => (
        <section className="agent-card" key={`${card.type}-${index}`}>
          <div className="agent-card-title">
            {card.title || DEFAULT_TITLES[card.type] || '助手卡片'}
          </div>
          <CardBody card={card} />
          <CardActions actions={card.actions} />
        </section>
      ))}
    </div>
  );
}
