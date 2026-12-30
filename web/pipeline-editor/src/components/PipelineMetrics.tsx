import { startPolling } from '../api/request';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ApiSettings, api, PipelineInfo } from '../api/client';
import { StateBlock, fmtTime } from './DetailShared';
import { streamHealth } from '../api/streamHealth';
import { type InferNodeStat, mapMetrics, gpuMemoryText, processCpuText, utilizationText, validMetric, validUtilization } from '../hooks/useRuntimeStats';
interface MetricRow {
  pipeline: string;
  node: string;
  stream?: ReturnType<typeof streamHealth>;
  total: number;
  dropped: number;
  fps: number;
  latencyMin: number | null;
  latencyAvg: number | null;
  latencyMax: number | null;
}

interface MetricSample {
  ts: number;
  processCpu?: number;  // 旧样本的 cpu 混用了系统与进程数据，不混入新趋势
  gpu?: number;
  gpuUtil?: number;
  mem?: number;   // 旧版本 localStorage 样本没有该字段
  active: number;
  fps: number | null;
  drops: number;
  latency: number | null;
  nodes: MetricRow[];
}

type MetricSortKey = 'node' | 'fps' | 'total' | 'dropped' | 'latency';

function numberOrNull(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

function numberValue(value: unknown): number {
  return numberOrNull(value) ?? 0;
}

function normalizeMetrics(data: any): { rows: MetricRow[]; system: any } {
  const rows: MetricRow[] = [];
  const push = (pipeline: string, n: any) => {
    const latency = n?.latency_ms || {};
    rows.push({
      pipeline: pipeline || n?.pipeline || n?.pipeline_id || '—',
      stream: streamHealth([n]),
      node: n?.node_name || n?.node || n?.name || '—',
      total: numberValue(n?.total_packets),
      dropped: numberValue(n?.dropped_packets),
      fps: numberValue(n?.fps),
      latencyMin: numberOrNull(n?.min_latency_ms ?? latency.min),
      latencyAvg: numberOrNull(n?.avg_latency_ms ?? latency.avg),
      latencyMax: numberOrNull(n?.max_latency_ms ?? latency.max),
    });
  };

  const pipelines = data?.pipelines;
  if (Array.isArray(pipelines)) {
    pipelines.forEach((n: any) => push(n?.pipeline || data?.pipeline_id || '—', n));
  } else if (pipelines && typeof pipelines === 'object') {
    Object.entries(pipelines).forEach(([pid, nodes]) => {
      if (Array.isArray(nodes)) nodes.forEach((n: any) => push(pid, n));
    });
  } else if (Array.isArray(data?.nodes)) {
    data.nodes.forEach((n: any) => push(data?.pipeline_id || '—', n));
  } else if (Array.isArray(data)) {
    data.forEach((n: any) => push(n?.pipeline || '—', n));
  }
  return { rows, system: data?.system || {} };
}

function buildMetricSample(data: any, ts: number): MetricSample {
  const { rows, system } = normalizeMetrics(data);
  const fpsRows = rows.filter((row) => row.fps > 0);
  const fps = fpsRows.length
    ? fpsRows.reduce((sum, row) => sum + row.fps, 0) / fpsRows.length
    : null;
  const drops = rows.reduce((sum, row) => sum + row.dropped, 0);
  const latency = rows.reduce((max, row) => Math.max(max, row.latencyMax ?? 0), 0) || null;
  return {
    ts,
    processCpu: system.process_cpu_percent,
    gpu: system.gpu_memory_mb,
    gpuUtil: system.gpu_util_percent,
    mem: numberValue(system.memory_mb),
    active: numberValue(system.active_pipelines),
    fps,
    drops,
    latency,
    nodes: rows,
  };
}

function metricHistoryKey(baseUrl: string): string {
  return `aiStreamMetricHistoryV1:${baseUrl || 'same-origin'}`;
}

function loadMetricHistory(baseUrl: string): MetricSample[] {
  try {
    const raw = localStorage.getItem(metricHistoryKey(baseUrl));
    const parsed = raw ? JSON.parse(raw) : [];
    if (!Array.isArray(parsed)) return [];
    return parsed.filter((sample) => sample && typeof sample.ts === 'number').slice(-720);
  } catch {
    return [];
  }
}

function metricSortValue(row: MetricRow, key: MetricSortKey): string | number {
  if (key === 'node') return row.node;
  if (key === 'fps') return row.fps;
  if (key === 'total') return row.total;
  if (key === 'dropped') return row.dropped;
  return row.latencyAvg ?? row.latencyMax ?? 0;
}

function sortMark(active: boolean, dir: number): string {
  return active ? (dir > 0 ? ' ▲' : ' ▼') : '';
}

function mbText(mb: number): string {
  return mb >= 1024 ? `${(mb / 1024).toFixed(1)} GB` : `${mb} MB`;
}

function latencyText(row: MetricRow): string {
  if (row.latencyAvg != null) return row.latencyAvg.toFixed(1);
  if (row.latencyMin != null || row.latencyMax != null) {
    const min = row.latencyMin ?? 0;
    const max = row.latencyMax ?? 0;
    if (min === 0 && max === 0) return '—';
    return `${min}~${max}`;
  }
  return '—';
}

function dropText(row: MetricRow): string {
  // total_packets 仅统计已处理的包，丢弃的包单独计数。
  const attempts = row.total + row.dropped;
  if (attempts > 0) {
    const rate = (row.dropped / attempts) * 100;
    return `${row.dropped} (${rate.toFixed(1)}%)`;
  }
  return String(row.dropped);
}


export default function PipelineMetrics({ settings, cur }: { settings: ApiSettings; cur: PipelineInfo }) {
  const sel = cur.id;
  const historyKey = JSON.stringify([settings.baseUrl, sel]);
  const [metrics, setMetrics] = useState<any>(null);
  const [metricsLoading, setMetricsLoading] = useState(false);
  const [metricsErr, setMetricsErr] = useState('');
  const [metricsUpdated, setMetricsUpdated] = useState<number | null>(null);
  const metricSeq = useRef(0);
  const [metricHistory, setMetricHistory] = useState<MetricSample[]>(() => loadMetricHistory(historyKey));
  const [metricRange, setMetricRange] = useState<5 | 15 | 60>(15);
  const [metricSort, setMetricSort] = useState<{ key: MetricSortKey; dir: 1 | -1 }>({ key: 'node', dir: 1 });
  const [metricNode, setMetricNode] = useState<{ pipeline: string; node: string } | null>(null);
  const metricHistoryRef = useRef(metricHistory);
  metricHistoryRef.current = metricHistory;

  const loadMetrics = useCallback(async () => {
    const seq = ++metricSeq.current;
    setMetricsLoading(true);
    setMetricsErr('');
    try {
      const r = await api.metrics(settings);
      if (seq !== metricSeq.current) return;
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const now = Date.now();
      const list = r.json?.pipelines?.[sel];
      const ai = mapMetrics(r.json).inferNodes.filter(n => n.pipeline === sel);
      const scoped = { ai, system: r.json?.system, pipelines: Array.isArray(list) ? { [sel]: list } : {} };
      setMetrics(scoped);
      setMetricsUpdated(now);
      setMetricHistory((prev) => [...prev, buildMetricSample(scoped, now)].slice(-720));
    } catch (e: any) {
      if (seq === metricSeq.current) setMetricsErr('指标加载失败：' + (e?.message || e));
    } finally {
      if (seq === metricSeq.current) setMetricsLoading(false);
    }
  }, [settings, sel]);

  useEffect(() => {
    return startPolling(loadMetrics, 5000);
  }, [loadMetrics]);

  useEffect(() => {
    setMetricHistory(loadMetricHistory(historyKey));
    setMetricNode(null);
  }, [historyKey]);

  useEffect(() => {
    const key = metricHistoryKey(historyKey);
    const save = () => {
      try {
        localStorage.setItem(key, JSON.stringify(metricHistoryRef.current.slice(-720)));
      } catch {
        // 超出 localStorage 限制时忽略；页面内趋势仍可用
      }
    };
    const timer = window.setInterval(save, 15000);
    window.addEventListener('beforeunload', save);
    return () => {
      window.clearInterval(timer);
      window.removeEventListener('beforeunload', save);
      save();
    };
  }, [historyKey]);

  const { rows: metricRows, system } = useMemo(() => normalizeMetrics(metrics), [metrics]);
  const metricGroups = useMemo(() => {
    const map = new Map<string, MetricRow[]>();
    for (const row of metricRows) {
      if (!map.has(row.pipeline)) map.set(row.pipeline, []);
      map.get(row.pipeline)!.push(row);
    }
    return [...map.entries()].sort(([a], [b]) => {
      const selectedDelta = (a === sel ? -1 : 0) - (b === sel ? -1 : 0);
      return selectedDelta || a.localeCompare(b);
    });
  }, [metricRows, sel]);

  const totalDrops = metricRows.reduce((sum, row) => sum + row.dropped, 0);
  const fpsRows = metricRows.filter((row) => row.fps > 0);
  const avgFps = fpsRows.length
    ? fpsRows.reduce((sum, row) => sum + row.fps, 0) / fpsRows.length
    : null;
  const trendSamples = useMemo(() => {
    const cutoff = Date.now() - metricRange * 60_000;
    return metricHistory.filter((sample) => sample.ts >= cutoff);
  }, [metricHistory, metricRange]);
  const lastTrend = trendSamples[trendSamples.length - 1];

  const toggleMetricSort = (key: MetricSortKey) => {
    setMetricSort((current) => current.key === key
      ? { key, dir: current.dir === 1 ? -1 : 1 }
      : { key, dir: key === 'node' ? 1 : -1 });
  };


  return (
    <div className="pv-body">
      <div className="pv-pane" id="pv-panel" role="tabpanel">
        <div className="pv-panel-head">
          <div>
            <h3>运行指标</h3>
            <span className="pv-sub">仅在本页打开时每 5 秒采样 · 最后更新 {fmtTime(metricsUpdated)}</span>
          </div>
          <button className="btn tiny" onClick={loadMetrics} disabled={metricsLoading}>
            {metricsLoading ? '刷新中…' : '刷新'}
          </button>
        </div>

        {metricsErr && metrics && <div className="pv-panel-err">{metricsErr}</div>}

        {metricsErr && !metrics ? (
          <StateBlock
            title="指标加载失败"
            desc={metricsErr}
            icon="!"
            action={<button className="btn sm" onClick={loadMetrics}>重试</button>}
          />
        ) : !metrics && (metricsLoading || metricsUpdated === null) ? (
          <MetricsSkeleton />
        ) : (
          <>
            <div className="pv-kpis">
              <Kpi label="活跃管道" value={`${system.active_pipelines ?? '—'}${system.total_pipelines != null ? ` / ${system.total_pipelines}` : ''}`} sub="active / total" />
              <Kpi label="节点数" value={String(metricRows.length)} sub="有指标上报的节点" />
              <Kpi label="总丢帧" value={String(totalDrops)} sub="累计 dropped_packets" tone={totalDrops > 0 ? 'warn' : 'ok'} />
              <Kpi label="平均 FPS" value={avgFps != null ? avgFps.toFixed(1) : '—'} sub="仅统计 FPS > 0 的节点" />
              <Kpi label="进程 CPU" value={processCpuText(system.process_cpu_percent)} sub={`系统 CPU ${utilizationText(system.cpu_percent)}`} />
              <Kpi label="GPU 利用率" value={utilizationText(system.gpu_util_percent)} sub="设备利用率" />
              <Kpi label="显存占用" value={gpuMemoryText(system.gpu_memory_mb)} sub="进程 NvMap 或 CUDA 设备总占用" />
              <Kpi label="内存占用" value={system.memory_mb != null ? mbText(system.memory_mb) : '—'} sub="system.memory_mb · 进程 RSS" />
            </div>

            {metrics?.ai?.map((n: InferNodeStat) => (
              <section key={n.node} className="pv-inference">
                <h3>推理性能 · {n.node}</h3>
                <div className="pv-kpis">
                  <Kpi label="调度预算" value={n.targetFps > 0 ? n.targetFps.toFixed(1) + ' FPS' : '不限速'} sub="实际速率受输入帧率限制" />
                  <Kpi label="已完成" value={n.actualFps.toFixed(1) + ' FPS'} sub={n.admittedFps == null ? '调度节点' : `放行 ${n.admittedFps.toFixed(1)} FPS`} />
                  <Kpi label="入流至检测 P95" value={n.ingressP95 != null ? n.ingressP95.toFixed(1) + ' ms' : '—'} sub="最近最多 128 帧，含排队" />
                  <Kpi label="推理失败" value={String(n.failedCount ?? '—')} sub={`调度跳过 ${n.skipFps.toFixed(1)} FPS`} tone={n.failedCount ? 'warn' : undefined} />
                </div>
              </section>
            ))}
            <div className="pv-trend-head">
              <div>
                <h3>趋势</h3>
                <span className="pv-sub">最近 {metricRange} 分钟 · 每 5 秒采样</span>
              </div>
              <div className="pv-range">
                {[5, 15, 60].map((minutes) => (
                  <button
                    key={minutes}
                    className={'pv-range-btn' + (metricRange === minutes ? ' on' : '')}
                    onClick={() => setMetricRange(minutes as 5 | 15 | 60)}
                  >
                    {minutes} 分钟
                  </button>
                ))}
              </div>
            </div>
            <div className="pv-trends">
              <TrendCard
                title="进程 CPU"
                value={processCpuText(lastTrend?.processCpu)}
                values={trendSamples.map((sample) => sample.processCpu).filter(validMetric)}
                color="var(--warn)"
              />
              <TrendCard
                title="GPU 利用率"
                value={utilizationText(lastTrend?.gpuUtil)}
                values={trendSamples.map((sample) => sample.gpuUtil).filter(validUtilization)}
                color="var(--ok)"
              />
              <TrendCard
                title="显存占用"
                value={gpuMemoryText(lastTrend?.gpu)}
                values={trendSamples.map((sample) => sample.gpu).filter(validMetric)}
                color="var(--primary)"
              />
              <TrendCard
                title="内存占用 (MEM)"
                value={lastTrend?.mem != null ? mbText(lastTrend.mem) : '—'}
                values={trendSamples
                  .map((sample) => sample.mem)
                  .filter((value): value is number => typeof value === 'number')}
                color="var(--info)"
              />
              <TrendCard
                title="平均 FPS"
                value={lastTrend?.fps != null ? lastTrend.fps.toFixed(1) : '—'}
                values={trendSamples.map((sample) => sample.fps ?? 0)}
                color="var(--node-run)"
              />
              <TrendCard
                title="总丢帧"
                value={lastTrend ? String(lastTrend.drops) : '—'}
                values={trendSamples.map((sample) => sample.drops)}
                color="var(--danger)"
              />
            </div>

            {metricGroups.length === 0 ? (
              <StateBlock
                title="暂无指标"
                desc="管道未运行或指标尚未上报。启动管道后，这里会自动出现节点吞吐、丢帧和延迟。"
                icon="▤"
                action={<button className="btn sm" onClick={loadMetrics}>重新加载</button>}
              />
            ) : (
              <div className="pv-metric-groups">
                {metricGroups.map(([pid, items]) => {
                  const pipeline = cur;
                  const known = !!pipeline;
                  const drops = items.reduce((sum, row) => sum + row.dropped, 0);
                  const sortedItems = [...items].sort((a, b) => {
                    const av = metricSortValue(a, metricSort.key);
                    const bv = metricSortValue(b, metricSort.key);
                    if (typeof av === 'string' || typeof bv === 'string') {
                      return String(av).localeCompare(String(bv)) * metricSort.dir;
                    }
                    return (av - bv) * metricSort.dir;
                  });
                  return (
                    <section className={'pv-metric-group' + (pid === sel ? ' selected' : '')} key={pid}>
                      <div className="pv-metric-head">
                        <div className="pv-metric-title">
                          <span className={'pv-status-dot ' + (pipeline?.running ? 'running' : 'stopped')} />
                          <strong>{pid}</strong>
                          <span className={'pv-state-badge ' + (pipeline?.running ? 'running' : 'stopped')}>
                            {known ? (pipeline?.running ? '运行中' : '已停止') : '未知'}
                          </span>
                        </div>
                        <span className="pv-metric-sub">{items.length} 节点 · 丢帧 {drops}</span>
                      </div>
                      <div className="pv-table-wrap">
                        <table className="pv-table" aria-label={`${pid} 节点指标`}>
                          <thead>
                            <tr>
                              <th className="sortable" onClick={() => toggleMetricSort('node')}>节点{sortMark(metricSort.key === 'node', metricSort.dir)}</th>
                              <th className="sortable" onClick={() => toggleMetricSort('fps')}>FPS{sortMark(metricSort.key === 'fps', metricSort.dir)}</th>
                              <th className="sortable" onClick={() => toggleMetricSort('total')}>包数{sortMark(metricSort.key === 'total', metricSort.dir)}</th>
                              <th className="sortable" onClick={() => toggleMetricSort('dropped')}>丢帧{sortMark(metricSort.key === 'dropped', metricSort.dir)}</th>
                              <th className="sortable" onClick={() => toggleMetricSort('latency')}>延迟(ms){sortMark(metricSort.key === 'latency', metricSort.dir)}</th>
                            </tr>
                          </thead>
                          <tbody>
                            {sortedItems.map((row, index) => (
                              <tr
                                key={`${row.pipeline}-${row.node}-${index}`}
                                className="pv-row-click"
                                tabIndex={0}
                                onClick={() => setMetricNode({ pipeline: row.pipeline, node: row.node })}
                                onKeyDown={(e) => {
                                  if (e.key === 'Enter' || e.key === ' ') {
                                    e.preventDefault();
                                    setMetricNode({ pipeline: row.pipeline, node: row.node });
                                  }
                                }}
                              >
                                <td className="pv-node-name">{row.node}
                                  {row.stream && <small title={row.stream.detail} style={{ color: row.stream.ok ? 'var(--ok)' : 'var(--warn)' }}> · {row.stream.label}</small>}
                                </td>
                                <td>{row.fps.toFixed(1)}</td>
                                <td>{row.total}</td>
                                <td className={row.dropped > 0 ? 'bad' : ''}>{dropText(row)}</td>
                                <td>{latencyText(row)}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </section>
                  );
                })}
              </div>
            )}

            <details className="pv-raw">
              <summary>本管道指标 JSON</summary>
              <pre className="pv-json">{JSON.stringify(metrics, null, 2)}</pre>
            </details>
          </>
        )}
      </div>
      {metricNode && (
        <MetricNodeDrawer
          pipeline={metricNode.pipeline}
          node={metricNode.node}
          current={metricRows.find((row) => row.pipeline === metricNode.pipeline && row.node === metricNode.node) || null}
          history={metricHistory}
          onClose={() => setMetricNode(null)}
        />
      )}
    </div>
  );
}

function Kpi({ label, value, sub, tone }: {
  label: string; value: string; sub?: string; tone?: 'ok' | 'warn';
}) {
  return (
    <div className={'pv-kpi' + (tone ? ' ' + tone : '')}>
      <div className="pv-kpi-label">{label}</div>
      <div className="pv-kpi-value">{value}</div>
      {sub && <div className="pv-kpi-sub">{sub}</div>}
    </div>
  );
}

function TrendCard({ title, value, values, color }: {
  title: string; value: string; values: number[]; color: string;
}) {
  return (
    <div className="pv-trend-card">
      <div className="pv-trend-top">
        <span>{title}</span>
        <b>{value}</b>
      </div>
      <Sparkline values={values} color={color} />
      <div className="pv-trend-sub">{values.length > 1 ? `${values.length} 个采样点` : '等待采样…'}</div>
    </div>
  );
}

function Sparkline({ values, color }: { values: number[]; color: string }) {
  if (values.length < 2) return <div className="pv-spark-empty">—</div>;
  const width = 240;
  const height = 44;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = max - min || 1;
  const points = values.map((value, index) => {
    const x = (index / (values.length - 1)) * width;
    const y = height - 4 - ((value - min) / span) * (height - 8);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(' ');
  return (
    <svg className="pv-spark" viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" aria-hidden="true">
      <polyline points={points} fill="none" stroke={color} strokeWidth="2" vectorEffect="non-scaling-stroke" />
    </svg>
  );
}

function MetricNodeDrawer({ pipeline, node, current, history, onClose }: {
  pipeline: string; node: string; current: MetricRow | null; history: MetricSample[]; onClose: () => void;
}) {
  useEffect(() => {
    const previous = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose(); };
    window.addEventListener('keydown', onKey);
    return () => {
      document.body.style.overflow = previous;
      window.removeEventListener('keydown', onKey);
    };
  }, [onClose]);

  const samples = history
    .map((sample) => (Array.isArray(sample.nodes) ? sample.nodes.find((row) => row.pipeline === pipeline && row.node === node) : undefined))
    .filter((row): row is MetricRow => !!row);
  const fpsValues = samples.map((row) => row.fps);
  const dropValues = samples.map((row) => row.dropped);
  const latencyValues = samples.map((row) => row.latencyAvg ?? row.latencyMax ?? 0);

  return (
    <div className="pv-drawer-backdrop" onClick={(e) => { if (e.target === e.currentTarget) onClose(); }}>
      <aside className="pv-drawer" role="dialog" aria-modal="true" aria-label={`${node} 节点详情`}>
        <div className="pv-drawer-head">
          <div>
            <div className="pv-drawer-title">{node}</div>
            <div className="pv-drawer-sub">{pipeline}</div>
          </div>
          <button className="btn sm ghost" onClick={onClose}>关闭</button>
        </div>
        <div className="pv-drawer-kpis">
          <Kpi label="FPS" value={current ? current.fps.toFixed(1) : '—'} />
          <Kpi label="包数" value={current ? String(current.total) : '—'} />
          <Kpi label="丢帧" value={current ? dropText(current) : '—'} tone={current && current.dropped > 0 ? 'warn' : 'ok'} />
          <Kpi label="延迟(ms)" value={current ? latencyText(current) : '—'} />
        </div>
        <div className="pv-drawer-trends">
          <TrendCard title="FPS 趋势" value={fpsValues.length ? fpsValues[fpsValues.length - 1].toFixed(1) : '—'} values={fpsValues} color="var(--node-run)" />
          <TrendCard title="丢帧趋势" value={dropValues.length ? String(dropValues[dropValues.length - 1]) : '—'} values={dropValues} color="var(--danger)" />
          <TrendCard title="延迟趋势" value={latencyValues.length ? latencyValues[latencyValues.length - 1].toFixed(1) : '—'} values={latencyValues} color="var(--warn)" />
        </div>
      </aside>
    </div>
  );
}

function MetricsSkeleton() {
  return (
    <>
      <div className="pv-kpis">
        {Array.from({ length: 6 }).map((_, index) => <div className="pv-kpi ev-skeleton" key={index}><div className="ev-sk-line" /><div className="ev-sk-line short" /></div>)}
      </div>
      <div className="pv-skeleton-table" />
    </>
  );
}
