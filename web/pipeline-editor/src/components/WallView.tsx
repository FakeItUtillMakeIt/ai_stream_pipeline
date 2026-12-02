import { useEffect, useMemo, useState } from 'react';
import { ApiSettings, api, listPipelines, PipelineInfo } from '../api/client';
import { LivePlayer, MediaImg } from './Media';
import './wall.css';

interface Props {
  settings: ApiSettings;
  onBack: () => void;
}

interface AlertItem {
  uid?: string;
  ts?: number;
  type?: string;
  pipeline?: string;
  snapshot?: string;
  proc?: string;
  level?: string;
  alert?: {
    alert_name?: string;
    alert_type_name?: string;
    level_name?: string;
    snapshot_path?: string;
    description?: string;
  };
}

interface DayCount { date: string; count: number }

interface InferNode {
  pipeline?: string;
  node?: string;
  target_fps?: number;
  actual_fps?: number;
  skip_fps?: number;
  latency_ms?: number;
  priority?: number;
}

interface BatchWorker {
  label?: string;
  model_path?: string;
  max_batch?: number;
  wait_ms?: number;
  queue_depth?: number;
  batches?: number;
  frames?: number;
  avg_batch?: number;
  avg_wait_ms?: number;
  avg_infer_ms?: number;
  active_clients?: number;
  effective_wait_ms?: number;
  effective_max_batch?: number;
  capacity_fps?: number;
}

interface InferenceState {
  nodes?: InferNode[];
  batch_workers?: BatchWorker[];
  active_nodes?: number;
  load?: number;
  gpu_util_percent?: number;
}

const GRID_OPTIONS = [1, 4, 9, 16] as const;
type GridSize = typeof GRID_OPTIONS[number];

function loadGrid(): GridSize {
  const n = Number(localStorage.getItem('wallGrid'));
  return (GRID_OPTIONS as readonly number[]).includes(n) ? (n as GridSize) : 4;
}

function fmtClock(d: Date): string {
  return d.toLocaleTimeString('zh-CN', { hour12: false });
}

function fmtDate(d: Date): string {
  return `${d.getFullYear()}/${String(d.getMonth() + 1).padStart(2, '0')}/${String(d.getDate()).padStart(2, '0')}`;
}

function fmtAlertTime(ts?: number): string {
  if (!ts) return '—';
  const d = new Date(ts);
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')} ${d.toLocaleTimeString('zh-CN', { hour12: false })}`;
}

function pct(used: number, total: number): number {
  return total > 0 ? Math.max(0, Math.min(100, (used / total) * 100)) : 0;
}

function gbText(v: number): string {
  return `${v.toFixed(v >= 10 ? 1 : 2)} GB`;
}

function mbText(v: number): string {
  return v >= 1024 ? `${(v / 1024).toFixed(1)} GB` : `${Math.round(v)} MB`;
}

function alertTitle(a: AlertItem): string {
  return a.alert?.alert_type_name || a.alert?.alert_name || a.type || '告警事件';
}

function alertSnap(a: AlertItem): string {
  return a.snapshot || a.alert?.snapshot_path || '';
}

function modelBasename(path?: string): string {
  const p = String(path || '');
  return p.split(/[\\/]/).filter(Boolean).pop() || 'model';
}

export default function WallView({ settings, onBack }: Props) {
  const [pipelines, setPipelines] = useState<PipelineInfo[]>([]);
  const [stats, setStats] = useState<any>({});
  const [recent, setRecent] = useState<Record<string, any>>({});
  const [alerts, setAlerts] = useState<AlertItem[]>([]);
  const [system, setSystem] = useState<any>({});
  const [inference, setInference] = useState<InferenceState>({});
  const [health, setHealth] = useState<any>({});
  const [grid, setGrid] = useState<GridSize>(loadGrid);
  const [clock, setClock] = useState(new Date());
  const [updated, setUpdated] = useState<number | null>(null);
  const [err, setErr] = useState('');

  useEffect(() => {
    localStorage.setItem('wallGrid', String(grid));
  }, [grid]);

  useEffect(() => {
    const timer = window.setInterval(() => setClock(new Date()), 1000);
    return () => window.clearInterval(timer);
  }, []);

  useEffect(() => {
    let alive = true;
    const load = async () => {
      try {
        const [pl, st, re, al, mt, hh] = await Promise.all([
          listPipelines(settings),
          api.alertsStats(settings),
          api.alertsRecent(settings),
          api.alerts(settings, { limit: 10 }),
          api.metrics(settings),
          api.health(settings),
        ]);
        if (!alive) return;
        setPipelines(pl);
        setStats(st.ok ? st.json || {} : {});
        setRecent(re.ok ? re.json || {} : {});
        setAlerts(Array.isArray(al.json?.items) ? al.json.items : []);
        setSystem(mt.ok ? mt.json?.system || {} : {});
        setInference(mt.ok ? mt.json?.inference || {} : {});
        setHealth(hh.ok ? hh.json || {} : {});
        setUpdated(Date.now());
        setErr('');
      } catch (e: any) {
        if (alive) setErr(e?.message || '数据加载失败');
      }
    };
    load();
    const timer = window.setInterval(load, 8000);
    return () => { alive = false; window.clearInterval(timer); };
  }, [settings.baseUrl, settings.token]);

  const daily: DayCount[] = Array.isArray(stats.daily) ? stats.daily : [];
  const today = daily.length ? daily[daily.length - 1].count : Number(stats.total || 0);
  const pending = Number(stats.new || 0);
  const processed = Number(stats.ack || 0) + Number(stats.dismiss || 0) + Number(stats.resolve || 0);
  const online = pipelines.filter((p) => p.running).length;
  const onlineRate = pipelines.length ? (online / pipelines.length) * 100 : 0;

  const types = useMemo(() => Object.entries(stats.types || {})
    .map(([name, count]) => ({ name, count: Number(count) }))
    .sort((a, b) => b.count - a.count)
    .slice(0, 3), [stats]);
  const devices = useMemo(() => Object.entries(recent)
    .map(([name, v]: [string, any]) => ({ name, count: Number(v?.count24h || 0), type: v?.type || '' }))
    .sort((a, b) => b.count - a.count)
    .slice(0, 3), [recent]);
  const maxDay = Math.max(1, ...daily.map((d) => d.count));

  const cpu = Number(system.cpu_percent || 0);
  const memUsed = Number(system.memory_used_mb || 0);
  const memTotal = Number(system.memory_total_mb || 0);
  const diskUsed = Number(system.disk_used_gb || 0);
  const diskTotal = Number(system.disk_total_gb || 0);
  const gpu = Number(system.gpu_memory_mb || 0);
  const gpuTotal = Number(system.gpu_memory_total_mb || 0);
  const gpuUtil = Number(system.gpu_util_percent ?? -1);
  const deviceModel = system.device_model || '—';
  const inferNodes = useMemo(
    () => (Array.isArray(inference.nodes) ? inference.nodes : []),
    [inference],
  );
  const batchWorkers = useMemo(
    () => (Array.isArray(inference.batch_workers) ? inference.batch_workers : []),
    [inference],
  );
  const inferByPipeline = useMemo(() => {
    const map: Record<string, InferNode> = {};
    for (const n of inferNodes) {
      if (!n.pipeline) continue;
      if (!map[n.pipeline] || Number(n.target_fps || 0) > Number(map[n.pipeline].target_fps || 0)) {
        map[n.pipeline] = n;
      }
    }
    return map;
  }, [inferNodes]);

  const cells = Array.from({ length: grid }, (_, i) => pipelines[i] || null);

  const enterFullscreen = () => {
    if (!document.fullscreenElement) document.documentElement.requestFullscreen?.().catch(() => {});
  };

  return (
    <div className="wall">
      <header className="wall-top">
        <button className="wall-back" onClick={onBack}>← 返回监控</button>
        <div className={'wall-status ' + (health.status === 'healthy' ? 'ok' : 'bad')}>
          <i />{health.status === 'healthy' ? '系统运行中' : '系统异常'}
        </div>
        <div className="wall-title">
          <span className="wall-title-line" />
          <h1>AI Stream 智能监控大屏</h1>
          <span className="wall-title-line" />
        </div>
        <div className="wall-clock">
          <b>{fmtClock(clock)}</b>
          <span>{fmtDate(clock)}</span>
        </div>
        <button className="wall-icon-btn" title="全屏" onClick={enterFullscreen}>⛶</button>
        <button className="wall-icon-btn" title="刷新" onClick={() => window.location.reload()}>⟳</button>
      </header>

      {err && <div className="wall-error">{err}</div>}

      <div className="wall-body">
        <aside className="wall-left">
          <section className="wall-panel">
            <div className="wall-panel-head"><span>今日数据统计</span><em>{clock.toLocaleDateString('zh-CN')}</em></div>
            <div className="wall-stats">
              <div className="wall-stat main"><label>今日告警</label><b>{today}</b></div>
              <div className="wall-stat"><label>已处理</label><b className="ok">{processed}</b></div>
              <div className="wall-stat"><label>未处理</label><b className="warn">{pending}</b></div>
              <div className="wall-stat"><label>在线设备</label><b className="ok">{online}/{pipelines.length}</b></div>
            </div>
          </section>

          <section className="wall-panel">
            <div className="wall-panel-head"><span>告警趋势</span><em>7 DAYS</em></div>
            <div className="wall-trend">
              {daily.map((d) => (
                <div className="wall-bar-wrap" key={d.date} title={`${d.date}：${d.count}`}>
                  <span className="wall-bar-val">{d.count}</span>
                  <div className="wall-bar" style={{ height: `${Math.max(4, (d.count / maxDay) * 100)}%` }} />
                  <span className="wall-bar-label">{d.date.slice(5)}</span>
                </div>
              ))}
              {daily.length === 0 && <div className="wall-empty">暂无趋势数据</div>}
            </div>
          </section>

          <section className="wall-panel">
            <div className="wall-panel-head"><span>设备状态</span><em>STATUS</em></div>
            <div className="wall-device">
              <div className="wall-ring" style={{ background: `conic-gradient(var(--wall-cyan) ${onlineRate}%, rgba(255,255,255,.08) 0)` }}>
                <div><b>{onlineRate.toFixed(0)}%</b><span>在线率</span></div>
              </div>
              <div className="wall-device-list">
                <div><span>在线设备</span><b className="ok">{online}</b></div>
                <div><span>离线设备</span><b className="warn">{Math.max(0, pipelines.length - online)}</b></div>
                <div><span>接入总数</span><b>{pipelines.length}</b></div>
              </div>
            </div>
          </section>

          <section className="wall-panel wall-res">
            <div className="wall-panel-head"><span>系统资源</span><em>{deviceModel}</em></div>
            <div className="wall-res-row">
              <div><span>CPU</span><b>{cpu}% · {Number(system.cpu_cores || 0)} 核</b></div>
              <div className="wall-progress"><i style={{ width: `${cpu}%` }} /></div>
            </div>
            <div className="wall-res-row">
              <div><span>内存</span><b>{mbText(memUsed)} / {mbText(memTotal)}</b></div>
              <div className="wall-progress"><i style={{ width: `${pct(memUsed, memTotal)}%` }} /></div>
            </div>
            <div className="wall-res-row">
              <div><span>磁盘</span><b>{gbText(diskUsed)} / {gbText(diskTotal)}</b></div>
              <div className="wall-progress"><i style={{ width: `${pct(diskUsed, diskTotal)}%` }} /></div>
            </div>
            <div className="wall-res-row">
              <div>
                <span>GPU</span>
                <b>
                  {gpuUtil >= 0 ? `${gpuUtil}% · ` : ''}
                  {gpu >= 0 ? gbText(gpu / 1024) : '—'}
                  {gpuTotal > 0 ? ` / ${gbText(gpuTotal / 1024)}` : ''}
                </b>
              </div>
              <div className="wall-progress">
                <i style={{ width: `${gpuUtil >= 0 ? Math.min(100, gpuUtil) : pct(gpu, gpuTotal || 1)}%` }} />
              </div>
            </div>
          </section>

          <section className="wall-panel wall-infer">
            <div className="wall-panel-head">
              <span>推理调度</span>
              <em>
                {inferNodes.length === 0 && batchWorkers.length === 0
                  ? 'OFF'
                  : `${inferNodes.length} NODES${batchWorkers.length ? ` · ${batchWorkers.length} BATCH` : ''}`}
              </em>
            </div>
            <div className="wall-infer-list">
              {inferNodes.map((n) => {
                const target = Number(n.target_fps || 0);
                const actual = Number(n.actual_fps || 0);
                const ratio = target > 0 ? Math.min(100, (actual / target) * 100) : 0;
                return (
                  <div className="wall-infer-row" key={`${n.pipeline || ''}:${n.node || ''}`}>
                    <span title={`${n.pipeline || 'default'} / ${n.node || ''}`}>
                      {n.pipeline || 'default'} · {n.node || 'infer'}
                    </span>
                    <b>{target > 0 ? `${target.toFixed(1)} 目标` : '不限速'}</b>
                    <i>{actual.toFixed(1)} fps · 跳过 {Number(n.skip_fps || 0).toFixed(1)}/s</i>
                    <div className="wall-progress"><i style={{ width: `${ratio}%` }} /></div>
                  </div>
                );
              })}
              {inferNodes.length === 0 && <div className="wall-empty">暂无调度节点</div>}
              <div className="wall-infer-sub">跨路合批</div>
              {batchWorkers.map((w, i) => {
                const depth = Number(w.queue_depth || 0);
                const maxBatch = Number(w.max_batch || 0);
                const queueRatio = maxBatch > 0 ? Math.min(100, (depth / maxBatch) * 100) : 0;
                const clients = Number(w.active_clients || 0);
                const wait = Number(w.effective_wait_ms || 0);
                return (
                  <div className="wall-batch-row" key={w.label || w.model_path || i} title={w.model_path || ''}>
                    <span>{modelBasename(w.model_path)}</span>
                    <b>batch {Number(w.avg_batch || 0).toFixed(2)}</b>
                    <i>{clients} 路 · wait {wait}ms · 推理 {Number(w.avg_infer_ms || 0).toFixed(1)} ms · 队列 {depth}</i>
                    <div className="wall-progress"><i style={{ width: `${queueRatio}%` }} /></div>
                  </div>
                );
              })}
              {batchWorkers.length === 0 && <div className="wall-empty">未启用</div>}
            </div>
          </section>
        </aside>

        <main className="wall-center">
          <div className="wall-center-head">
            <span>▣ 视频矩阵</span>
            <div className="wall-grid-switch">
              {GRID_OPTIONS.map((n) => (
                <button key={n} className={grid === n ? 'on' : ''} onClick={() => setGrid(n)}>{n}</button>
              ))}
            </div>
            <em>{updated ? `刷新 ${new Date(updated).toLocaleTimeString('zh-CN', { hour12: false })}` : '加载中…'}</em>
          </div>
          <div className={'wall-grid wall-grid-' + grid}>
            {cells.map((p, i) => (
              <div className={'wall-cell' + (p?.running ? ' live' : '')} key={p?.id || `empty-${i}`}>
                {p?.running && p.play_url ? (
                  <LivePlayer url={p.play_url} compact />
                ) : (
                  <div className="wall-cell-empty" title={p?.last_error || ''}>
                    <span>
                      {p
                        ? (p.state === 'load_failed'
                          ? '加载失败'
                          : p.last_error
                            ? '启动失败'
                            : '离线')
                        : '未接入'}
                    </span>
                  </div>
                )}
                <div className="wall-cell-top">
                  <span className={'wall-dot ' + (p?.running ? 'ok' : 'off')} />
                  <b>{p?.id || `通道 ${i + 1}`}</b>
                  <em>{p?.running ? 'LIVE' : 'OFF'}</em>
                </div>
                {p && (
                  <div className="wall-cell-bottom">
                    {p.state || (p.running ? 'running' : 'stopped')}
                    {inferByPipeline[p.id] && (() => {
                      const n = inferByPipeline[p.id];
                      const target = Number(n.target_fps || 0);
                      const actual = Number(n.actual_fps || 0);
                      return ` · 推理 ${target > 0 ? target.toFixed(1) : '∞'}/${actual.toFixed(1)} FPS`;
                    })()}
                  </div>
                )}
              </div>
            ))}
          </div>
        </main>

        <aside className="wall-right">
          <section className="wall-panel wall-alarms">
            <div className="wall-panel-head"><span>实时报警</span><em>LIVE</em></div>
            <div className="wall-alarm-list">
              {alerts.map((a, i) => {
                const snap = alertSnap(a);
                return (
                  <div className="wall-alarm" key={a.uid || i}>
                    <div className="wall-alarm-thumb">
                      {snap ? <MediaImg url={api.alertFileUrl(settings, snap)} token={settings.token} alt="" /> : <span>无图</span>}
                    </div>
                    <div className="wall-alarm-body">
                      <b>{alertTitle(a)}</b>
                      <span>{a.pipeline || '—'}</span>
                      <em>{fmtAlertTime(a.ts)}</em>
                    </div>
                    <span className={'wall-sev ' + (a.alert?.level_name === 'critical' ? 'p0' : 'p1')}>
                      {a.alert?.level_name || a.level || 'info'}
                    </span>
                  </div>
                );
              })}
              {alerts.length === 0 && <div className="wall-empty">暂无告警</div>}
            </div>
          </section>

          <section className="wall-panel">
            <div className="wall-panel-head"><span>告警聚合</span><em>TOP 3</em></div>
            <div className="wall-top3">
              <div className="wall-top3-title">告警类型</div>
              {types.map((t, i) => (
                <div className="wall-top3-row" key={t.name}>
                  <span className={'wall-rank r' + (i + 1)}>{i + 1}</span>
                  <span>{t.name}</span>
                  <b>{t.count}</b>
                  <div className="wall-top3-bar"><i style={{ width: `${Math.min(100, (t.count / Math.max(1, types[0]?.count || 1)) * 100)}%` }} /></div>
                </div>
              ))}
              {types.length === 0 && <div className="wall-empty">暂无数据</div>}
            </div>
            <div className="wall-top3">
              <div className="wall-top3-title">设备</div>
              {devices.map((d, i) => (
                <div className="wall-top3-row" key={d.name}>
                  <span className={'wall-rank r' + (i + 1)}>{i + 1}</span>
                  <span>{d.name}</span>
                  <b>{d.count}</b>
                  <div className="wall-top3-bar"><i style={{ width: `${Math.min(100, (d.count / Math.max(1, devices[0]?.count || 1)) * 100)}%` }} /></div>
                </div>
              ))}
              {devices.length === 0 && <div className="wall-empty">暂无数据</div>}
            </div>
          </section>
        </aside>
      </div>
    </div>
  );
}
