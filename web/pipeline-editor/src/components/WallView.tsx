import { EVIDENCE_LABELS } from './DetailShared';
import { alertsLink, detailsLink } from '../api/navigation';
import { deviceState, publicAddress, states } from '../api/deviceHealth';
import { startPolling } from '../api/request';
import { useEffect, useMemo, useState } from 'react';
import ResourceTrends from './ResourceTrends';
import { ApiSettings, api, listPipelines, PipelineInfo, recoveryNotice } from '../api/client';
import { attainableFps, useRuntimeStats, wallEncoderBadge, gpuMemoryText, utilizationText, validUtilization } from '../hooks/useRuntimeStats';
import { LivePlayer, MediaImg } from './Media';
import './wall.css';

interface Props {
  settings: ApiSettings;
  onBack: () => void;
  onSelectionChange: (id: string) => void;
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

const GRID_OPTIONS = [1, 4, 8, 9, 16] as const;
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
  return a.alert?.alert_type_name || a.alert?.alert_name || EVIDENCE_LABELS[a.type || ''] || a.type || '告警事件';
}

function alertSnap(a: AlertItem): string {
  return a.snapshot || a.alert?.snapshot_path || '';
}

function modelBasename(path?: string): string {
  const p = String(path || '');
  return p.split(/[\\/]/).filter(Boolean).pop() || 'model';
}

function WallStream({ url, healthy }: { url: string; healthy: boolean }) {
  const [status, setStatus] = useState('connecting');
  return <>
    <LivePlayer url={url} compact onStatus={setStatus} />
    {healthy && <span className={'wall-video-state ' + status}>
      {status === 'playing' ? 'LIVE' : status === 'error' ? '播放失败' : status === 'paused' ? '已暂停' : status === 'ended' ? '播放结束' : '连接中'}
    </span>}
  </>;
}

export default function WallView({ settings, onBack, onSelectionChange }: Props) {
  const [page, setPage] = useState(0);
  const [seconds, setSeconds] = useState(0);
  const [focus, setFocus] = useState('');
  const [zoom, setZoom] = useState(false);
  const [pure, setPure] = useState(false);
  const [positions, setPositions] = useState<string[]>([]);
  const [linkError, setLinkError] = useState('');

  const [pipelines, setPipelines] = useState<PipelineInfo[]>([]);
  const [stats, setStats] = useState<any>({});
  const [recent, setRecent] = useState<Record<string, any>>({});
  const [alerts, setAlerts] = useState<AlertItem[]>([]);
  const [health, setHealth] = useState<any>({});
  const [grid, setGrid] = useState<GridSize>(loadGrid);
  const [clock, setClock] = useState(new Date());
  const [updated, setUpdated] = useState<number | null>(null);
  const [err, setErr] = useState('');

  // 运行态（system/pipelines/inference/encoder）来自共享轮询，2s 一帧
  const runtime = useRuntimeStats(settings);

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
        const [pl, st, re, al, hh] = await Promise.all([
          listPipelines(settings),
          api.alertsStats(settings),
          api.alertsRecent(settings),
          api.alerts(settings, { limit: 10 }),
          api.health(settings),
        ]);
        if (!alive) return;
        setPipelines(pl);
        setStats(st.ok ? st.json || {} : {});
        setRecent(re.ok ? re.json || {} : {});
        setAlerts(Array.isArray(al.json?.items) ? al.json.items : []);
        setHealth(hh.ok ? hh.json || {} : {});
        setUpdated(Date.now());
        setErr('');
      } catch (e: any) {
        if (alive) setErr(e?.message || '数据加载失败');
      }
    };
    const stop = startPolling(load, 8000);
    return () => { alive = false; stop(); };
  }, [settings.baseUrl, settings.token]);

  const daily: DayCount[] = Array.isArray(stats.daily) ? stats.daily : [];
  const summaries = Object.values(recent);
  const today = summaries.length && summaries.every(s => Number.isFinite(s.countToday))
    ? summaries.reduce((n, s) => n + s.countToday, 0)
    : daily.length ? daily[daily.length - 1].count : '—';
  const pending = Number(stats.new || 0);
  const processed = Number(stats.ack || 0) + Number(stats.dismiss || 0) + Number(stats.resolve || 0);
  // 低频恢复期间 worker 仍在运行，只有拉流状态可判断设备是否在线。
  const state = (p: PipelineInfo) => deviceState(p, runtime.pipelines[p.id]);
  const isOnline = (p: PipelineInfo) => p.running && state(p) !== 'unknown' &&
    (runtime.pipelines[p.id]?.sourceOnline ?? state(p) === 'normal');
  const online = pipelines.filter(isOnline).length;
  const unknown = pipelines.filter(p => state(p) === 'unknown').length;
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

  const system = runtime.system || {};
  const cpu = runtime.error ? undefined : system.cpu_percent;
  const memUsed = Number(system.memory_used_mb || 0);
  const memTotal = Number(system.memory_total_mb || 0);
  const diskUsed = Number(system.disk_used_gb || 0);
  const diskTotal = Number(system.disk_total_gb || 0);
  const gpu = runtime.error ? undefined : system.gpu_memory_mb;
  const gpuTotal = Number(system.gpu_memory_total_mb || 0);
  const gpuUtil = runtime.error ? undefined : system.gpu_util_percent;
  const deviceModel = system.device_model || '—';
  const inferNodes = runtime.inferNodes;
  const batchWorkers = runtime.batchWorkers;
  const encoder = runtime.encoder;
  // 先排能播放的管道，避免纯分析或离线实例占满小网格。
  const ordered = useMemo(() => {
    const rank = (p: PipelineInfo) => p.running ? (p.play_url ? 0 : 1) : 2;
    const indexes = new Map(positions.map((id, index) => [id, index]));
    return [...pipelines].sort((a, b) =>
      (indexes.get(a.id) ?? Infinity) - (indexes.get(b.id) ?? Infinity) || rank(a) - rank(b));
  }, [pipelines, positions]);
  const pages = Math.max(1, Math.ceil(ordered.length / grid));
  const current = Math.min(page, pages - 1);
  const cells = Array.from({ length: grid }, (_, i) => ordered[current * grid + i] || null);
  const target = cells.find(p => p?.id === focus);
  const turn = (n: number) => {
    setFocus(''); setZoom(false); setLinkError('');
    setPage((n + pages) % pages);
  };
  useEffect(() => {
    onSelectionChange(target?.id || '');
    if (!target) { setFocus(''); setZoom(false); }
  }, [target?.id, onSelectionChange]);
  useEffect(() => {
    if (!seconds || pages <= 1 || zoom) return;
    const timer = window.setInterval(() => {
      if (document.hidden || document.querySelector('dialog[open], .agent-drawer')) return;
      setFocus('');
      setPage(n => (n + 1) % pages);
    }, seconds * 1000);
    return () => window.clearInterval(timer);
  }, [seconds, pages, zoom, grid]);
  useEffect(() => {
    const esc = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !document.querySelector('.agent-drawer, dialog[open]')) setZoom(false);
    };
    window.addEventListener('keydown', esc);
    return () => window.removeEventListener('keydown', esc);
  }, []);
  const move = (from: string, to: string) => {
    const ids = ordered.map(p => p.id);
    const a = ids.indexOf(from), b = ids.indexOf(to);
    if (a < 0 || b < 0 || a === b) return;
    [ids[a], ids[b]] = [ids[b], ids[a]];
    setPositions(ids);
  };
  const locate = (id: string) => {
    const index = ordered.findIndex(p => p.id === id);
    if (index < 0) { setLinkError('告警对应的设备当前未接入'); return; }
    setSeconds(0); turn(Math.floor(index / grid)); setFocus(id);
    document.querySelector('.wall-center')?.scrollIntoView({ block: 'nearest' });
  };

  const notice = health.status !== 'healthy'
    ? { label: '系统异常', detail: '请检查后端 /health 接口。' }
    : health.alert_storage?.ok === false
      ? { label: '告警存储异常', detail: '请检查磁盘空间、状态目录写入权限及服务日志。' }
      : recoveryNotice(health);
  const enterFullscreen = () => {
    if (!document.fullscreenElement) document.documentElement.requestFullscreen?.().catch(() => {});
  };

  return (
    <div className={'wall' + (pure ? ' pure' : '')}>
      <header className="wall-top">
        <button className="wall-back" onClick={onBack}>← 实施台</button>
        <div className={'wall-status ' + (notice ? 'bad' : 'ok')} title={notice?.detail}>
          <i />{notice?.label ?? '系统运行中'}
        </div>
        <div className="wall-title">
          <span className="wall-title-line" />
          <h1>AI Stream 智能监控大屏</h1>
          <span className="wall-title-line" />
        </div>
        <ResourceTrends settings={settings} summary={runtime.resources} />
        <div className="wall-clock">
          <b>{fmtClock(clock)}</b>
          <span>{fmtDate(clock)}</span>
        </div>
        <button className="btn sm" onClick={() => setPure(!pure)}>{pure ? '显示面板' : '纯视频'}</button>
        <button className="btn sm" title="全屏" onClick={enterFullscreen}>全屏</button>
        <button className="wall-icon-btn" title="刷新" onClick={() => window.location.reload()}>⟳</button>
      </header>

      {(err || linkError || runtime.error) && <div className="wall-error">{err || linkError || '指标暂不可用，设备状态待确认'}</div>}

      <div className="wall-body">
        <aside className="wall-left">
          <section className="wall-panel">
            <div className="wall-panel-head"><span>运行概况</span><em>{clock.toLocaleDateString('zh-CN')}</em></div>
            <div className="wall-stats">
              <div className="wall-stat main"><label>今日告警</label><b>{today}</b></div>
              <div className="wall-stat"><label title="按全部设备最近 500 条记录统计">已处理</label><b className="ok">{processed}</b></div>
              <div className="wall-stat"><label title="按全部设备最近 500 条记录统计">未处理</label><b className="warn">{pending}</b></div>
              <div className="wall-stat"><label>在线设备</label><b className="ok">{online}/{pipelines.length}</b></div>
            </div>
          </section>

          <section className="wall-panel">
            <div className="wall-panel-head"><span>告警趋势</span><em>近 7 天 · 最近 500 条</em></div>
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
              <div className="wall-ring" style={{ background: `conic-gradient(var(--cyan) ${onlineRate}%, rgba(255,255,255,.08) 0)` }}>
                <div><b>{onlineRate.toFixed(0)}%</b><span>在线率</span></div>
              </div>
              <div className="wall-device-list">
                <div><span>在线设备</span><b className="ok">{online}</b></div>
                <div><span>离线设备</span><b className="warn">{Math.max(0, pipelines.length - online - unknown)}</b></div>
                {unknown > 0 && <div><span>待确认</span><b>{unknown}</b></div>}
                <div><span>接入总数</span><b>{pipelines.length}</b></div>
              </div>
            </div>
          </section>

          <section className="wall-panel wall-res">
            <div className="wall-panel-head"><span>系统资源</span><em>{deviceModel}</em></div>
            <div className="wall-res-row">
              <div><span>系统 CPU</span><b>{utilizationText(cpu)} · {system.cpu_cores || '—'} 核</b></div>
              <div className="wall-progress"><i style={{ width: `${validUtilization(cpu) ? cpu : 0}%` }} /></div>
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
                  {utilizationText(gpuUtil)} · {gpuMemoryText(gpu)}
                  {gpuTotal > 0 ? ` / ${gpuMemoryText(gpuTotal)}` : ''}
                </b>
              </div>
              <div className="wall-progress">
                <i style={{ width: `${validUtilization(gpuUtil) ? gpuUtil : 0}%` }} />
              </div>
            </div>
          </section>

          <section className="wall-panel">
            <div className="wall-panel-head">
              <span>硬件编码会话</span>
              <em>{encoder ? (encoder.unlimited ? 'UNLIMITED' : `${encoder.hw_used}/${encoder.hw_limit}`) : 'N/A'}</em>
            </div>
            {encoder && !encoder.unlimited && (
              <div className="wall-enc-grid">
                {Array.from({ length: Math.max(0, Math.min(32, encoder.hw_limit)) }, (_, i) => (
                  <i key={i} className={'wall-enc-cell' + (i < encoder.hw_used ? ' on' : '')}
                     title={i < encoder.hw_used ? `已占用 ${i + 1}/${encoder.hw_limit}` : `空闲 ${i + 1}/${encoder.hw_limit}`} />
                ))}
                {encoder.hw_limit > 32 && <span className="wall-enc-note">+{encoder.hw_limit - 32}</span>}
              </div>
            )}
            <div className="wall-enc-foot">
              {encoder ? (
                encoder.unlimited ? (
                  <span className="wall-enc-note">不限模式（硬件编码会话未设上限）</span>
                ) : encoder.fallback_pipelines.length ? (
                  encoder.fallback_pipelines.map((id) => (
                    <span className="wall-enc-chip" key={id} title="硬件编码会话预算已满，降级软件编码">⬇ {id} · 软编降级</span>
                  ))
                ) : (
                  <span className="wall-enc-note">无降级管线</span>
                )
              ) : <span className="wall-enc-note">{runtime.error || '后端未上报编码预算（旧版本）'}</span>}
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
                const target = attainableFps(n);
                const actual = n.actualFps;
                const ratio = target > 0 ? Math.min(100, (actual / target) * 100) : 0;
                return (
                  <div className="wall-infer-row" key={`${n.pipeline}:${n.node}`}>
                    <span title={`${n.pipeline || 'default'} / ${n.node || ''}`}>
                      {n.pipeline || 'default'} · {n.node || 'infer'}
                    </span>
                    <b title="调度预算，进度按可用输入帧率封顶">{n.targetFps > 0 ? `${n.targetFps.toFixed(1)} 预算` : '不限速'}</b>
                    <i>{actual.toFixed(1)} FPS · 跳过 {n.skipFps.toFixed(1)}/s{n.ingressP95 != null ? ` · 入流至检测 P95 ${n.ingressP95.toFixed(1)} ms` : ''}</i>
                    <div className="wall-progress"><i style={{ width: `${ratio}%` }} /></div>
                  </div>
                );
              })}
              {inferNodes.length === 0 && <div className="wall-empty">暂无调度节点</div>}
              <div className="wall-infer-sub">跨路合批</div>
              {batchWorkers.map((w, i) => {
                const depth = Number(w.queue_depth || 0);
                const maxBatch = Number(w.effective_max_batch || w.max_batch || 0);
                const size = Number(w.recent_avg_batch ?? w.avg_batch ?? 0);
                const wait = Number(w.recent_avg_wait_ms ?? w.avg_wait_ms ?? 0);
                const infer = Number(w.recent_avg_infer_ms ?? w.avg_infer_ms ?? 0);
                return (
                  <div className="wall-batch-row" key={w.label || w.model_path || i} title={w.model_path || ''}>
                    <span>{modelBasename(w.model_path)}</span>
                    <b>平均批量 {size.toFixed(2)} / {maxBatch}</b>
                    <i>{Number(w.active_clients || 0)} 路 · 队列 {depth} · 每批推理 {infer.toFixed(1)} ms</i>
                    <i>等待均值 {wait.toFixed(1)} ms{w.recent_p95_wait_ms != null ? ` · P95 ${Number(w.recent_p95_wait_ms).toFixed(1)} ms` : ''} · 凑批上限 {Number(w.effective_wait_ms || 0)} ms</i>
                    <div className="wall-progress"><i style={{ width: `${maxBatch ? Math.min(100, size / maxBatch * 100) : 0}%` }} /></div>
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
                <button key={n} className={grid === n ? 'on' : ''} aria-pressed={grid === n} onClick={() => { turn(0); setGrid(n); }}>{n}</button>
              ))}
            </div>
            <em>{updated ? `刷新 ${new Date(updated).toLocaleTimeString('zh-CN', { hour12: false })}` : '加载中…'}</em>
          </div>
          <div className="wall-controls">
            <button disabled={pages <= 1} onClick={() => turn(current - 1)}>上一页</button>
            <span>{current + 1} / {pages}</span>
            <button disabled={pages <= 1} onClick={() => turn(current + 1)}>下一页</button>
            <select aria-label="轮巡间隔" disabled={pages <= 1} value={seconds} onChange={e => setSeconds(+e.target.value)}>
              <option value="0">关闭轮巡</option>
              {[5, 10, 30, 60].map(s => <option key={s} value={s}>{s} 秒轮巡</option>)}
            </select>
            {target ? <>
              <button onClick={() => setZoom(!zoom)}>{zoom ? '还原' : '放大'}</button>
              <a href={detailsLink(target.id)}>设备详情</a>
            </> : <small>双击放大 · 拖动换位</small>}
          </div>
          <div className={'wall-grid wall-grid-' + grid + (zoom && target ? ' zoomed' : '')}>
            {cells.map((p, i) => (
              <div key={p?.id || `empty-${i}`} className={'wall-cell' + (p ? ' ' + state(p) : '') +
                (p && focus === p.id ? ' focused' : '')} tabIndex={p ? 0 : -1} draggable={!!p}
                onClick={() => { if (p) setFocus(p.id); }}
                onDoubleClick={() => { if (p) { setFocus(p.id); setZoom(!zoom); } }}
                onKeyDown={e => { if (p && e.key === 'Enter') { setFocus(p.id); setZoom(!zoom); } }}
                onDragStart={e => { if (p) { e.dataTransfer.setData('application/x-camera', p.id); setSeconds(0); } }}
                onDragOver={e => e.preventDefault()}
                onDrop={e => { e.preventDefault(); if (p) move(e.dataTransfer.getData('application/x-camera'), p.id); }}>
                {p?.running && p.play_url ? (
                  <WallStream key={p.play_url} url={p.play_url} healthy={state(p) === 'normal'} />
                ) : (
                  <div className="wall-cell-empty" title={publicAddress(p?.last_error || '')}>
                    <span>
                      {p
                        ? (p.state === 'load_failed'
                          ? '加载失败'
                          : p.last_error
                            ? '启动失败'
                            : p.running ? '未配置播放地址' : '离线')
                        : '未接入'}
                    </span>
                  </div>
                )}
                <div className="wall-cell-top">
                  <span className={'wall-dot ' + (p && isOnline(p) ? 'ok' : 'off')} />
                  <b>{p?.id || `通道 ${i + 1}`}</b>
                  <em>{p && (state(p) !== 'normal' || !p.play_url) ? states[state(p)] : ''}</em>
                </div>
                {p && (() => {
                  const rt = runtime.pipelines[p.id];
                  const media = rt?.mediaFps ?? rt?.sourceFps;
                  const ai = rt?.ai || [];
                  const aiTarget = ai.every(n => n.admittedFps != null || n.targetFps > 0)
                    ? ai.reduce((sum, n) => sum + attainableFps(n), 0) : 0;
                  const aiActual = rt?.aiFps ?? 0;
                  const encBadge = wallEncoderBadge(p.running, rt);
                  return (
                    <div className="wall-cell-bottom">
                      <div className="wall-cell-enc">
                        {p.running && rt?.stream && <em className={rt.stream.ok ? 'ok' : 'warn'} title={rt.stream.detail}>{rt.stream.label}</em>}
                        {!rt?.stream && <span>{states[state(p)]}</span>}
                        {rt?.mediaFps !== undefined && encBadge === 'hw' && <em className="ok">硬编</em>}
                        {rt?.mediaFps !== undefined && encBadge === 'soft-fallback' && <em className="warn">软编·降级</em>}
                        {rt?.mediaFps !== undefined && encBadge === 'soft' && <em>软编</em>}
                        {ai.length > 0 && <span className="dim"> · AI {aiActual.toFixed(1)} fps{aiTarget > 0 ? ` / 目标${aiTarget.toFixed(1)}` : ''}</span>}
                      </div>
                      {p.running && (
                        <div className="wall-cell-fps">
                          <div className="wall-fps-row" title="媒体面：sink 输出 FPS（不受 AI 降频影响）">
                            <b>媒体</b>
                            <div className="bar thin"><i className="blue" style={{ width: `${Math.min(100, (media ?? 0) / 30 * 100)}%` }} /></div>
                            <span>{media !== undefined ? media.toFixed(1) : '—'}</span>
                          </div>
                          <div className="wall-fps-row" title="AI 推理完成帧率 / 受输入与调度预算限制的目标帧率">
                            <b>AI</b>
                            <div className="bar thin"><i style={{ width: `${aiTarget > 0 ? Math.min(100, aiActual / aiTarget * 100) : (aiActual > 0 ? 100 : 0)}%` }} /></div>
                            <span>{ai.length ? `${aiActual.toFixed(1)}${aiTarget > 0 ? '/' + aiTarget.toFixed(1) : ''}` : '—'}</span>
                          </div>
                        </div>
                      )}
                    </div>
                  );
                })()}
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
                  <div className="wall-alarm" key={a.uid || i} role="button" tabIndex={0}
                    onClick={() => locate(a.pipeline || '')}
                    onKeyDown={e => { if (e.key === 'Enter') locate(a.pipeline || ''); }}>
                    <div className="wall-alarm-thumb">
                      {snap ? <MediaImg url={api.alertFileUrl(settings, snap)} token={settings.token} alt="" /> : <span>无图</span>}
                    </div>
                    <div className="wall-alarm-body">
                      <b>{alertTitle(a)}</b>
                      <span>{a.pipeline || '—'}</span>
                      <em>{fmtAlertTime(a.ts)}</em>
                      <a href={alertsLink(a.pipeline, 'records', a.uid)} onClick={e => e.stopPropagation()}>告警详情</a>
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
                  <span>{EVIDENCE_LABELS[t.name] || t.name}</span>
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
