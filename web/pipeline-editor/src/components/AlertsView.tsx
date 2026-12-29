import { startPolling } from '../api/request';
import { useLayoutEffect, useCallback, useEffect, useRef, useState } from 'react';
import { ApiSettings, api, listPipelines, PipelineInfo } from '../api/client';
import { alertsLink, detailsLink } from '../api/navigation';
import { MediaImg } from './Media';

interface PreGate { triggered?: boolean; alert_name?: string; snapshot?: string; }
interface PostGate { decision?: string; verdict?: boolean; confidence?: number; reason?: string; error?: string; pushed?: boolean; latency_ms?: number; model?: string; snapshot?: string; }
interface AlertRec {
  uid: string; pipeline: string; ts: number; type?: string; level?: string;
  description?: string; proc?: string; snapshot?: string; vlm?: unknown; alert?: Record<string, unknown>;
  pre_gate?: PreGate; post_gate?: PostGate;
  event_clip?: string;   // evidence_recorder 回填的事件片段相对路径（旧记录可能没有）
}

// 片段不可播的文案：CWD 之外的目录（../ 相对路径）会被 alerts/file 403 拒绝，
// 文件其实存在——指引去证据浏览器，而不是谎称“已清理”。
export function clipMissingMessage(path: string): string {
  return path.startsWith('..')
    ? '片段目录不在服务运行目录内，请到证据浏览器查看'
    : '片段已清理或不可达';
}

// 事件片段播放：告警详情内嵌；文件已被 retention 清理/不可达时显示占位，不报错弹窗。
function EventClip({ settings, path }: { settings: ApiSettings; path: string }) {
  const [failed, setFailed] = useState(false);
  const url = api.alertFileUrl(settings, path);
  if (failed) return <div className="al-clip-missing">{clipMissingMessage(path)}：{path.split('/').pop()}</div>;
  return (
    <div className="al-clip">
      <div className="al-clip-head">
        <span>事件片段</span>
        <em title={path}>{path.split('/').pop()}</em>
        <button className="btn tiny" onClick={() => window.open(`${url}${url.includes('?') ? '&' : '?'}t=${encodeURIComponent(settings.token)}`, '_blank')}>新窗口</button>
      </div>
      <video
        className="al-clip-video"
        src={`${url}${url.includes('?') ? '&' : '?'}t=${encodeURIComponent(settings.token)}`}
        controls muted playsInline preload="metadata"
        onError={() => setFailed(true)}
      />
    </div>
  );
}

export interface AlertStats {
  new?: number; ack?: number; dismiss?: number; resolve?: number; total?: number;
  types?: Record<string, number>;
  decisions?: Record<string, number>;
  daily?: { date: string; count: number }[];
}

const PROC_LABEL: Record<string, string> = { new: '未处理', ack: '已确认', dismiss: '误报', resolve: '已解决' };
const TYPE_LABEL: Record<string, string> = {
  '人员入侵': '人员入侵', '打架': '打架', '儿童靠近边界': '儿童靠近边界', '攀爬': '攀爬', '人员徘徊': '人员徘徊', '跌倒': '跌倒',
  person_intrusion: '人员入侵', child_near_boundary: '儿童靠近边界', child_near_wall: '儿童靠近边界',
  fighting: '打架', climb: '攀爬', loitering: '人员徘徊', fall_down: '跌倒',
};
const ALERT_TYPES = ['person_intrusion', 'child_near_boundary', 'fighting', 'climb', 'loitering', 'fall_down'];
const ALERT_PAGE = 100;

function alertRouteParams(): URLSearchParams {
  const raw = (location.hash || '').replace(/^#\/?/, '');
  return new URLSearchParams(raw.split('?')[1] || '');
}

const csvCell = (value: unknown) => `"${String(value ?? '').replace(/"/g, '""')}"`;

export default function AlertsView({ settings, initialPipeline, embedded = false, onSelectionChange }: {
  settings: ApiSettings; initialPipeline?: string; embedded?: boolean;
  onSelectionChange?: (pipeline: string, uid: string) => void;
}) {
  const route = useRef(embedded ? new URLSearchParams() : alertRouteParams()).current;
  const [pipes, setPipes] = useState<PipelineInfo[]>([]);
  const [pipeline, setPipeline] = useState(initialPipeline || route.get('pipeline') || '');
  const [type, setType] = useState(route.get('type') || '');
  const [proc, setProc] = useState(route.get('proc') || 'all');
  const [q, setQ] = useState(route.get('q') || '');
  const [decision, setDecision] = useState(route.get('decision') || 'all');   // all|PUSH|HOLD|DROP|PASSTHROUGH|none
  const [range, setRange] = useState(route.get('range') || 'all');   // all|today|7d|30d
  const [items, setItems] = useState<AlertRec[]>([]);
  const [total, setTotal] = useState(0);
  const [stats, setStats] = useState<AlertStats>({});
  const [detail, setDetail] = useState<string | null>(route.get('uid'));
  const [err, setErr] = useState('');
  const [ackError, setAckError] = useState('');
  const querySeq = useRef(0);
  const [busy, setBusy] = useState(false);
  const [moreBusy, setMoreBusy] = useState(false);
  const [newAlert, setNewAlert] = useState(0);
  const filterKeyRef = useRef('');
  const lastTotalRef = useRef(0);
  const [selected, setSelected] = useState<Record<string, boolean>>({});
  const [ackBusy, setAckBusy] = useState(false);
  const [lightbox, setLightbox] = useState<{ url: string; name: string } | null>(null);

  // 当前查看的管道/告警详情回传外层，供 AI 助手上下文使用。
  const selectionCb = useRef(onSelectionChange);
  selectionCb.current = onSelectionChange;
  useEffect(() => {
    // 详情 uid 必须仍属于当前筛选结果；切换筛选后不把旧 uid 带进上下文。
    const selectedAlert = detail ? items.find((item) => item.uid === detail) : null;
    selectionCb.current?.(selectedAlert?.pipeline || pipeline, selectedAlert?.uid || '');
  }, [pipeline, detail, items]);

  const fromMs = () => {
    const now = Date.now();
    if (range === 'today') { const d = new Date(); d.setHours(0, 0, 0, 0); return d.getTime(); }
    if (range === '7d') return now - 7 * 864e5;
    if (range === '30d') return now - 30 * 864e5;
    return 0;
  };

  const loadAlerts = useCallback(async (offset: number, append: boolean) => {
    const seq = ++querySeq.current;
    setMoreBusy(append);
    setBusy(!append);
    try {
      const p: Record<string, string | number> = { limit: ALERT_PAGE, offset, proc };
      if (pipeline) p.pipeline = pipeline;
      if (type) p.type = type;
      if (q) p.q = q;
      if (decision && decision !== 'all') p.decision = decision;
      const f = fromMs(); if (f) p.from = f;
      const r = await api.alerts(settings, p);
      if (seq !== querySeq.current) return;
      if (r.ok) {
        const incoming: AlertRec[] = Array.isArray(r.json?.items) ? r.json.items : [];
        if (append) {
          setItems((prev) => {
            const seen = new Set(prev.map((x) => x.uid));
            const merged = prev.slice();
            for (const item of incoming) {
              if (!seen.has(item.uid)) { seen.add(item.uid); merged.push(item); }
            }
            return merged;
          });
        } else {
          setItems(incoming);
        }
        const nextTotal = Number(r.json?.total) || 0;
        const filterKey = [pipeline, type, proc, decision, range, q].join('|');
        if (filterKeyRef.current === filterKey && nextTotal > lastTotalRef.current) {
          setNewAlert((count) => count + (nextTotal - lastTotalRef.current));
        }
        filterKeyRef.current = filterKey;
        lastTotalRef.current = nextTotal;
        setTotal(nextTotal);
        setErr('');
      } else {
        setErr('查询失败: ' + JSON.stringify(r.json));
      }
      const s = await api.alertsStats(settings, pipeline);
      if (seq === querySeq.current && s.ok) setStats(s.json || {});
    } catch (e: any) {
      if (seq === querySeq.current) setErr('查询异常: ' + (e?.message || e));
    } finally {
      if (seq === querySeq.current) {
        setMoreBusy(false);
        setBusy(false);
      }
    }
  }, [settings, pipeline, type, proc, decision, q, range]);

  const refresh = useCallback(() => loadAlerts(0, false), [loadAlerts]);
  const currentRefresh = useRef(refresh);
  currentRefresh.current = refresh;
  const loadMore = () => loadAlerts(items.length, true);

  useEffect(() => { if (embedded) return; listPipelines(settings).then(setPipes).catch(() => {}); /* eslint-disable-next-line */ }, [settings.baseUrl, settings.token]);
  // 筛选条件改变时立即移除旧记录及操作入口，查询失败也不能操作上一组结果。
  useLayoutEffect(() => {
    setItems([]);
    setTotal(0);
    setStats({});
    setErr('');
    setAckError('');
    setLightbox(null);
    setSelected({});
    setNewAlert(0);
    filterKeyRef.current = '';
    lastTotalRef.current = 0;
    void refresh();
    return () => { ++querySeq.current; };
  }, [refresh]);
  useEffect(() => {
    if (busy || moreBusy || ackBusy || items.length > ALERT_PAGE) return;
    return startPolling(refresh, 8000, false);
  }, [refresh, items.length, busy, moreBusy, ackBusy]);
  useEffect(() => { if (initialPipeline) setPipeline(initialPipeline); }, [initialPipeline]);

  // 筛选条件写入 URL，刷新/分享/前进后退可恢复
  useEffect(() => {
    if (embedded) return;
    const params = new URLSearchParams();
    if (detail) params.set('uid', detail);
    if (pipeline) params.set('pipeline', pipeline);
    if (type) params.set('type', type);
    if (proc !== 'all') params.set('proc', proc);
    if (decision !== 'all') params.set('decision', decision);
    if (range !== 'all') params.set('range', range);
    if (q) params.set('q', q);
    const query = params.toString();
    const next = '#/alerts' + (query ? '?' + query : '');
    if (location.hash !== next) history.replaceState(null, '', next);
  }, [pipeline, type, proc, decision, range, q, detail, embedded]);

  useEffect(() => {
    if (!lightbox) return;
    const previous = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') setLightbox(null); };
    window.addEventListener('keydown', onKey);
    return () => {
      document.body.style.overflow = previous;
      window.removeEventListener('keydown', onKey);
    };
  }, [lightbox]);

  const selectedCount = items.filter((a) => selected[a.uid]).length;
  const allSelected = items.length > 0 && items.every((a) => selected[a.uid]);
  const toggleAll = () => setSelected(allSelected ? {} : Object.fromEntries(items.map((a) => [a.uid, true])));

  const applyStatus = async (uids: string[], status: string) => {
    if (ackBusy || !uids.length) return;
    setAckBusy(true);
    setAckError('');
    const done = new Set<string>();
    const expected = new Map(items.map(a => [a.uid, a.proc || 'new']));
    let conflict = false;
    let reason = '';
    try {
      for (const uid of uids) {
        const previous = expected.get(uid);
        if (!previous) { conflict = true; continue; }
        const response = await api.alertsAck(settings, uid, status, '', '', previous);
        if (response.ok) done.add(uid);
        else if (response.status === 409) conflict = true;
        else reason = response.json?.error || `HTTP ${response.status}`;
      }
    } catch {
      reason = '网络连接失败，请检查连接后重试';
    } finally {
      if (conflict) reason = '告警状态已变化，已保留现有处理结果，请重新核对';
      if (done.size !== uids.length) setAckError(`${uids.length - done.size} 条告警未确认保存成功，${reason}`);
      setSelected(prev => Object.fromEntries(Object.entries(prev).filter(([uid]) => !done.has(uid))));
      setAckBusy(false);
      if (done.size || conflict) currentRefresh.current();
    }
  };
  const doBulk = (status: string) => applyStatus(items.filter(a => selected[a.uid]).map(a => a.uid), status);

  const exportCsv = (onlySelected = false) => {
    const rows = onlySelected ? items.filter((a) => selected[a.uid]) : items;
    if (!rows.length) return;
    const header = ['uid', '时间', '管道', '类型', '级别', '处理', '描述', '判决', '置信度', '模型', '原因', '错误', '已推送', '快照'];
    const lines = [header.map(csvCell).join(',')];
    for (const a of rows) {
      const g = a.post_gate;
      lines.push([
        a.uid,
        a.ts ? new Date(a.ts).toISOString() : '',
        a.pipeline,
        a.type || '',
        a.level || '',
        a.proc || 'new',
        a.description || '',
        g?.decision || '',
        g?.confidence ?? '',
        g?.model || '',
        g?.reason || '',
        g?.error || '',
        g?.pushed ?? '',
        a.snapshot || a.pre_gate?.snapshot || '',
      ].map(csvCell).join(','));
    }
    const blob = new Blob(['\uFEFF' + lines.join('\r\n')], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const stamp = new Date().toISOString().replace(/[-:T]/g, '').slice(0, 12);
    const link = document.createElement('a');
    link.href = url;
    link.download = `alerts-${stamp}.csv`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  return (
    <div className="alerts">
      <div className="al-top">
        {embedded && <a className="btn sm" href={alertsLink(pipeline)}>在告警中心打开</a>}
        <label className="al-check-all" title="全选当前列表">
          <input type="checkbox" checked={allSelected} onChange={toggleAll} disabled={items.length === 0} /> 全选
        </label>
        {!embedded && <select aria-label="筛选管道" value={pipeline} onChange={e => { setDetail(null); setPipeline(e.target.value); }}>
          <option value="">全部管道</option>
          {pipes.map((p) => <option key={p.id} value={p.id}>{p.id}</option>)}
        </select>}
        <select value={type} onChange={e => { setDetail(null); setType(e.target.value); }}>
          <option value="">全部类型</option>
          {Array.from(new Set([...ALERT_TYPES, ...Object.keys(stats.types || {})])).map((t) => (
            <option key={t} value={t}>{TYPE_LABEL[t] || t}</option>
          ))}
        </select>
        <select value={proc} onChange={e => { setDetail(null); setProc(e.target.value); }}>
          <option value="all">全部状态</option>
          <option value="new">未处理</option><option value="ack">已确认</option>
          <option value="dismiss">误报</option><option value="resolve">已解决</option>
        </select>
        <select value={decision} onChange={e => { setDetail(null); setDecision(e.target.value); }}>
          <option value="all">全部判决</option>
          <option value="PUSH">闸门:PUSH</option><option value="HOLD">闸门:HOLD</option>
          <option value="DROP">闸门:DROP</option><option value="PASSTHROUGH">闸门:直通</option>
          <option value="none">无闸门</option>
        </select>
        <select value={range} onChange={e => { setDetail(null); setRange(e.target.value); }}>
          <option value="all">全部时间</option><option value="today">今天</option>
          <option value="7d">近7天</option><option value="30d">近30天</option>
        </select>
        <input className="al-q" placeholder="搜索 描述/类型/管道" value={q} onChange={e => { setDetail(null); setQ(e.target.value); }} />
        <div className="spacer" />
        {newAlert > 0 && (
          <button className="al-new" onClick={() => { setNewAlert(0); refresh(); }} title="有新告警，点击刷新到最新">
            ● 新告警 {newAlert}
          </button>
        )}
        <span className="al-stat">
          未处理 <b style={{ color: 'var(--err)' }}>{stats.new || 0}</b> ·
          已确认 <b style={{ color: 'var(--primary)' }}>{stats.ack || 0}</b> ·
          误报 <b style={{ color: 'var(--muted)' }}>{stats.dismiss || 0}</b> ·
          已解决 <b style={{ color: 'var(--ok)' }}>{stats.resolve || 0}</b> ·
          共 {stats.total || 0}
        </span>
        <button className="btn sm" onClick={() => exportCsv(false)} disabled={items.length === 0 || ackBusy}>导出当前</button>
        <button className="btn sm" onClick={refresh} disabled={busy}>{busy ? '刷新中…' : '刷新'}</button>
      </div>
      {err && <div className="al-err">{err}</div>}
      {ackError && <div className="al-err" role="alert">{ackError}</div>}


      <div className="al-body">
        {busy && items.length === 0 ? (
          <div className="al-empty">查询中…</div>
        ) : items.length === 0 ? (
          <div className="al-empty">{err ? '加载失败，请刷新重试' : '当前筛选条件下无告警记录（有告警且管道含 evidence 节点即自动记录）'}</div>
        ) : items.map((a) => {
          const pr = a.proc || 'new';
          const snap = a.pre_gate?.snapshot || a.snapshot;
          const snapUrl = snap ? api.alertFileUrl(settings, snap) : '';
          const g = a.post_gate;
          const typeLabel = TYPE_LABEL[a.type || ''] || a.type || (a.alert?.alert_type_name as string) || '告警';
          return (
              <div key={a.uid} className={'al-row' + (pr === 'new' ? ' unhandled' : '')}>
                <input
                  className="al-rowchk"
                  type="checkbox"
                  checked={!!selected[a.uid]}
                  onClick={(e) => e.stopPropagation()}
                  onChange={(e) => setSelected((s) => ({ ...s, [a.uid]: e.target.checked }))}
                  aria-label="选择告警"
                />
                {snap && <MediaImg className="al-thumb" url={snapUrl} token={settings.token}
                  onClick={(e) => { e.stopPropagation(); setLightbox({ url: snapUrl, name: snap }); }} />}
                <div className="al-main" onClick={() => setDetail(detail === a.uid ? null : a.uid)}>
                  <div className="al-h">
                    <span className={'al-proc ' + pr}>{PROC_LABEL[pr] || pr}</span>
                    <span className="al-type">{typeLabel}</span>
                    <span className={'al-level ' + (a.level || '')}>{a.level || ''}</span>
                    <span className="al-pipe">{a.pipeline}</span>
                  </div>
                  <div className="al-desc">{a.description || (a.alert?.description as string) || '—'}</div>
                  <div className="al-layers">
                    <span className="al-layer pre">① 触发{a.pre_gate ? '✓' : '（无证据层）'}{snap ? ' · 有快照' : ''}</span>
                    <span className={'al-layer post ' + (g?.decision || 'none')}>
                      ② 闸门{g?.decision ? '：' + g.decision : '：无'}
                      {g && typeof g.confidence === 'number' ? ` · conf ${g.confidence.toFixed(2)}` : ''}
                      {g?.error ? ` · ${g.error}` : ''}
                    </span>
                  </div>
                  <div className="al-time">{a.ts ? new Date(a.ts).toLocaleString('zh-CN', { hour12: false }) : '—'}</div>
                </div>
                <div className="al-acts" onClick={(e) => e.stopPropagation()}>
                  {pr === 'new' && <button className="btn sm" disabled={ackBusy} onClick={() => applyStatus([a.uid], 'ack')}>确认</button>}
                  {pr !== 'dismiss' && <button className="btn sm" disabled={ackBusy} onClick={() => applyStatus([a.uid], 'dismiss')}>误报</button>}
                  {pr !== 'resolve' && <button className="btn sm" disabled={ackBusy} onClick={() => applyStatus([a.uid], 'resolve')}>已解决</button>}
                  {pr !== 'new' && <button className="btn sm ghost" disabled={ackBusy} onClick={() => applyStatus([a.uid], 'new')}>重置</button>}
                </div>
                {detail === a.uid && (
                  <div className="al-detail">
                    <div className="al-detail-grid">
                      <div className="al-detail-card">
                        <div className="al-detail-title">触发信息</div>
                        <div className="al-detail-row"><span>类型</span><b>{typeLabel}</b></div>
                        <div className="al-detail-row"><span>时间</span><b>{a.ts ? new Date(a.ts).toLocaleString('zh-CN', { hour12: false }) : '—'}</b></div>
                        <div className="al-detail-row"><span>管道</span>
                          <a href={detailsLink(a.pipeline)}>{a.pipeline}</a>
                          <a className="btn sm" href={alertsLink(a.pipeline, 'evidence')}>证据库</a>
                        </div>
                        <div className="al-detail-row"><span>处理</span><b>{PROC_LABEL[pr] || pr}</b></div>
                        <div className="al-detail-row"><span>描述</span><b>{a.description || (a.alert?.description as string) || '—'}</b></div>
                        <div className="al-detail-row"><span>证据层</span><b>{a.pre_gate?.triggered ? '已触发' : a.pre_gate ? '未触发' : '无'}</b></div>
                        {snapUrl && (
                          <MediaImg
                            className="al-detail-thumb"
                            url={snapUrl}
                            token={settings.token}
                            alt={snap || 'snapshot'}
                            onClick={() => setLightbox({ url: snapUrl, name: snap || 'snapshot' })}
                          />
                         )}
                        {a.event_clip && <EventClip key={a.event_clip} settings={settings} path={a.event_clip} />}
                      </div>
                      <div className="al-detail-card">
                        <div className="al-detail-title">VLM 闸门</div>
                        <div className="al-detail-row">
                          <span>判决</span>
                          <span className={'al-layer post ' + (g?.decision || 'none')}>{g?.decision || '无'}</span>
                        </div>
                        <div className="al-detail-row"><span>置信度</span><b>{typeof g?.confidence === 'number' ? g.confidence.toFixed(2) : '—'}</b></div>
                        <div className="al-detail-row"><span>模型</span><b>{g?.model || '—'}</b></div>
                        <div className="al-detail-row"><span>延迟</span><b>{typeof g?.latency_ms === 'number' ? `${g.latency_ms} ms` : '—'}</b></div>
                        <div className="al-detail-row"><span>推送</span><b>{g?.pushed ? '已推送' : g?.pushed === false ? '未推送' : '—'}</b></div>
                        <div className="al-detail-row"><span>原因</span><b>{g?.reason || '—'}</b></div>
                        {g?.error && <div className="al-detail-err">{g.error}</div>}
                      </div>
                    </div>
                    <details className="al-raw">
                      <summary>原始 JSON</summary>
                      <pre className="al-json">{JSON.stringify({ uid: a.uid, pre_gate: a.pre_gate, post_gate: a.post_gate, alert: a.alert }, null, 2)}</pre>
                    </details>
                  </div>
                )}
              </div>
            );
        })}
      </div>
      {selectedCount > 0 && (
        <div className="al-bulk">
          <span>已选 <b>{selectedCount}</b> 项</span>
          <button className="btn sm primary" onClick={() => doBulk('ack')} disabled={ackBusy}>确认</button>
          <button className="btn sm" onClick={() => doBulk('dismiss')} disabled={ackBusy}>误报</button>
          <button className="btn sm" onClick={() => doBulk('resolve')} disabled={ackBusy}>已解决</button>
          <button className="btn sm ghost" onClick={() => doBulk('new')} disabled={ackBusy}>重置</button>
          <button className="btn sm" onClick={() => exportCsv(true)} disabled={ackBusy}>导出选中</button>
          <div className="spacer" />
          {ackBusy && <span className="al-bulk-busy">处理中…</span>}
          <button className="btn sm ghost" onClick={() => setSelected({})}>取消选择</button>
        </div>
      )}
      <div className="al-foot">
        <span>显示 {items.length} / {total}</span>
        {items.length < total && (
          <button className="btn sm" onClick={loadMore} disabled={busy || moreBusy}>
            {moreBusy ? '加载中…' : '加载更多'}
          </button>
        )}
        {items.length > ALERT_PAGE ? (
          <span className="al-foot-note">已加载多页，自动刷新已暂停；点「刷新」回到最新</span>
        ) : (
          <span className="al-foot-note">自动刷新 8s</span>
        )}
      </div>
      {lightbox && (
        <div className="al-lightbox" onClick={(e) => { if (e.target === e.currentTarget) setLightbox(null); }}>
          <div className="al-lightbox-inner" role="dialog" aria-modal="true" aria-label="告警快照">
            <button className="al-lightbox-close" onClick={() => setLightbox(null)} aria-label="关闭">×</button>
            <MediaImg className="al-lightbox-img" url={lightbox.url} token={settings.token} alt={lightbox.name} />
            <div className="al-lightbox-name">{lightbox.name}</div>
          </div>
        </div>
      )}
    </div>
  );
}

export function AlertOverview({ stats }: { stats: AlertStats }) {
  const daily = stats.daily || [];
  const types = Object.entries(stats.types || {})
    .sort((a, b) => b[1] - a[1])
    .slice(0, 6);
  if (daily.length === 0 && types.length === 0) return null;
  const max = Math.max(1, ...daily.map((d) => d.count));
  return (
    <div className="al-overview">
      <div className="al-overview-block">
        <div className="al-overview-title">近 7 天告警</div>
        <div className="al-bars">
          {daily.map((d) => (
            <div className="al-bar" key={d.date} title={`${d.date} · ${d.count} 条`}>
              <span style={{ height: `${Math.max(4, (d.count / max) * 100)}%` }} />
              <em>{d.date.slice(5)}</em>
            </div>
          ))}
        </div>
      </div>
      <div className="al-overview-block al-overview-types">
        <div className="al-overview-title">类型分布</div>
        <div className="al-type-chips">
          {types.map(([type, count]) => (
            <span className="al-type-chip" key={type}>{TYPE_LABEL[type] || type}<b>{count}</b></span>
          ))}
          {types.length === 0 && <span className="al-overview-empty">暂无</span>}
        </div>
      </div>
    </div>
  );
}
