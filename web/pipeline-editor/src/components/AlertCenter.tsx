import { useEffect, useState } from 'react';
import { api, ApiSettings, listPipelines, PipelineInfo } from '../api/client';
import { alertsLink, parseRoute } from '../api/navigation';
import { startPolling } from '../api/request';
import AlertsView, { AlertOverview, AlertStats } from './AlertsView';
import EvidenceLibrary from './EvidenceLibrary';

const tabs = [['records', '告警记录'], ['evidence', '证据库'], ['stats', '统计分析']] as const;

export default function AlertCenter({ settings, route, onSelectionChange }: {
  settings: ApiSettings; route: ReturnType<typeof parseRoute>;
  onSelectionChange: (pipeline: string, uid?: string) => void;
}) {
  const [pipes, setPipes] = useState<PipelineInfo[]>([]);
  const [error, setError] = useState(false);
  const [target, setTarget] = useState(route.pipeline);
  const { center } = route;
  const pipeline = route.pipeline || (center === 'evidence' ? pipes[0]?.id || '' : '');
  useEffect(() => {
    if (center === 'records') return;
    let alive = true;
    const stop = startPolling(async () => {
      try {
        const list = await listPipelines(settings);
        if (alive) { setPipes(list); setError(false); }
      } catch { if (alive) setError(true); }
    }, 15000);
    return () => { alive = false; stop(); };
  }, [center, settings]);
  useEffect(() => {
    if (center === 'records') return;
    onSelectionChange(pipeline);
    if (center === 'evidence' && pipeline && !route.pipeline)
      location.replace(alertsLink(pipeline, 'evidence'));
  }, [center, route.pipeline, pipeline, onSelectionChange]);

  return <section className="alert-center">
    <header className="center-head">
      <h2>告警中心</h2>
      <nav aria-label="告警中心分区">{tabs.map(([tab, label]) =>
        <a key={tab} aria-current={center === tab ? 'page' : undefined}
          href={alertsLink(center === 'records' ? target : pipeline, tab)}>{label}</a>)}</nav>
      {center !== 'records' && <select aria-label="选择管道" value={pipeline}
        onChange={e => { location.hash = alertsLink(e.target.value, center); }}>
        {center === 'stats' && <option value="">全部管道</option>}
        {pipeline && !pipes.some(p => p.id === pipeline) && <option value={pipeline}>{pipeline}</option>}
        {pipes.map(p => <option key={p.id} value={p.id}>{p.id}</option>)}
      </select>}
    </header>
    {error && <p role="alert">设备列表暂时不可用，正在重试</p>}
    {center === 'records' && <AlertsView settings={settings}
      onSelectionChange={(id, uid) => { setTarget(id); onSelectionChange(id, uid); }} />}
    {center === 'evidence' && (pipeline
      ? <EvidenceLibrary key={pipeline} sel={pipeline} settings={settings} />
      : <div className="impl-empty">尚无可查看证据的管道</div>)}
    {center === 'stats' && <Statistics settings={settings} pipeline={pipeline} />}
  </section>;
}

function Statistics({ settings, pipeline }: { settings: ApiSettings; pipeline: string }) {
  const [stats, setStats] = useState<AlertStats>();
  const [rank, setRank] = useState<[string, number][]>();
  const [error, setError] = useState(false);
  useEffect(() => {
    let alive = true;
    const stop = startPolling(async () => {
      const [s, recent] = await Promise.all([
        api.alertsStats(settings, pipeline).catch(() => null),
        pipeline ? null : api.alertsRecent(settings).catch(() => null),
      ]);
      if (!alive) return;
      setError(!s?.ok || !s.json);
      if (s?.ok && s.json) setStats(s.json);
      setRank(recent?.ok && recent.json ? Object.keys(recent.json)
        .map((id): [string, number] => [id, Number(recent.json[id]?.count24h)])
        .filter(([, count]) => count > 0).sort((a, b) => b[1] - a[1]) : undefined);
    }, 15000);
    return () => { alive = false; stop(); };
  }, [settings, pipeline]);
  const total = stats?.total || 0;
  return <div className="stats-body">
    {error && <p role="alert">统计更新失败，正在重试</p>}
    {!stats && !error && <p>正在加载统计…</p>}
    {stats && <>
      <h3>告警处理情况 <small>按全部设备最近 500 条记录筛选</small></h3>
      <div className="overview-strip">
        <div><span>告警总数</span><strong>{total}</strong></div>
        <div><span>未处理</span><strong>{stats.new ?? 0}</strong></div>
        <div><span>已确认 / 已解决</span><strong>{stats.ack ?? 0} / {stats.resolve ?? 0}</strong></div>
        <div><span>误报占比 · 误报数 / 总数</span><strong>{total ? ((stats.dismiss || 0) * 100 / total).toFixed(1) + '%' : '—'}</strong></div>
      </div>
      <AlertOverview stats={stats} />
    </>}
    {!pipeline && <section className="ranking"><h3>设备告警排行 <small>近 24 小时</small></h3>
      {!rank ? '暂无排行数据' : !rank.length ? '近 24 小时暂无告警' : rank.map(([id, count], index) =>
        <a key={id} href={alertsLink(id)}><span>{index + 1}</span><b>{id}</b>
          <meter min={0} max={rank[0][1]} value={count} /><strong>{count} 条</strong></a>)}
    </section>}
  </div>;
}
