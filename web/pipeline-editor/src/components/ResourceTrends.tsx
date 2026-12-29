import { useEffect, useRef, useState } from 'react';
import { api, ApiSettings } from '../api/client';
import { startPolling } from '../api/request';
import { keys, resourceNames, ResourceSummary, Sample, series } from '../api/resources';
import './resourceTrends.css';

function clock(ms: number) {
  return new Date(ms).toLocaleTimeString('zh-CN', { hour12: false });
}

export default function ResourceTrends({ settings, summary }: {
  settings: ApiSettings; summary?: ResourceSummary;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [open, setOpen] = useState(false);
  const [minutes, setMinutes] = useState(15);
  const [samples, setSamples] = useState<Sample[]>([]);
  const [error, setError] = useState('');
  const warnings = keys.filter(k => summary?.[k]?.since_ms);
  useEffect(() => {
    if (!open) return;
    let alive = true;
    setSamples([]);
    setError('');
    const stop = startPolling(async () => {
      const r = await api.resourceHistory(settings, minutes).catch(() => null);
      if (!alive) return;
      if (!r?.ok || !Array.isArray(r.json?.samples)) {
        setError(r?.status === 404 ? '当前后端未提供资源历史' : '历史数据加载失败，正在重试');
        return;
      }
      setSamples(r.json.samples.filter((s: Sample) => Number.isFinite(s?.timestamp_ms)));
      setError('');
    }, 10000);
    return () => { alive = false; stop(); };
  }, [open, minutes, settings.baseUrl, settings.token]);

  return <>
    <button className={'resource-trigger' + (warnings.length ? ' warning' : '')}
      onClick={() => { dialog.current?.showModal(); setOpen(true); }}
      aria-haspopup="dialog" title={warnings.map(k => resourceNames[k]).join('、')}>
      资源趋势{warnings.length > 0 && <span role="status"> · {warnings.length} 项预警</span>}
    </button>
    <dialog className="resource-dialog" ref={dialog} onClose={() => setOpen(false)} aria-label="资源趋势">
      <header>
        <strong>资源趋势</strong>
        <div>{[5, 15, 60].map(m => <button key={m} className="btn sm"
          aria-pressed={minutes === m} onClick={() => setMinutes(m)}>{m} 分钟</button>)}</div>
        <button className="btn sm" onClick={() => dialog.current?.close()}>关闭</button>
      </header>
      {open && <>
        <p>服务端每 5 秒采样 · 仅保留最近一小时 · 虚线为预警阈值</p>
        {!summary && <p role="status">当前资源指标不可用</p>}
        {error && <p role="alert">{error}</p>}
        {!samples.length && !error && <p>等待采样…</p>}
        {samples.length > 0 && <>
          {keys.map(k => {
            const trend = series(samples, k);
            const row = summary?.[k];
            const limit = row?.limit;
            return <section key={k} className={row?.since_ms ? 'warning' : ''}>
              <div>
                <strong>{resourceNames[k]}</strong>
                <b>{row?.current == null ? '—' : row.current + '%'}</b>
                {limit != null && <span>{limit ? `阈值 ${limit}%` : '预警关闭'}</span>}
                {row?.since_ms && <span>持续预警 · {clock(row.since_ms)} 起</span>}
                {trend && <small>均值 {trend.avg}%　峰值 {trend.peak}%　{trend.count} 点</small>}
              </div>
              {trend ? <svg viewBox="0 -3 600 106" preserveAspectRatio="none" role="img"
                aria-label={resourceNames[k] + '趋势，纵轴 0 至 100%'} >
                {!!limit && <path d={`M0 ${100 - limit}h600`} stroke="var(--warn)" strokeDasharray="5 5" />}
                <path d={trend.path} fill="none" stroke="currentColor" strokeWidth="2"
                  strokeLinecap="round" vectorEffect="non-scaling-stroke" />
              </svg> : <small>暂无有效采样</small>}
            </section>;
          })}
          <footer><span>{clock(samples[0].timestamp_ms)}</span><span>{clock(samples[samples.length - 1].timestamp_ms)}</span></footer>
        </>}
      </>}
    </dialog>
  </>;
}
