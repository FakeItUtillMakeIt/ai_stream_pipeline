import { useEffect, useState } from 'react';
import { api, ApiSettings } from '../api/client';
import { useRuntimeStats } from '../hooks/useRuntimeStats';

export type NavView = 'editor' | 'impl' | 'wall' | 'preview' | 'alerts';

interface HealthState {
  api: boolean;
  hls: boolean;
  rtmp: boolean;
}

function gpuText(mb: number): string {
  return mb >= 1024 ? `${(mb / 1024).toFixed(1)} GB` : `${mb} MB`;
}

export default function GlobalNav({ settings, view, role, onNavigate }: {
  settings: ApiSettings;
  view: NavView;
  role: 'dev' | 'impl' | 'anon' | 'unknown';
  onNavigate: (view: NavView) => void;
}) {
  const [health, setHealth] = useState<HealthState>({ api: false, hls: false, rtmp: false });
  const { system, error } = useRuntimeStats(settings, view === 'impl' ? 2000 : 5000);
  const cpu = Number(system?.process_cpu_percent ?? system?.cpu_percent);
  const gpu = Number(system?.gpu_memory_mb);

  useEffect(() => {
    let alive = true;
    const load = async () => {
      const h = await api.health(settings).catch(() => null);
      if (!alive) return;
      const checks = h?.ok ? (h.json?.checks || {}) : {};
      setHealth({
        api: !!h?.ok,
        hls: !!checks.mediamtx_hls,
        rtmp: !!checks.mediamtx_rtmp,
      });
    };
    let timer: number;
    const poll = async () => {
      await load();
      if (alive) timer = window.setTimeout(poll, 5000);
    };
    void poll();
    return () => { alive = false; window.clearTimeout(timer); };
  }, [settings.baseUrl, settings.token]);

  const pill = (label: string, ok: boolean, title: string) => (
    <span className={'gnav-pill ' + (ok ? 'ok' : 'bad')} title={title}>
      <i />{label}
    </span>
  );

  return (
    <div className="gnav">
      <div className="gnav-brand">AI Stream</div>
      <div className="gnav-tabs">
        {role === 'dev' && (
          <button className={view === 'editor' ? 'on' : ''} onClick={() => onNavigate('editor')}>编辑器</button>
        )}
        <button className={view === 'impl' ? 'on' : ''} onClick={() => onNavigate('impl')}>实施台</button>
        <button className={view === 'wall' ? 'on' : ''} onClick={() => onNavigate('wall')}>大屏</button>
        <button className={view === 'preview' ? 'on' : ''} onClick={() => onNavigate('preview')}>预览</button>
        <button className={view === 'alerts' ? 'on' : ''} onClick={() => onNavigate('alerts')}>告警</button>
      </div>
      <div className="spacer" />
      <div className="gnav-health">
        {pill('API', health.api, '后端 /health')}
        {pill('HLS', health.hls, 'mediamtx HLS 127.0.0.1:8888')}
        {pill('RTMP', health.rtmp, 'mediamtx RTMP 127.0.0.1:1935')}
        <span className="gnav-metric">CPU {!error && Number.isFinite(cpu) ? (cpu / 100).toFixed(1) + ' 核' : '—'}</span>
        <span className="gnav-metric">GPU {!error && gpu >= 0 ? gpuText(gpu) : '—'}</span>
      </div>
      <span className="gnav-role">{role === 'dev' ? '研发' : role === 'impl' ? '实施' : role === 'anon' ? '未授权' : '连接中…'}</span>
    </div>
  );
}
