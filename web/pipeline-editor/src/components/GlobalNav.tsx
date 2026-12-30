import { startPolling } from '../api/request';
import ResourceTrends from './ResourceTrends';
import { useEffect, useState } from 'react';
import { api, ApiSettings, recoveryNotice } from '../api/client';
import { gpuMemoryText, processCpuText, useRuntimeStats } from '../hooks/useRuntimeStats';

import type { NavView } from '../api/navigation';

interface HealthState {
  recovery?: ReturnType<typeof recoveryNotice>;
  storageFailed?: boolean;
  api: boolean;
  hls: boolean;
  rtmp: boolean;
}

export default function GlobalNav({ settings, view, role, onNavigate }: {
  settings: ApiSettings;
  view: NavView;
  role: 'dev' | 'impl' | 'anon' | 'unknown';
  onNavigate: (view: NavView) => void;
}) {
  const [health, setHealth] = useState<HealthState>({ api: false, hls: false, rtmp: false });
  const { system, resources, error } = useRuntimeStats(settings, view === 'impl' ? 2000 : 5000);

  useEffect(() => {
    let alive = true;
    const load = async () => {
      const h = await api.health(settings).catch(() => null);
      if (!alive) return;
      const checks = h?.ok ? (h.json?.checks || {}) : {};
      setHealth({
        api: !!h?.ok,
        recovery: recoveryNotice(h?.json),
        storageFailed: h?.json?.alert_storage?.ok === false,
        hls: !!checks.mediamtx_hls,
        rtmp: !!checks.mediamtx_rtmp,
      });
    };
    const stop = startPolling(load, 5000);
    return () => { alive = false; stop(); };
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
          <button className={view === 'editor' ? 'on' : ''} onClick={() => onNavigate('editor')}>流程编辑器</button>
        )}
        <button className={view === 'impl' ? 'on' : ''} onClick={() => onNavigate('impl')}>实施台</button>
        <button className={view === 'wall' ? 'on' : ''} onClick={() => onNavigate('wall')}>监控大屏</button>
        <button className={view === 'alerts' ? 'on' : ''} onClick={() => onNavigate('alerts')}>告警中心</button>
      </div>
      <div className="spacer" />
      <ResourceTrends settings={settings} summary={resources} />
      <div className="gnav-health">
        {pill('API', health.api, '后端 /health')}
        {health.recovery && pill(health.recovery.label, false, health.recovery.detail)}
        {health.storageFailed && pill('告警存储异常', false, '请检查磁盘空间、状态目录写入权限及服务日志')}
        {pill('HLS', health.hls, 'mediamtx HLS 127.0.0.1:8888')}
        {pill('RTMP', health.rtmp, 'mediamtx RTMP 127.0.0.1:1935')}
        <span className="gnav-metric" title="后端进程 CPU 占用">进程 CPU {error ? '—' : processCpuText(system?.process_cpu_percent)}</span>
        <span className="gnav-metric" title="优先使用进程 NvMap 数据，缺失时使用 CUDA 设备总占用">显存 {error ? '—' : gpuMemoryText(system?.gpu_memory_mb)}</span>
      </div>
      <span className="gnav-role">{role === 'dev' ? '研发' : role === 'impl' ? '实施' : role === 'anon' ? '未授权' : '连接中…'}</span>
    </div>
  );
}
