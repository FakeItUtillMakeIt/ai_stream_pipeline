import { useEffect, useRef, useState } from 'react';
import type { MouseEventHandler, RefObject } from 'react';
import Hls from 'hls.js';

export type LivePlayerStatus = 'idle' | 'connecting' | 'playing' | 'paused' | 'ended' | 'error';
export interface LivePlayerMeta {
  width: number;
  height: number;
  bitrateKbps: number | null;
}

const WAITING_STATUS_DELAY_MS = 1400;

// 实时预览播放器：HLS(.m3u8) 用 hls.js，原生 mp4/webm 用 <video>，其余提示
// 网络/清单致命错误时自动重试（流刚启动时清单可能还没生成），避免一挂载就"无信号"卡死
export function LivePlayer({ url, compact = false, onStatus, onMeta, lowLatency = true, videoRef }: {
  url: string; compact?: boolean; onStatus?: (status: LivePlayerStatus) => void;
  onMeta?: (meta: LivePlayerMeta) => void; lowLatency?: boolean; videoRef?: RefObject<HTMLVideoElement>;
}) {
  const localRef = useRef<HTMLVideoElement>(null);
  const ref = videoRef || localRef;
  // 相对地址由浏览器按当前 origin（http_server 8080）解析；
  // /live/* 由 http_server 反向代理到 mediamtx 8888，无需再拼端口。
  const srcUrl = url;
  const [error, setError] = useState('');
  const [hidden, setHidden] = useState(() => document.hidden);
  useEffect(() => {
    const update = () => setHidden(document.hidden);
    document.addEventListener('visibilitychange', update);
    return () => document.removeEventListener('visibilitychange', update);
  }, []);
  const isHls = /\.m3u8(?:[?#]|$)/i.test(srcUrl);
  const suspend = hidden && (isHls || compact);
  const [reload, setReload] = useState(0);
  const retries = useRef(0);
  const statusRef = useRef(onStatus);
  statusRef.current = onStatus;
  const metaRef = useRef(onMeta);
  metaRef.current = onMeta;
  useEffect(() => { retries.current = 0; }, [url, lowLatency]);
  useEffect(() => {
    const v = ref.current; setError('');
    if (!v || !srcUrl) return;
    // 页面隐藏时卸载直播实例，重新可见时从直播边缘加载。
    if (suspend) {
      statusRef.current?.('idle');
      return;
    }
    statusRef.current?.('connecting');
    let hls: Hls | null = null;
    let retryTimer: number | undefined;
    let stallTimer: number | undefined;
    let waitingStatusTimer: number | undefined;
    let disposed = false;
    let recoveringMedia = false;
    let hasPlayed = false;
    const clearWaitingStatus = () => {
      window.clearTimeout(waitingStatusTimer);
      waitingStatusTimer = undefined;
    };
    const reconnect = () => {
      if (!disposed) {
        clearWaitingStatus();
        setReload(n => n + 1);
      }
    };
    const online = () => {
      retries.current = 0;
      reconnect();
    };
    const reportMeta = () => {
      if (!v) return;
      const level = hls?.levels?.[0];
      metaRef.current?.({
        width: v.videoWidth || 0,
        height: v.videoHeight || 0,
        bitrateKbps: level?.bitrate ? Math.round(level.bitrate / 1000) : null,
      });
    };
    const clearStall = () => {
      window.clearTimeout(stallTimer);
      stallTimer = undefined;
    };
    const onWaiting = () => {
      if (v.paused || v.ended || v.error) return;
      // HLS 切分片时常见瞬时 waiting；确认持续等待后再切到 connecting，避免状态闪烁。
      if (hasPlayed && waitingStatusTimer === undefined) {
        waitingStatusTimer = window.setTimeout(() => {
          waitingStatusTimer = undefined;
          if (!disposed && !v.paused && !v.ended && !v.error) statusRef.current?.('connecting');
        }, WAITING_STATUS_DELAY_MS);
      }
      if (!isHls || stallTimer !== undefined) return;
      stallTimer = window.setTimeout(reconnect, 15000);
    };
    const onPause = () => {
      clearStall();
      clearWaitingStatus();
      if (!v.error && retryTimer === undefined) statusRef.current?.(v.ended ? 'ended' : 'paused');
    };
    const onPlaying = () => {
      clearStall();
      clearWaitingStatus();
      retries.current = 0;
      recoveringMedia = false;
      hasPlayed = true;
      setError('');
      statusRef.current?.('playing');
      reportMeta();
    };
    const onVideoError = () => {
      clearStall();
      clearWaitingStatus();
      statusRef.current?.('error');
    };
    const onLoadedMeta = () => reportMeta();
    v.addEventListener('playing', onPlaying);
    v.addEventListener('pause', onPause);
    v.addEventListener('ended', onPause);
    v.addEventListener('waiting', onWaiting);
    v.addEventListener('error', onVideoError);
    v.addEventListener('loadedmetadata', onLoadedMeta);
    if (isHls && Hls.isSupported()) {
      // 大屏持续播放时限制已播分片的驻留时间，避免多路缓存随运行时间增长。
      hls = new Hls({ lowLatencyMode: lowLatency, enableWorker: true, backBufferLength: 30 });
      window.addEventListener('online', online);
      hls.loadSource(srcUrl);
      hls.attachMedia(v);
      hls.on(Hls.Events.MANIFEST_PARSED, () => {
        v.play().catch(() => { /* 自动播放可能被拦 */ });
        reportMeta();
      });
      hls.on(Hls.Events.LEVEL_SWITCHED, reportMeta);
      hls.on(Hls.Events.ERROR, (_e, data) => {
        if (disposed || !data.fatal || retryTimer !== undefined) return;
        clearStall();
        clearWaitingStatus();
        // 短暂断流快速重试。长时间离线后逐步延长间隔，减少媒体服务的请求量。
        if (data.type === Hls.ErrorTypes.NETWORK_ERROR || data.type === Hls.ErrorTypes.OTHER_ERROR) {
          const attempt = ++retries.current;
          const delay = attempt <= 8 ? 2500 : Math.min(60000, 5000 * 2 ** Math.min(attempt - 9, 4));
          retryTimer = window.setTimeout(reconnect, delay);
          hls?.destroy();
          hls = null;
          statusRef.current?.(attempt <= 8 ? 'connecting' : 'error');
          if (attempt > 8) setError(`直播暂不可用，${delay / 1000} 秒后重试`);
          return;
        }
        if (data.type === Hls.ErrorTypes.MEDIA_ERROR && !recoveringMedia) {
          recoveringMedia = true;
          statusRef.current?.('connecting');
          hls?.recoverMediaError();
          return;
        }
        let msg = `HLS ${data.type}/${data.details}`;
        if (data.type === Hls.ErrorTypes.MEDIA_ERROR) msg += '（媒体错误，自动恢复失败）';
        setError(msg);
        statusRef.current?.('error');
      });
    } else if (/\.(mp4|webm|ogg)(?:[?#]|$)/i.test(url) || (isHls && v.canPlayType('application/vnd.apple.mpegurl'))) {
      v.src = url; v.play().catch(() => {});
    } else {
      setError('无法播放该地址：预览目前支持 HLS(.m3u8) 与 mp4/webm。');
      statusRef.current?.('error');
    }
    return () => {
      disposed = true;
      window.removeEventListener('online', online);
      clearStall();
      clearWaitingStatus();
      v.removeEventListener('playing', onPlaying);
      v.removeEventListener('pause', onPause);
      v.removeEventListener('ended', onPause);
      v.removeEventListener('waiting', onWaiting);
      v.removeEventListener('error', onVideoError);
      v.removeEventListener('loadedmetadata', onLoadedMeta);
      if (retryTimer !== undefined) clearTimeout(retryTimer);
      hls?.destroy();
      v.removeAttribute('src');
      v.load();
    };
  }, [url, reload, lowLatency, suspend, compact]);
  if (!url) return <div className="pv-empty">该管道未配置 play_url（在 sink 节点填"播放地址"）</div>;
  if (compact) {
    return (
      <div className="pcv-live">
        {error && <div className="pcv-err">无信号</div>}
        <video ref={ref} autoPlay muted playsInline className="pcv-video" />
      </div>
    );
  }
  return (
    <div className="pv-player">
      {error && <div className="pv-play-err">{error}</div>}
      <video ref={ref} controls autoPlay muted playsInline className="pv-video" />
    </div>
  );
}

// 用 fetch + Authorization 拉取受保护图片为 Blob URL（<img> 无法带 Authorization 头；
// 证据视频优先走 StreamVideo 的 Range 流式播放，失败时再回退到这里）。
export function useAuthBlobUrl(url: string, token: string): string {
  const [obj, setObj] = useState('');
  useEffect(() => {
    let alive = true; let created = '';
    setObj('');
    if (!url) return;
    fetch(url, { headers: token ? { Authorization: 'Bearer ' + token } : {} })
      .then((r) => (r.ok ? r.blob() : Promise.reject(new Error('HTTP ' + r.status))))
      .then((b) => { if (!alive) return; created = URL.createObjectURL(b); setObj(created); })
      .catch(() => { /* 失败则保持空 */ });
    return () => { alive = false; if (created) URL.revokeObjectURL(created); };
  }, [url, token]);
  return obj;
}

export function MediaImg({ url, token, className, alt, onClick }: {
  url: string; token: string; className?: string; alt?: string; onClick?: MouseEventHandler<HTMLElement>;
}) {
  const u = useAuthBlobUrl(url, token);
  if (!u) return <div className={className} style={{ background: '#000' }} onClick={onClick} />;
  return <img className={className} src={u} alt={alt || ''} onClick={onClick} />;
}

export function MediaVideo({ url, token, className }: {
  url: string; token: string; className?: string;
}) {
  const u = useAuthBlobUrl(url, token);
  if (!u) return <div className={className} style={{ background: '#000', minHeight: 60 }} />;
  return <video className={className} src={u} controls autoPlay muted playsInline />;
}

// 直接带 ?t=<token> 播放，走后端 Range/流式响应，适合较长的证据视频；
// 后端对 evidence/file 与 alerts/file 的 GET 允许查询参数鉴权。
export function StreamVideo({ url, token, className }: {
  url: string; token: string; className?: string;
}) {
  const [fallback, setFallback] = useState(false);
  if (fallback) return <MediaVideo className={className} url={url} token={token} />;
  const src = token
    ? `${url}${url.includes('?') ? '&' : '?'}t=${encodeURIComponent(token)}`
    : url;
  return (
    <video
      className={className}
      src={src}
      controls
      autoPlay
      muted
      playsInline
      onError={() => setFallback(true)}
    />
  );
}
