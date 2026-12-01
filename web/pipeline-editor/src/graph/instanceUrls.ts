// 模板实例化: 为每条新 pipeline 生成独立的推流/HLS 地址，避免多路共用同一
// mediamtx stream key 导致实施台/大屏所有预览显示同一个视频。
import { PipelineDoc } from '../types';

export function streamKeyForInstance(instanceId: string): string {
  const key = instanceId
    .trim()
    .replace(/[^A-Za-z0-9._-]+/g, '_')
    .replace(/^[._-]+|[._-]+$/g, '');
  return key || 'stream';
}

export function rewriteRtmpOutputUrl(url: string, streamKey: string): string {
  const match = /^(rtmp:\/\/[^/]+)(\/.*)?$/i.exec(url);
  if (!match) return url;

  const parts = (match[2] || '').split('/').filter(Boolean);
  if (parts.length === 0) {
    return `${match[1]}/live/${streamKey}`;
  }
  parts[parts.length - 1] = streamKey;
  return `${match[1]}/${parts.join('/')}`;
}

export function rewritePlayUrl(url: string, streamKey: string): string {
  // 支持相对/绝对 HLS: /live/<key>/index.m3u8、http://host:8888/live/<key>/...
  return url.replace(/(\/(?:live|hls)\/)[^/?#]+(?=\/|$)/i, `$1${streamKey}`);
}

// 就地修改一个 pipeline doc。调用方应传入 clone，避免污染模板/当前编辑草稿。
export function ensureInstanceSinkUrls(doc: PipelineDoc, instanceId: string): PipelineDoc {
  const streamKey = streamKeyForInstance(instanceId);
  for (const node of doc.graph.nodes) {
    if (node.type !== 'rtmp_sink') continue;
    const params = node.params as Record<string, unknown>;
    if (typeof params.output_url === 'string') {
      params.output_url = rewriteRtmpOutputUrl(params.output_url, streamKey);
    }
    if (typeof params.play_url === 'string') {
      params.play_url = rewritePlayUrl(params.play_url, streamKey);
    }
  }
  return doc;
}
