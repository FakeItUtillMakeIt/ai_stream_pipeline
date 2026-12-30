import { startPolling } from '../api/request';
import type { ResourceSummary } from '../api/resources';
import { streamHealth } from '../api/streamHealth';
import { useEffect, useState } from 'react';
import { ApiSettings, api } from '../api/client';

/**
 * 双平面运行态共享数据层。
 * 单一轮询点消费 /api/v1/metrics 全局负载：
 *   system / pipelines{节点数组，节点带 type} / inference(nodes,batch_workers) / encoder
 * 派生出每路管线的媒体面 FPS、AI 面调度状态与编码器三态，供大屏/实施台复用。
 */

export interface EncoderState {
  hw_used: number;
  hw_limit: number;
  unlimited: boolean;
  hw_pipelines: string[];
  fallback_pipelines: string[];
}

export type EncoderBadge = 'hw' | 'soft-fallback' | 'soft' | 'unknown';

export interface InferNodeStat {
  pipeline: string;
  node: string;
  role: string;
  targetFps: number;
  actualFps: number;
  admittedFps?: number;
  failedCount?: number;
  ingressP95?: number;
  skipFps: number;
}

/** 可达目标同时受输入量与调度预算限制。旧服务只提供预算。 */
export function attainableFps(node: InferNodeStat): number {
  if (node.admittedFps == null) return node.targetFps;
  const input = node.admittedFps + node.skipFps;
  return Math.min(node.targetFps || input, input);
}

export interface PipelineRuntime {
  /** rtmp_sink 节点 FPS；无 sink 节点（纯分析管线）时为 undefined */
  mediaFps?: number;
  stream?: ReturnType<typeof streamHealth>;
  sourceOnline?: boolean;
  sourceFps?: number;
  retries?: number;
  loss?: number;
  latency?: number;
  /** 各调度节点成功完成的推理帧率之和。 */
  aiFps?: number;
  /** 该管线全部受调度节点（检测/姿态/行为…）的调度状态 */
  ai: InferNodeStat[];
  /** 硬件编码徽标三态（未运行 → unknown） */
  encoder: EncoderBadge;
  running: boolean;
}

export interface RuntimeStats {
  encoder?: EncoderState;
  system?: any;
  resources?: ResourceSummary;
  pipelines: Record<string, PipelineRuntime>;
  inferNodes: InferNodeStat[];
  batchWorkers: any[];
  error?: string;
}

const num = (v: unknown): number => {
  const n = typeof v === 'number' ? v : Number(v);
  return Number.isFinite(n) ? n : 0;
};

// 系统 CPU 是整机百分比，进程 CPU 每 100% 才代表一核。缺测和真实的 0 分开显示。
export function validMetric(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0;
}

export function processCpuText(percent: unknown): string {
  return validMetric(percent) ? `${(percent / 100).toFixed(1)} 核` : '—';
}

export function validUtilization(percent: unknown): percent is number {
  return validMetric(percent) && percent <= 100;
}

export function utilizationText(percent: unknown): string {
  return validUtilization(percent) ? `${percent}%` : '—';
}

export function gpuMemoryText(mb: unknown): string {
  if (!validMetric(mb)) return '—';
  return mb >= 1024 ? `${(mb / 1024).toFixed(1)} GiB` : `${mb} MiB`;
}

/** 节点数组里取媒体面 sink 的 FPS；没有 sink 节点返回 undefined（显示“—”而非 0） */
export function pickSinkFps(nodes: any[] | undefined): number | undefined {
  if (!Array.isArray(nodes)) return undefined;
  const sink = nodes.find((n) => n && n.type === 'rtmp_sink');
  if (!sink) return undefined;
  return num(sink.fps);
}

/**
 * 编码器徽标三态：
 * 运行且持有硬编租约 → hw；运行但在降级名单 → soft-fallback；
 * 运行且两者皆非（如主动配置 libx264）→ soft；未运行 → unknown。
 */
export function deriveEncoderBadge(id: string, running: boolean, enc?: EncoderState): EncoderBadge {
  if (!running) return 'unknown';
  if (enc && (enc.hw_pipelines || []).includes(id)) return 'hw';
  if (enc && (enc.fallback_pipelines || []).includes(id)) return 'soft-fallback';
  if (!enc) return 'unknown';   // 旧后端无 encoder 块：不谎称软编
  return 'soft';
}

/**
 * 大屏单元格的编码徽标：停止的管线不显示（metrics 条目在停止后仍残留，
 * 直接取 rt.encoder 会把已释放租约的管线误标“软编”）。
 */
export function wallEncoderBadge(running: boolean, rt?: PipelineRuntime): EncoderBadge | undefined {
  if (!running) return undefined;
  return rt?.encoder ?? 'unknown';
}

/** 纯函数：metrics JSON → 运行态结构（便于测试与复用） */
export function mapMetrics(mt: any): RuntimeStats {
  const out: RuntimeStats = { pipelines: {}, inferNodes: [], batchWorkers: [] };
  if (!mt || typeof mt !== 'object') return out;
  out.system = mt.system;
  out.resources = mt.resources;
  if (mt.encoder && typeof mt.encoder === 'object') {
    out.encoder = {
      hw_used: num(mt.encoder.hw_used),
      hw_limit: num(mt.encoder.hw_limit),
      unlimited: mt.encoder.unlimited === true,
      hw_pipelines: Array.isArray(mt.encoder.hw_pipelines) ? mt.encoder.hw_pipelines : [],
      fallback_pipelines: Array.isArray(mt.encoder.fallback_pipelines) ? mt.encoder.fallback_pipelines : [],
    };
  }
  const infer = mt.inference || {};
  const nodes: InferNodeStat[] = (Array.isArray(infer.nodes) ? infer.nodes : []).map((n: any) => ({
    pipeline: String(n.pipeline ?? ''),
    node: String(n.node ?? ''),
    role: String(n.role ?? 'stream'),
    targetFps: num(n.target_fps),
    actualFps: num(n.actual_fps),
    admittedFps: validMetric(n.admitted_fps) ? n.admitted_fps : undefined,
    failedCount: validMetric(n.failed_count) ? n.failed_count : undefined,
    ingressP95: n.ingress_samples > 0 && validMetric(n.ingress_p95_ms) ? n.ingress_p95_ms : undefined,
    skipFps: num(n.skip_fps),
  }));
  out.inferNodes = nodes;
  out.batchWorkers = Array.isArray(infer.batch_workers) ? infer.batch_workers : [];

  const pipes = mt.pipelines && typeof mt.pipelines === 'object' ? mt.pipelines : {};
  for (const [id, list] of Object.entries(pipes)) {
    const ai = nodes.filter((n) => n.pipeline === id);
    const rows = Array.isArray(list) ? list.filter(Boolean) : [];
    const streams = rows.filter(n => n.type === 'rtsp_source' || n.type === 'rtmp_sink');
    const source = streams.find(n => n.type === 'rtsp_source');
    const total = streams.reduce((s, n) => s + num(n.total_packets), 0);
    const drops = streams.reduce((s, n) => s + num(n.dropped_packets), 0);
    const latencies = rows.map(n => n.avg_latency_ms ?? n.latency_ms?.avg).filter(validMetric);
    out.pipelines[id] = {
      sourceFps: validMetric(source?.fps) ? source.fps : undefined,
      retries: streams.some(n => validMetric(n.reconnect_attempts))
        ? streams.reduce((s, n) => s + num(n.reconnect_attempts), 0) : undefined,
      loss: total + drops > 0 ? 100 * drops / (total + drops) : undefined,
      latency: latencies.length ? Math.max(...latencies) : undefined,
      stream: streamHealth(list),
      sourceOnline: Array.isArray(list)
        ? streamHealth(list.filter(n => n?.type === 'rtsp_source'))?.ok : undefined,
      mediaFps: pickSinkFps(list as any[]),
      aiFps: ai.length ? ai.reduce((s, n) => s + n.actualFps, 0) : undefined,
      ai,
      encoder: deriveEncoderBadge(id, true, out.encoder),
      running: true,
    };
  }
  // 调度快照里存在但 metrics 管道缺席（如刚停止）：不产出运行态条目；
  // 调用方结合 pipeline/list 的 running 状态给未运行管线打 unknown 徽标。
  return out;
}

// 模块级共享轮询：多个组件挂载同一 settings 时只开一个定时器。
type Listener = (s: RuntimeStats) => void;
interface SharedPoll { stop: () => void; subs: Set<Listener>; last: RuntimeStats }
const pollers = new Map<string, SharedPoll>();

async function fetchInto(poll: SharedPoll, settings: ApiSettings) {
  try {
    const r = await api.metrics(settings);
    poll.last = r.ok ? mapMetrics(r.json) : { pipelines: {}, inferNodes: [], batchWorkers: [], error: 'metrics 请求失败' };
  } catch {
    poll.last = { pipelines: {}, inferNodes: [], batchWorkers: [], error: 'metrics 请求异常' };
  }
  poll.subs.forEach(fn => fn(poll.last));
}

export function useRuntimeStats(s: ApiSettings, intervalMs = 2000): RuntimeStats {
  const key = `${s.baseUrl}|${s.token}`;
  const [stats, setStats] = useState<RuntimeStats>({ pipelines: {}, inferNodes: [], batchWorkers: [] });

  useEffect(() => {
    let poll = pollers.get(key);
    if (!poll) {
      const shared: SharedPoll = { stop: () => {}, subs: new Set(), last: { pipelines: {}, inferNodes: [], batchWorkers: [] } };
      shared.stop = startPolling(() => fetchInto(shared, s), intervalMs);
      poll = shared;
      pollers.set(key, poll);
    }
    poll.subs.add(setStats);
    setStats(poll.last);
    const p = poll;
    return () => {
      p.subs.delete(setStats);
      if (p.subs.size === 0) {
        p.stop();
        pollers.delete(key);
      }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, intervalMs]);

  return stats;
}
