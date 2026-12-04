import { useCallback, useEffect, useRef, useState } from 'react';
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
  skipFps: number;
}

export interface PipelineRuntime {
  /** rtmp_sink 节点 FPS；无 sink 节点（纯分析管线）时为 undefined */
  mediaFps?: number;
  /** 实际 AI 推理 FPS：推理节点 metrics 之和（调度器 actual_fps 是合批
   *  worker 吞吐，跨路归因会虚高，不能当单路实际速率）；无推理节点 undefined */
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
  pipelines: Record<string, PipelineRuntime>;
  inferNodes: InferNodeStat[];
  batchWorkers: any[];
  error?: string;
}

const num = (v: unknown): number => {
  const n = typeof v === 'number' ? v : Number(v);
  return Number.isFinite(n) ? n : 0;
};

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
    skipFps: num(n.skip_fps),
  }));
  out.inferNodes = nodes;
  out.batchWorkers = Array.isArray(infer.batch_workers) ? infer.batch_workers : [];

  const pipes = mt.pipelines && typeof mt.pipelines === 'object' ? mt.pipelines : {};
  const INFER_TYPES = new Set(['detection_infer', 'pose_infer', 'action_recognition_videomae', 'relation_recognition']);
  for (const [id, list] of Object.entries(pipes)) {
    const ai = nodes.filter((n) => n.pipeline === id);
    const inferFps = (Array.isArray(list) ? list : [])
      .filter((n: any) => n && INFER_TYPES.has(n.type))
      .map((n: any) => num(n.fps));
    out.pipelines[id] = {
      mediaFps: pickSinkFps(list as any[]),
      aiFps: inferFps.length ? inferFps.reduce((a: number, b: number) => a + b, 0) : undefined,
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
interface SharedPoll { timer: number; subs: Set<Listener>; last: RuntimeStats }
const pollers = new Map<string, SharedPoll>();

function fetchInto(key: string, settings: ApiSettings) {
  const poll = pollers.get(key);
  if (!poll) return;
  api.metrics(settings)
    .then((r) => {
      const stats = r.ok ? mapMetrics(r.json) : { pipelines: {}, inferNodes: [], batchWorkers: [], error: 'metrics 请求失败' };
      poll.last = stats;
      poll.subs.forEach((fn) => fn(stats));
    })
    .catch(() => {
      poll.subs.forEach((fn) => fn({ ...poll.last, error: 'metrics 请求异常' }));
    });
}

export function useRuntimeStats(s: ApiSettings, intervalMs = 2000): RuntimeStats {
  const key = `${s.baseUrl}|${s.token}`;
  const [stats, setStats] = useState<RuntimeStats>({ pipelines: {}, inferNodes: [], batchWorkers: [] });
  const lastRef = useRef<RuntimeStats | null>(null);

  useEffect(() => {
    let poll = pollers.get(key);
    if (!poll) {
      poll = { timer: window.setInterval(() => fetchInto(key, s), intervalMs), subs: new Set(), last: { pipelines: {}, inferNodes: [], batchWorkers: [] } };
      pollers.set(key, poll);
      fetchInto(key, s);
    }
    const listener: Listener = (st) => { lastRef.current = st; setStats(st); };
    poll.subs.add(listener);
    if (lastRef.current) setStats(lastRef.current);
    const p = poll;
    return () => {
      p.subs.delete(listener);
      if (p.subs.size === 0) {
        window.clearInterval(p.timer);
        pollers.delete(key);
      }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, intervalMs]);

  return stats;
}
