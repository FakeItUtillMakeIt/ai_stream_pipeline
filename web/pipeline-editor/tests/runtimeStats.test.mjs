import { build } from 'esbuild';
import { createRequire } from 'module';
import assert from 'assert';

await build({
  entryPoints: ['src/hooks/useRuntimeStats.ts'],
  bundle: true,
  platform: 'node',
  format: 'cjs',
  outfile: '/tmp/opencode/runtimeStats.test.cjs',
  logLevel: 'silent',
});

const require = createRequire(import.meta.url);
const { pickSinkFps, deriveEncoderBadge, mapMetrics, wallEncoderBadge } = require('/tmp/opencode/runtimeStats.test.cjs');

// --- pickSinkFps：只认 type==='rtmp_sink'；无 sink → undefined（“—”而非 0）
assert.strictEqual(pickSinkFps([{ node_name: 'draw1', type: 'osd_draw', fps: 25 }, { node_name: 'sink1', type: 'rtmp_sink', fps: 24.7 }]), 24.7);
assert.strictEqual(pickSinkFps([{ node_name: 'infer1', type: 'detection_infer', fps: 5 }]), undefined);
assert.strictEqual(pickSinkFps(undefined), undefined);
// 老后端无 type 字段：不误认任何节点
assert.strictEqual(pickSinkFps([{ node_name: 'sink1', fps: 25 }]), undefined);
// 非数值 fps 容错为 0，不抛
assert.strictEqual(pickSinkFps([{ node_name: 'sink1', type: 'rtmp_sink', fps: null }]), 0);

// --- deriveEncoderBadge：三态 + 未运行 unknown
const enc = { hw_used: 1, hw_limit: 12, unlimited: false, hw_pipelines: ['a'], fallback_pipelines: ['b'] };
assert.strictEqual(deriveEncoderBadge('a', true, enc), 'hw');
assert.strictEqual(deriveEncoderBadge('b', true, enc), 'soft-fallback');
assert.strictEqual(deriveEncoderBadge('c', true, enc), 'soft');   // 主动配置 libx264 不误标 NVENC
assert.strictEqual(deriveEncoderBadge('a', false, enc), 'unknown');
assert.strictEqual(deriveEncoderBadge('a', true, undefined), 'soft'); // encoder 缺失（旧后端）不崩

// --- mapMetrics：整链装配
const mt = {
  system: { gpu_util_percent: 55 },
  encoder: enc,
  inference: {
    nodes: [
      { pipeline: 'a', node: 'infer1', role: 'stream', target_fps: 6, actual_fps: 5.9, skip_fps: 19, },
      { pipeline: 'c', node: 'infer1', role: 'analyze', target_fps: 0.01, actual_fps: 0, skip_fps: 25 },
    ],
    batch_workers: [{ model: 'yolo', queue_depth: 2, max_batch: 8, active_clients: 3, effective_wait_ms: 25 }],
  },
  pipelines: {
    a: [{ node_name: 'sink1', type: 'rtmp_sink', fps: 25 }],
    c: [{ node_name: 'draw1', type: 'osd_draw', fps: 20 }],
  },
};
const st = mapMetrics(mt);
assert.strictEqual(st.system.gpu_util_percent, 55);
assert.strictEqual(st.encoder.hw_used, 1);
assert.strictEqual(st.inferNodes.length, 2);
assert.strictEqual(st.batchWorkers.length, 1);
assert.strictEqual(st.pipelines.a.mediaFps, 25);
assert.strictEqual(st.pipelines.a.encoder, 'hw');
assert.strictEqual(st.pipelines.a.ai.length, 1);
assert.strictEqual(st.pipelines.a.ai[0].role, 'stream');
assert.strictEqual(st.pipelines.c.mediaFps, undefined);   // 无 sink 管线不假造 0
assert.strictEqual(st.pipelines.c.encoder, 'soft');
// 空/坏输入不崩
assert.deepStrictEqual(mapMetrics(null).pipelines, {});
assert.deepStrictEqual(mapMetrics({}).inferNodes, []);

// --- wallEncoderBadge：停止的管线不得显示编码徽标（metrics 条目在停止后仍残留）
const rtHw = { mediaFps: 25, ai: [], encoder: 'hw', running: true };
assert.strictEqual(wallEncoderBadge(true, rtHw), 'hw');
assert.strictEqual(wallEncoderBadge(false, rtHw), undefined);   // stopped → 无徽标
assert.strictEqual(wallEncoderBadge(true, undefined), 'unknown');
assert.strictEqual(wallEncoderBadge(false, undefined), undefined);

// --- aiFps：实际 AI 推理速率取自节点 metrics（调度器 actual_fps 是合批 worker 吞吐，会虚高）
const mt2 = {
  inference: { nodes: [{ pipeline: 'p1', node: 'infer1', role: 'stream', target_fps: 0, actual_fps: 48, skip_fps: 0 }] },
  pipelines: {
    p1: [
      { node_name: 'infer1', type: 'detection_infer', fps: 24.2 },
      { node_name: 'sink1', type: 'rtmp_sink', fps: 25 },
    ],
    p2: [
      { node_name: 'det', type: 'detection_infer', fps: 10 },
      { node_name: 'pose', type: 'pose_infer', fps: 5 },
    ],
    p3: [{ node_name: 'sink1', type: 'rtmp_sink', fps: 25 }],
  },
};
const st2 = mapMetrics(mt2);
assert.strictEqual(st2.pipelines.p1.aiFps, 24.2);            // 单推理节点=其 fps，不用调度器 48
assert.strictEqual(st2.pipelines.p2.aiFps, 15);              // 多推理节点=总和
assert.strictEqual(st2.pipelines.p3.aiFps, undefined);       // 无推理节点
assert.strictEqual(st2.pipelines.p1.ai[0].targetFps, 0);     // 调度目标仍保留（0=自动）

console.log('runtimeStats tests passed');
