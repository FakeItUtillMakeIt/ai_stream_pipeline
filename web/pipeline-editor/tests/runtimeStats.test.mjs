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
const { attainableFps, pickSinkFps, deriveEncoderBadge, mapMetrics, wallEncoderBadge, processCpuText, utilizationText, gpuMemoryText } = require('/tmp/opencode/runtimeStats.test.cjs');

// 整机百分比、进程核数和显存不能互相代替。缺测也不能显示为零。
assert.strictEqual(processCpuText(196), '2.0 核');
assert.strictEqual(processCpuText(0), '0.0 核');
assert.strictEqual(utilizationText(23), '23%');
assert.strictEqual(utilizationText(0), '0%');
assert.strictEqual(utilizationText(100), '100%');
assert.strictEqual(utilizationText(196), '—');
assert.strictEqual(gpuMemoryText(3648), '3.6 GiB');
assert.strictEqual(gpuMemoryText(0), '0 MiB');
for (const unavailable of [null, undefined, -1, NaN, Infinity, '']) {
  assert.strictEqual(processCpuText(unavailable), '—');
  assert.strictEqual(utilizationText(unavailable), '—');
  assert.strictEqual(gpuMemoryText(unavailable), '—');
}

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
assert.strictEqual(deriveEncoderBadge('a', true, undefined), 'unknown'); // encoder 缺失（旧后端）不崩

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

// AI FPS 只累加成功完成的推理，不包含调度放行但尚未完成的帧。
const mt2 = {
  inference: { nodes: [
    { pipeline: 'p1', node: 'infer1', role: 'stream', target_fps: 0, admitted_fps: 25, actual_fps: 24, skip_fps: 0 },
    { pipeline: 'p2', node: 'det', role: 'stream', target_fps: 6, actual_fps: 10, skip_fps: 0 },
    { pipeline: 'p2', node: 'pose', role: 'stream', target_fps: 0, actual_fps: 5, skip_fps: 0 },
  ] },
  pipelines: {
    p1: [
      { node_name: 'infer1', type: 'detection_infer', fps: 99 },  // 节点处理速率≠推理速率
      { node_name: 'sink1', type: 'rtmp_sink', fps: 25 },
    ],
    p2: [{ node_name: 'det', type: 'detection_infer', fps: 99 }],
    p3: [{ node_name: 'sink1', type: 'rtmp_sink', fps: 25 }],
  },
};
const st2 = mapMetrics(mt2);
assert.equal(st2.inferNodes[0].admittedFps, 25);
assert.equal(attainableFps(st2.inferNodes[0]), 25);
assert.equal(attainableFps({ ...st2.inferNodes[0], targetFps: 95 }), 25);
assert.equal(attainableFps({ ...st2.inferNodes[0], targetFps: 10 }), 10);
assert.equal(attainableFps(st2.inferNodes[1]), 6);
assert.equal(st2.inferNodes[0].ingressP95, undefined);
assert.strictEqual(st2.pipelines.p1.aiFps, 24);            // 调度器实际值，非节点 99
assert.strictEqual(st2.pipelines.p2.aiFps, 15);            // 多节点求和
assert.strictEqual(st2.pipelines.p3.aiFps, undefined);     // 无调度节点
assert.strictEqual(st2.pipelines.p1.ai[0].targetFps, 0);   // 目标保留（0=自动）

console.log('runtimeStats tests passed');

const stream = mapMetrics({ pipelines: { p: [
  { type: 'rtsp_source', stream_state: 'connected' },
  { type: 'rtmp_sink', stream_state: 'reconnecting', fps: 0, reconnect_attempts: 3, dropped_packets: 100 },
] } }).pipelines.p;
assert.equal(stream.mediaFps, 0);
assert.equal(stream.stream.label, '推流重连中');
assert.equal(stream.stream.ok, false);
assert.match(stream.stream.detail, /重连 3 次/);
assert.match(stream.stream.detail, /累计丢包 100/);
