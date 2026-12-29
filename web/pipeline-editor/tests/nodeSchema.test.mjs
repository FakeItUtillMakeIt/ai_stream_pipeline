import { build } from 'esbuild';
import { createRequire } from 'module';
import assert from 'assert';

await build({
  entryPoints: ['src/schema/nodeSchema.ts'],
  bundle: true,
  platform: 'node',
  format: 'cjs',
  outfile: '/tmp/opencode/nodeSchema.test.cjs',
  logLevel: 'silent',
});

const require = createRequire(import.meta.url);
const { SCHEMA } = require('/tmp/opencode/nodeSchema.test.cjs');

const rtsp = SCHEMA.rtsp_source.fields;
assert.strictEqual(rtsp.io_timeout_ms.default, 10000);
assert.strictEqual(rtsp.io_timeout_ms.min, 500);
assert.strictEqual(rtsp.reconnect_attempts.default, 10);
assert.strictEqual(rtsp.reconnect_attempts.min, -1);
assert.match(rtsp.skip_frames.hint, /解码后/);

const publishTimeout = SCHEMA.rtmp_sink.fields.io_timeout_ms;
assert.strictEqual(publishTimeout.type, 'int');
assert.strictEqual(publishTimeout.default, 5000);
assert.strictEqual(publishTimeout.min, 500);
assert.strictEqual(publishTimeout.max, 300000);

const gpuNv12 = SCHEMA.ffmpeg_decode.fields.gpu_nv12_only;
assert.strictEqual(gpuNv12.type, 'bool');
assert.strictEqual(gpuNv12.default, false);
assert.match(gpuNv12.hint, /主存 NV12/);

// vlm_gate 的全局透传必须能从属性面板配置，而不是只能手改 JSON。
const gate = SCHEMA.vlm_gate;
assert.ok(gate, '缺少 vlm_gate 节点定义');
const passthrough = gate.fields.passthrough;
assert.ok(passthrough, 'vlm_gate 必须暴露 passthrough 开关');
assert.strictEqual(passthrough.type, 'bool');
assert.strictEqual(passthrough.default, false);
assert.match(passthrough.label || '', /透传/, 'passthrough 标签必须说明透传语义');
assert.match(passthrough.hint || '', /VLM|report/i, 'passthrough 提示必须说明不调 VLM/直接上报');

// “未配模板策略”只作用于没有配置提示词的告警，标签和提示必须写清楚。
const unmatched = gate.fields.unmatched_policy;
assert.ok(unmatched, '缺少 unmatched_policy 定义');
assert.strictEqual(unmatched.label, '未匹配告警处理');
assert.match(unmatched.hint || '', /提示词/, 'unmatched_policy 必须说明只影响未配提示词的告警');

console.log('nodeSchema tests passed');
