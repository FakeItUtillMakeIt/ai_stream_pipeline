import { build } from 'esbuild';
import { createRequire } from 'module';
import assert from 'assert';

// 后端不可达时的前端行为：
// 1) 列表请求失败必须 reject（调用方保留旧数据），不能返回 [] 把界面清空
// 2) whoami 5xx/网络失败视为“服务离线”，保留研发界面做离线编辑，而不是判成未授权
await build({
  entryPoints: ['src/api/client.ts'],
  bundle: true,
  platform: 'node',
  format: 'cjs',
  outfile: '/tmp/opencode/apiOffline.test.cjs',
  logLevel: 'silent',
});

const require = createRequire(import.meta.url);
const { api, listPipelines, resolveWhoami, waitState, buildPipeline, startPipeline, stopPipeline } = require('/tmp/opencode/apiOffline.test.cjs');

const reply = (status, body) => async () => ({
  ok: status >= 200 && status < 300,
  status,
  text: async () => (typeof body === 'string' ? body : JSON.stringify(body)),
});
const settings = { baseUrl: 'http://test', token: '' };

// --- listPipelines：HTTP 失败必须抛出，避免实施台/大屏用 [] 覆盖旧数据 ---
globalThis.fetch = reply(500, 'proxy error');
await assert.rejects(() => listPipelines(settings), /500/, 'listPipelines 在 500 时仍返回空列表');

globalThis.fetch = reply(200, { unexpected: true });
await assert.rejects(() => listPipelines(settings), /格式异常/);

globalThis.fetch = reply(503, {});
await assert.rejects(() => listPipelines(settings), /503/);

// 正常空列表仍是合法的（服务器确实没有管道）
globalThis.fetch = reply(200, { pipelines: [] });
assert.deepStrictEqual(await listPipelines(settings), []);

// 正常列表映射保持原行为
globalThis.fetch = reply(200, { pipelines: [{ id: 'p1', running: true, state: 'running' }] });
const list = await listPipelines(settings);
assert.strictEqual(list.length, 1);
assert.strictEqual(list[0].id, 'p1');
assert.strictEqual(list[0].state, 'running');

// --- resolveWhoami：5xx / status 0 视为离线，不把用户锁进实施台 ---
assert.deepStrictEqual(resolveWhoami({ ok: false, status: 500, json: null }), { role: 'dev', authEnabled: false });
assert.deepStrictEqual(resolveWhoami({ ok: false, status: 0, json: null }), { role: 'dev', authEnabled: false });
// 真实鉴权响应保持原语义
assert.deepStrictEqual(resolveWhoami({ ok: true, status: 200, json: { role: 'dev', auth_enabled: true } }), { role: 'dev', authEnabled: true });
assert.deepStrictEqual(resolveWhoami({ ok: true, status: 200, json: { role: 'anon', auth_enabled: true } }), { role: 'anon', authEnabled: true });
assert.deepStrictEqual(resolveWhoami({ ok: false, status: 401, json: null }), { role: 'anon', authEnabled: false });

// 202 只是提交成功。尚在加载、旧图继续运行或查询失败时不能误报成功。
const doc = { id: 'camera', graph: { nodes: [], edges: [] } };
globalThis.fetch = reply(200, { state: 'loading' });
await assert.rejects(waitState(settings, doc.id, ['stopped'], 5), /超时/);
globalThis.fetch = reply(404, { message: 'not found' });
await assert.rejects(waitState(settings, doc.id, ['running']), /not found/);
const asyncReply = (final) => async url => url.endsWith('/status')
  ? reply(200, final)() : reply(202, { status: 'accepted' })();
globalThis.fetch = asyncReply({ state: 'running', last_error: 'invalid graph' });
await assert.rejects(buildPipeline(settings, doc, true), /invalid graph/);
globalThis.fetch = asyncReply({ state: 'load_failed' });
await assert.rejects(buildPipeline(settings, doc, true), /加载失败/);
globalThis.fetch = asyncReply({ state: 'stopped', last_error: 'capacity' });
await assert.rejects(startPipeline(settings, doc.id), /capacity/);
globalThis.fetch = asyncReply({ state: 'stopped' });
await buildPipeline(settings, doc, true);
globalThis.fetch = asyncReply({ state: 'running' });
await startPipeline(settings, doc.id);

globalThis.fetch = asyncReply({ state: 'running', last_error: 'stop failed' });
await assert.rejects(stopPipeline(settings, doc.id), /stop failed/);
globalThis.fetch = asyncReply({ state: 'stopped' });
await stopPipeline(settings, doc.id);

// 单个 HTTP 请求或响应体挂起时，waitState 的总期限仍然有效。
for (const bodyOnly of [true, false]) {
  let signal;
  globalThis.fetch = async (_, init) => {
    signal = init.signal;
    const never = new Promise(() => {});
    return bodyOnly ? { ok: true, text: () => never } : never;
  };
  await assert.rejects(waitState(settings, doc.id, ['running'], 20), /超时/);
  assert(signal.aborted);
}

let reads = 0;
globalThis.fetch = async () => { reads++; return reply(200, {})(); };
await Promise.all([api.metrics(settings), api.metrics({ ...settings }), api.metrics({ ...settings, token: 'other' })]);
assert.equal(reads, 2);
await api.metrics(settings);
assert.equal(reads, 3);

globalThis.fetch = async (url, init) => {
  assert.equal(JSON.parse(init.body).expected_proc, 'new');
  return reply(409, { error: 'alert state changed' })();
};
assert.equal((await api.alertsAck(settings, 'a', 'ack', '', '', 'new')).status, 409);

// 清除 fetch stub，避免影响同进程后续测试
delete globalThis.fetch;
console.log('apiOffline tests passed');
