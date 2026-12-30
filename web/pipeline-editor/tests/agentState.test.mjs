import { build } from 'esbuild';
import { createRequire } from 'module';
import assert from 'assert';

// 纯函数与 API 客户端分别打包；测试全程 mock fetch，不访问真实网络。
await build({
  entryPoints: ['src/api/agent.ts'],
  bundle: true,
  platform: 'node',
  format: 'cjs',
  outfile: '/tmp/opencode/agentApi.test.cjs',
  logLevel: 'silent',
});
await build({
  entryPoints: ['src/components/agentState.ts'],
  bundle: true,
  platform: 'node',
  format: 'cjs',
  outfile: '/tmp/opencode/agentState.test.cjs',
  logLevel: 'silent',
});

const require = createRequire(import.meta.url);
const { AgentRequestError, agentApi } = require('/tmp/opencode/agentApi.test.cjs');
const { confirmTransition, contextForView, errorText, safeHref } = require('/tmp/opencode/agentState.test.cjs');

// ===== contextForView：序列化上下文，空的可选字段不携带 =====
assert.deepStrictEqual(contextForView('wall', 'p1', 'a1'), {
  view: 'wall',
  pipeline_id: 'p1',
  alert_uid: 'a1',
});
assert.deepStrictEqual(contextForView('impl', '', undefined), { view: 'impl' });
assert.deepStrictEqual(contextForView('alerts', '  p2  ', ' a2 '), {
  view: 'alerts',
  pipeline_id: 'p2',
  alert_uid: 'a2',
});
assert.ok(!('pipeline_id' in contextForView('wall', '')));
assert.ok(!('alert_uid' in contextForView('wall', 'p1')));
assert.equal(JSON.stringify(contextForView('wall', '', '')), '{"view":"wall"}');

// ===== confirmTransition：仅 pending 可迁移，终态不可回退 =====
const pendingState = { status: 'pending', busy: true, pending: { action_id: 'act_1' } };
const confirmed = confirmTransition(pendingState, 'confirm');
assert.equal(confirmed.status, 'confirmed');
assert.equal(pendingState.status, 'pending'); // 纯函数，不修改入参
assert.equal(confirmed.pending.action_id, 'act_1');
assert.equal(confirmTransition({ status: 'pending' }, 'cancel').status, 'cancelled');
assert.equal(confirmTransition({ status: 'pending' }, 'expire').status, 'expired');
assert.equal(confirmTransition({ status: 'confirmed' }, 'cancel').status, 'confirmed');
assert.equal(confirmTransition({ status: 'cancelled' }, 'confirm').status, 'cancelled');
assert.equal(confirmTransition({ status: 'expired' }, 'confirm').status, 'expired');
assert.equal(confirmTransition({ status: 'pending' }, 'unknown').status, 'pending');

// ===== safeHref：只放行 http(s) 与站内 hash，拒绝危险协议 =====
assert.equal(safeHref('#/impl'), '#/impl');
assert.equal(safeHref('#/editor?id=p1'), '#/editor?id=p1');
assert.equal(safeHref('https://example.com/a?b=1'), 'https://example.com/a?b=1');
assert.equal(safeHref('HTTP://example.com/path'), 'HTTP://example.com/path');
assert.equal(safeHref('  #/wall  '), '#/wall');
assert.equal(safeHref('  https://example.com  '), 'https://example.com');
assert.equal(safeHref('javascript:alert(1)'), null);
assert.equal(safeHref(' JaVaScRiPt:alert(1)'), null);
assert.equal(safeHref('\tjavascript:alert(1)'), null);
assert.equal(safeHref('data:text/html,<script>alert(1)</script>'), null);
assert.equal(safeHref('vbscript:msgbox(1)'), null);
assert.equal(safeHref('file:///etc/passwd'), null);
assert.equal(safeHref('//evil.example/path'), null);
assert.equal(safeHref('/api/v1/pipeline/list'), null);
assert.equal(safeHref('relative/path'), null);
assert.equal(safeHref(''), null);
assert.equal(safeHref('   '), null);

// ===== errorText：稳定、可操作，不回显未知代码 =====
assert.equal(errorText('unauthorized'), '登录已失效，请重新登录');
assert.equal(errorText('rate_limited'), '请求过于频繁，请稍后重试');
assert.equal(errorText('action_expired'), '操作已过期，请重新发起');
assert.equal(errorText('model_error'), '模型服务暂时不可用，请稍后重试');
assert.equal(errorText('network_error'), '无法连接助手服务，请检查网络或稍后重试');
assert.ok(errorText('future_unknown_code').length > 0);
assert.ok(!errorText('future_unknown_code').includes('future_unknown_code'));

// ===== agentApi：URL、Bearer 头、错误包裹、confirm 的 200+ok:false =====
const settings = { baseUrl: 'http://127.0.0.1:8080', token: 'tok-1' };
const calls = [];

function jsonResponse(body, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    headers: new Headers({ 'content-type': 'application/json' }),
    text: async () => JSON.stringify(body),
  };
}

function mockFetch(handler) {
  calls.length = 0;
  globalThis.fetch = async (url, init) => {
    calls.push({ url, init });
    return handler(url, init);
  };
}

const originalFetch = globalThis.fetch;
try {
  // health：成功解析；URL 与同源空 baseUrl
  mockFetch(async () => jsonResponse({
    ok: true, version: '0.1.0', enabled: true, backend: 'ok',
    llm: 'configured', model: 'test-model', tool_calling: true,
  }));
  const health = await agentApi.health(settings);
  assert.equal(health.tool_calling, true);
  assert.equal(health.model, 'test-model');
  assert.equal(calls[0].url, 'http://127.0.0.1:8080/agent/health');
  assert.equal(calls[0].init.method, 'GET');
  assert.equal(calls[0].init.headers.Authorization, 'Bearer tok-1');

  mockFetch(async () => jsonResponse({ ok: true, enabled: true, tool_calling: true }));
  await agentApi.health({ baseUrl: '', token: 't' });
  assert.equal(calls[0].url, '/agent/health');

  mockFetch(async () => jsonResponse({ error: { code: 'agent_unavailable', message: 'down' } }, 503));
  await assert.rejects(agentApi.health(settings), { status: 503, code: 'agent_unavailable' });
  mockFetch(async () => { throw new TypeError('fetch failed'); });
  await assert.rejects(agentApi.health(settings), { code: 'network_error' });
  mockFetch(async () => jsonResponse({}));
  await assert.rejects(agentApi.health(settings), { code: 'bad_response' });

  // chat：请求体、响应规范化、Bearer 头
  const chatBody = {
    session_id: 's_1',
    request_id: 'r_1',
    reply: '当前 14 路运行。',
    cards: [{ type: 'situation', title: '在线态势', data: { running: 14 }, actions: [{ label: '实施台', href: '#/impl' }] }],
    pending_action: null,
    trace: [{ tool: 'get_situation', status: 'ok', ms: 42 }],
    usage: { prompt_tokens: 10, completion_tokens: 5 },
  };
  mockFetch(async () => jsonResponse(chatBody));
  const chat = await agentApi.chat(settings, {
    session_id: 's_1',
    message: '现在哪几路没跑？',
    context: contextForView('impl', 'p1'),
  });
  assert.equal(chat.reply, '当前 14 路运行。');
  assert.equal(chat.cards[0].type, 'situation');
  assert.equal(chat.trace[0].ms, 42);
  assert.equal(calls[0].url, 'http://127.0.0.1:8080/agent/chat');
  assert.equal(calls[0].init.method, 'POST');
  assert.equal(calls[0].init.headers.Authorization, 'Bearer tok-1');
  assert.deepStrictEqual(JSON.parse(calls[0].init.body), {
    session_id: 's_1',
    message: '现在哪几路没跑？',
    context: { view: 'impl', pipeline_id: 'p1' },
  });

  // chat：错误包裹 → 类型化 AgentRequestError
  mockFetch(async () => jsonResponse({ error: { code: 'rate_limited', message: '稍后重试' } }, 429));
  await assert.rejects(
    () => agentApi.chat(settings, { message: 'hi', context: { view: 'wall' } }),
    (err) => err instanceof AgentRequestError
      && err.code === 'rate_limited'
      && err.status === 429
      && err.message === '稍后重试',
  );

  // chat：网络失败与坏响应
  mockFetch(async () => { throw new TypeError('fetch failed'); });
  await assert.rejects(
    () => agentApi.chat(settings, { message: 'hi', context: { view: 'wall' } }),
    (err) => err instanceof AgentRequestError && err.code === 'network_error' && err.status === 0,
  );
  mockFetch(async () => jsonResponse({ session_id: 's_1' }));
  await assert.rejects(
    () => agentApi.chat(settings, { message: 'hi', context: { view: 'wall' } }),
    (err) => err instanceof AgentRequestError && err.code === 'bad_response',
  );

  // confirm：HTTP 200 + ok:false 必须原样返回，不能当成成功
  const failedConfirm = {
    ok: false,
    card: { type: 'action_result', title: '操作结果：停止管线', data: { status: 'failed', message: '目标已停止' } },
    message: '执行失败',
  };
  mockFetch(async () => jsonResponse(failedConfirm));
  const confirm = await agentApi.confirm(settings, 's_1', 'act_1', true);
  assert.equal(confirm.ok, false);
  assert.equal(confirm.card.type, 'action_result');
  assert.equal(confirm.message, '执行失败');
  assert.deepStrictEqual(JSON.parse(calls[0].init.body), {
    session_id: 's_1',
    action_id: 'act_1',
    approve: true,
  });
  assert.equal(calls[0].url, 'http://127.0.0.1:8080/agent/confirm');

  // confirm：非 2xx 错误 → AgentRequestError
  mockFetch(async () => jsonResponse({ error: { code: 'action_expired', message: '已过期' } }, 409));
  await assert.rejects(
    () => agentApi.confirm(settings, 's_1', 'act_1', true),
    (err) => err instanceof AgentRequestError && err.code === 'action_expired' && err.status === 409,
  );
} finally {
  globalThis.fetch = originalFetch;
}

console.log('agentState tests passed');
