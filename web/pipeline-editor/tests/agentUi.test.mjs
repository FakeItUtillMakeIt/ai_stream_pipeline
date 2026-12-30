import { build } from 'esbuild';
import { createRequire } from 'module';
import assert from 'assert';
import { readFileSync } from 'fs';
import path from 'path';
import { renderToStaticMarkup } from 'react-dom/server';

// 组件源码/CSS 静态断言 + 纯函数（健康门禁、取消、确认、报告导出）单测。
// 不渲染 React、不访问 DOM/网络；esbuild 只用于把 TS 打包成 node 可加载的 CJS。
const SRC = 'src';
const read = (rel) => readFileSync(path.join(SRC, rel), 'utf8');

const css = read('components/agent.css');
const ball = read('components/AgentBall.tsx');
const panel = read('components/AgentPanel.tsx');
const cards = read('components/AgentCards.tsx');
const app = read('App.tsx');
const theme = read('styles/theme.css');

// ===== CSS 合同：固定悬浮球 + 420px 抽屉 + 窄屏全宽 =====
assert.match(
  css,
  /\.agent-ball\s*\{\s*position:\s*fixed;\s*right:\s*24px;\s*bottom:\s*24px;/,
  '悬浮球默认位置应距离右下角 24px',
);
assert.match(
  css,
  /\.agent-drawer\s*\{\s*width:\s*420px;/,
  '抽屉桌面宽度必须是 420px',
);
assert.match(
  css,
  /@media\s*\(max-width:\s*(?:719|720)px\)\s*\{[\s\S]*?\.agent-drawer\s*\{[^}]*width:\s*100%/,
  '<720px 时抽屉必须全宽',
);

// agent.css 只允许引用 theme.css 已定义的 token（防止暗色主题漏变量）。
const definedTokens = new Set(
  [...theme.matchAll(/(--[a-z0-9-]+)\s*:/g)].map((m) => m[1]),
);
const usedTokens = [...css.matchAll(/var\((--[a-z0-9-]+)/g)].map((m) => m[1]);
const missingTokens = [...new Set(usedTokens)].filter((t) => !definedTokens.has(t));
assert.deepStrictEqual(missingTokens, [], `agent.css 引用了未定义 token: ${missingTokens}`);

// ===== 安全：任何地方都不允许注入 HTML =====
for (const [name, source] of [
  ['AgentBall.tsx', ball],
  ['AgentPanel.tsx', panel],
  ['AgentCards.tsx', cards],
]) {
  assert.ok(
    !/dangerouslySetInnerHTML|\.innerHTML\s*=|insertAdjacentHTML/.test(source),
    `${name} 不能使用 HTML 注入`,
  );
}

// ===== 标题 / 角色 / 会话 / 上下文 / 快捷提示 =====
assert.ok(panel.includes('Sevnce AI Pipe 助手'), '抽屉标题必须精确');
assert.ok(panel.includes('历史会话'), '助手必须提供会话切换入口');
assert.match(panel, /persistHistory\(fingerprint, role, history\)/, '会话列表必须按账户和角色保存');
assert.ok(panel.includes('QUICK_PROMPTS'), '缺少角色化快捷提示');
assert.ok(panel.includes('contextForView'), '必须用 contextForView 生成上下文');
assert.ok(panel.includes('expires_at'), '确认卡必须按 expires_at 计时');
assert.ok(cards.includes('剩余'), '确认卡必须显示到期倒计时');

// Esc / close / focus trap
assert.ok(panel.includes('Escape'), '必须支持 Esc 关闭');
assert.ok(panel.includes("'Tab'"), '必须实现 Tab 焦点陷阱');
assert.ok(panel.includes('role="dialog"'), '抽屉必须有 dialog 语义');

// ===== 健康门禁 + 挂载点 =====
assert.ok(ball.includes('healthUsable'), '悬浮球必须使用 healthUsable 失败关闭');
assert.ok(ball.includes("role === 'anon'"), '匿名角色不得渲染悬浮球');
assert.ok(app.includes('const agentBall'), 'App 必须共享一个 agentBall');
assert.equal(
  (app.match(/\{agentBall\}/g) || []).length,
  3,
  '悬浮球必须挂载到 大屏、实施台与告警中心共用外壳、编辑器三个挂载点',
);
const loginReturn = app.slice(app.indexOf('authEnabled && role'));
assert.ok(
  !loginReturn.slice(0, 160).includes('agentBall'),
  '登录页不得挂载悬浮球',
);

// ===== 卡片类型 / 链接安全 / 客户端报告导出 =====
for (const type of [
  'situation',
  'pipelines',
  'pipeline_detail',
  'selfcheck',
  'health',
  'alerts',
  'alert_stats',
  'evidence',
  'logs',
  'algorithms',
  'templates',
  'report',
  'confirm',
  'action_result',
]) {
  assert.ok(
    cards.includes(`case '${type}':`),
    `缺少卡片类型渲染: ${type}`,
  );
}
assert.ok(cards.includes('safeCardLinks'), '卡片链接必须经过 safeHref');
assert.ok(cards.includes('safeHref'), '卡片链接必须经过 safeHref');
assert.ok(cards.includes('reportMarkdown'), '报告卡必须提供 Markdown 导出');
assert.ok(cards.includes('reportCsv'), '报告卡必须提供 CSV 导出');
assert.ok(cards.includes('Blob'), '报告导出必须在前端生成');
assert.ok(cards.includes('as_of'), '报告卡必须展示数据截止时间');
assert.ok(cards.includes('部分数据'), '报告卡必须把 truncated 标为部分数据');
assert.ok(cards.includes('200k'), '报告卡必须说明部分数据的 200k 上限');
assert.ok(cards.includes('evidence_expired'), '报告卡必须展示证据过期状态');
assert.ok(cards.includes('evidence_expired_reason'), '报告卡必须展示证据过期原因');
assert.ok(cards.includes('evidence'), '报告卡必须展示证据摘要');
assert.ok(cards.includes('models_endpoint_unavailable'), '算法卡必须展示模型目录降级');
assert.ok(cards.includes('tab=evidence'), '证据行必须链接到告警中心证据库');
assert.ok(!cards.includes('dangerouslySetInnerHTML'));

// 未知类型必须有安全兜底
assert.ok(cards.includes('default:'), '未知卡片类型必须有 default 兜底');

// ===== AbortError：用户取消不能显示错误 =====
assert.ok(panel.includes('isAbortError'), '面板必须识别 AbortError');
assert.ok(!/err\.message|error\.message/.test(panel), '不能直接显示原始错误 message');

// ===== 修复项源码断言：IME、服务端取消、竞态守卫、健康重试、上下文 =====
assert.ok(panel.includes('nativeEvent.isComposing'), 'IME 组合态 Enter 不能发送');
assert.ok(panel.includes('keyCode === 229'), '必须兼容 keyCode 229 的 IME Enter');
assert.ok(panel.includes('runAction(false)'), '取消必须走服务端 confirm(approve:false)');
assert.ok(panel.includes('cancelEventForResult'), '取消结果必须检查 ok/card.status');
assert.ok(panel.includes('confirmActionMatches'), '确认更新必须按 action_id 守卫');
assert.ok(panel.includes('disabled={confirmBusy}'), '确认 busy 时必须禁用输入框');
assert.ok(panel.includes('disabled={busy || confirmBusy}'), '确认 busy 时必须禁用新对话');
assert.ok(app.includes('agentTargetFromContext'), 'App 必须用纯 helper 合并上下文');
assert.ok(app.includes('onSelectionChange'), '预览/告警必须回传实时选中项');
assert.ok(ball.includes('HEALTH_RECHECK_MS'), '健康检查必须有界重试');
assert.ok(ball.includes("addEventListener('focus'"), '窗口聚焦时必须重查健康');
assert.ok(ball.includes('visibilitychange'), '回到可见页面时必须重查健康');

// 关闭抽屉只能隐藏，不能卸载 AgentPanel；否则 messages/pending/操作历史全部丢失。
assert.match(
  ball,
  /<AgentPanel[\s\S]*?open=\{open/,
  '关闭助手时不能卸载 AgentPanel',
);
assert.match(panel, /open:\s*boolean/, 'AgentPanel 必须接收 open');
assert.match(
  panel,
  /if\s*\(!open\)\s*return null/,
  '关闭时只 return null，保留组件状态',
);

// ===== 打包纯函数并执行断言 =====
await build({
  entryPoints: ['src/components/agentState.ts'],
  bundle: true,
  platform: 'node',
  format: 'cjs',
  outfile: '/tmp/opencode/agentUiState.test.cjs',
  logLevel: 'silent',
});
await build({
  entryPoints: ['src/components/AgentCards.tsx'],
  bundle: true,
  platform: 'node',
  format: 'cjs',
  jsx: 'automatic',
  outfile: '/tmp/opencode/agentUiCards.test.cjs',
  logLevel: 'silent',
});

const require = createRequire(import.meta.url);
const state = require('/tmp/opencode/agentUiState.test.cjs');
const cardsMod = require('/tmp/opencode/agentUiCards.test.cjs');

// Exercise the old single-chat cache, role isolation and storage bounds without a browser.
const bundle = await build({
  entryPoints: ['src/components/agentHistory.ts'], bundle: true,
  platform: 'node', format: 'esm', write: false,
});
const { readHistory, persistHistory, appendMessage, chatFingerprint } = await import(
  'data:text/javascript;base64,' + Buffer.from(bundle.outputFiles[0].contents).toString('base64')
);
const storage = new Map();
globalThis.localStorage = {
  getItem: key => storage.get(key) ?? null,
  setItem: (key, value) => storage.set(key, value),
  removeItem: key => storage.delete(key),
};
const fp = chatFingerprint({ baseUrl: '/demo', token: 'private-user-token' });
const firstMessage = { role: 'user', text: '查询在线态势' };
storage.set('agentChat', JSON.stringify({
  version: 1, fingerprint: fp, sessionId: 'legacy', messages: [null, firstMessage],
}));
assert.equal(readHistory('other', 'dev').chats.length, 0);
const migrated = readHistory(fp, 'dev');
assert.equal(migrated.chats[0].sessionId, 'legacy');
assert.equal(migrated.chats[0].title, firstMessage.text);
persistHistory(fp, 'dev', migrated);
assert.equal(storage.has('agentChat'), false);
assert.equal(readHistory(fp, 'impl').chats.length, 0);
assert.equal(readHistory(fp, 'dev').active, migrated.active);
let log = migrated;
for (let i = 0; i < 22; i++) {
  log = appendMessage({ ...log, active: 0 }, firstMessage, 10, 's' + i);
}
assert.equal(log.chats.length, 20);
assert.equal(new Set(log.chats.map(chat => chat.id)).size, 20);
for (let i = 0; i < 62; i++) log = appendMessage(log, firstMessage, 20);
assert.equal(log.chats[0].messages.length, 60);
log = appendMessage(log, { role: 'assistant', text: '结果', cards: [
  { type: 'report', data: '测'.repeat(200000) },
] }, 21);
persistHistory(fp, 'dev', log);
const stored = [...storage.values()][0];
assert(Buffer.byteLength(stored) <= 512 * 1024 && !stored.includes('private-user-token'));
assert.equal(readHistory(fp, 'dev').chats[0].messages.at(-1).text, '结果');
assert.equal(log.chats[0].messages.at(-1).cards.length, 1);
persistHistory(fp, 'dev', { active: 0, chats: [] });
assert.equal(readHistory(fp, 'dev').chats.length, 0);
delete globalThis.localStorage;

// healthUsable：必须同时 ok/enabled/tool_calling，缺失/未知一律失败关闭。
const usable = (over = {}) => ({
  ok: true,
  version: '0.1.0',
  enabled: true,
  backend: 'ok',
  llm: 'configured',
  model: 'm',
  tool_calling: true,
  ...over,
});
assert.equal(state.healthUsable(usable()), true);
assert.equal(state.healthUsable(usable({ backend: 'unreachable' })), false);
assert.equal(state.healthUsable(usable({ llm: 'unconfigured' })), false);
assert.equal(state.healthUsable(null), false);
assert.equal(state.healthUsable(undefined), false);
assert.equal(state.healthUsable(usable({ ok: false })), false);
assert.equal(state.healthUsable(usable({ enabled: false })), false);
assert.equal(state.healthUsable(usable({ tool_calling: false })), false);
assert.equal(state.healthUsable(usable({ tool_calling: null })), false);
assert.equal(
  state.healthUsable({
    ok: true,
    enabled: true,
    version: '',
    backend: 'ok',
    llm: 'configured',
    model: '',
  }),
  false,
  'tool_calling 缺失必须视为不可用',
);

// 上下文目标：live 选中项 > 导航 fallback > hash 深链接；告警同时取 uid。
assert.deepStrictEqual(
  state.agentTargetFromContext('preview', '#/preview?id=p1&tab=metrics'),
  { pipelineId: 'p1', alertUid: '' },
  '深链接 #/preview?id= 必须进入上下文',
);
assert.deepStrictEqual(
  state.agentTargetFromContext('preview', '#/preview?id=old', 'p2', '', ''),
  { pipelineId: 'p2', alertUid: '' },
  'live selection 必须覆盖旧 hash',
);
assert.deepStrictEqual(
  state.agentTargetFromContext('preview', '#/preview?id=old', '', '', 'p3'),
  { pipelineId: 'p3', alertUid: '' },
  '导航目标必须覆盖旧 hash',
);
assert.deepStrictEqual(
  state.agentTargetFromContext('alerts', '#/alerts?pipeline=p1&uid=a1'),
  { pipelineId: 'p1', alertUid: 'a1' },
);
assert.deepStrictEqual(
  state.agentTargetFromContext('alerts', '#/alerts?pipeline=p1&uid=a1', 'p2', 'a2'),
  { pipelineId: 'p2', alertUid: 'a2' },
  '告警实时选中项必须优先',
);
assert.deepStrictEqual(
  state.agentTargetFromContext('alerts', '#/alerts?pipeline=p1&uid=a1', 'p2', ''),
  { pipelineId: 'p2', alertUid: 'a1' },
  '告警管道 live + uid 深链接可混合使用',
);
assert.deepStrictEqual(
  state.agentTargetFromContext('preview', '#/preview?id=p%201'),
  { pipelineId: 'p 1', alertUid: '' },
  'hash 参数必须解码',
);
assert.deepStrictEqual(
  state.agentTargetFromContext('editor', '#/preview?id=p1', '', '', '  p9  '),
  { pipelineId: 'p9', alertUid: '' },
  '非预览/告警视图使用导航目标',
);

// AbortError = 用户取消：uiErrorText 返回 null，不显示任何错误文案。
assert.equal(state.isAbortError({ name: 'AbortError' }), true);
assert.equal(state.isAbortError(new Error('x')), false);
assert.equal(state.isAbortError(null), false);
assert.equal(state.uiErrorText({ name: 'AbortError' }), null);
assert.equal(
  state.uiErrorText({ name: 'AgentRequestError', code: 'rate_limited' }),
  '请求过于频繁，请稍后重试',
);
const unknownCodeText = state.uiErrorText({ code: 'future_unknown_code' });
assert.ok(unknownCodeText.length > 0);
assert.ok(!unknownCodeText.includes('future_unknown_code'));

// 确认状态机新增 failed；终态不回退。
assert.equal(state.confirmTransition({ status: 'pending' }, 'fail').status, 'failed');
assert.equal(state.confirmTransition({ status: 'failed' }, 'confirm').status, 'failed');
assert.equal(state.confirmTransition({ status: 'pending', busy: true }, 'fail').busy, false);

// 确认结果同时看 ok 与 card.data.status（HTTP 200 + ok:false 必须失败）。
assert.equal(state.confirmEventForResult(true, 'ok'), 'confirm');
assert.equal(state.confirmEventForResult(true, 'noop'), 'confirm');
assert.equal(state.confirmEventForResult(true, ''), 'confirm');
assert.equal(state.confirmEventForResult(false, 'failed'), 'fail');
assert.equal(state.confirmEventForResult(true, 'failed'), 'fail');
assert.equal(state.confirmEventForResult(false, 'ok'), 'fail');
assert.equal(state.confirmEventForResult(false, 'expired'), 'expire');
assert.equal(state.confirmEventForResult(true, 'expired'), 'expire');

// 取消结果同样看 ok/card.status；失败不得标成 cancelled。
assert.equal(state.cancelEventForResult(true, 'cancelled'), 'cancel');
assert.equal(state.cancelEventForResult(true, 'ok'), 'cancel');
assert.equal(state.cancelEventForResult(false, 'cancelled'), 'fail');
assert.equal(state.cancelEventForResult(true, 'failed'), 'fail');
assert.equal(state.cancelEventForResult(false, 'expired'), 'expire');
assert.equal(state.cancelEventForResult(true, 'expired'), 'expire');

// 旧确认请求返回时不能覆盖新 action 的确认状态。
const pendingA = { status: 'pending', pending: { action_id: 'a1' } };
assert.equal(state.confirmActionMatches(pendingA, 'a1'), true);
assert.equal(state.confirmActionMatches(pendingA, 'a2'), false);
assert.equal(state.confirmActionMatches(null, 'a1'), false);
assert.equal(state.confirmActionMatches({ status: 'pending' }, 'a1'), false);
assert.equal(state.confirmActionMatches(pendingA, ''), false);

// 到期倒计时由 expires_at 驱动。
assert.equal(state.remainingSeconds(10_000, 4_000), 6);
assert.equal(state.remainingSeconds(10_000, 10_000), 0);
assert.equal(state.remainingSeconds(10_000, 12_000), 0);
assert.equal(state.remainingSeconds(10_000, 9_500), 1);
assert.equal(state.remainingSeconds(Number.NaN, 0), 0);

// 卡片链接过滤：危险/相对地址被丢弃，安全地址保留。
assert.deepStrictEqual(
  cardsMod.safeCardLinks([
    { label: '实施台', href: ' #/impl ' },
    { label: 'bad', href: 'javascript:alert(1)' },
    { label: 'ext', href: 'https://example.com/a' },
    { label: 'rel', href: '/api/v1/pipeline/list' },
  ]),
  [
    { label: '实施台', href: '#/impl' },
    { label: 'ext', href: 'https://example.com/a' },
  ],
);

// Markdown/CSV 从结构化报告数据客户端生成，不回显 HTML。
const report = {
  kind: 'report',
  pipeline_id: 'p1',
  group_by: 'type',
  from_ms: 1_700_000_000_000,
  to_ms: 1_700_086_400_000,
  as_of: '2026-12-08T12:00:00+08:00',
  as_of_ms: 1_700_010_000_000,
  total: 3,
  by_status: { new: 2, resolve: 1 },
  by_type: { person_intrusion: 3 },
  by_pipeline: { p1: 3 },
  by_day: [{ date: '2026-12-08', total: 3 }],
  truncated: true,
  evidence_expired: true,
  evidence_expired_reason: 'range_exceeds_retention',
  evidence: {
    retention_hours: 24,
    expired: true,
    expired_count: 2,
    missing: false,
    returned: 4,
    retained_count: 2,
    total: 4,
    has_more: false,
  },
  top_evidence: [{ pipeline: 'p 1', dir: 0, name: 'new.jpg' }],
  warnings: [],
};
const markdown = cardsMod.reportMarkdown(report);
assert.ok(markdown.startsWith('# 告警统计报告'));
assert.ok(markdown.includes('- 总计：3'));
assert.ok(markdown.includes('| new | 2 |'));
assert.ok(markdown.includes('| person\\_intrusion | 3 |'));
assert.ok(markdown.includes('- 数据截止：2026-12-08T12:00:00'));
assert.ok(markdown.includes('- 部分数据：统计超过 200k 条上限'));
assert.ok(markdown.includes('- 证据已过期：查询范围超出证据保留期'));
assert.ok(markdown.includes('- 证据摘要：保留 24 小时，已过期 2'));
assert.ok(!markdown.includes('<script'));

const csvRaw = cardsMod.reportCsv(report);
assert.equal(csvRaw.charCodeAt(0), 0xfeff, 'CSV 必须带 UTF-8 BOM');
const csv = csvRaw.slice(1);
const csvLines = csv.trim().split('\n');
assert.equal(csvLines[0], '"分组","键","值"');
assert.ok(csvLines.includes('"总计","","3"'));
assert.ok(csvLines.includes('"状态","new","2"'));
assert.ok(csvLines.includes('"类型","person_intrusion","3"'));
assert.ok(csvLines.includes('"管线","p1","3"'));
assert.ok(csvLines.includes('"日期","2026-12-08","3"'));
assert.ok(csvLines.includes('"数据截止","as_of","2026-12-08T12:00:00+08:00"'));
assert.ok(csvLines.includes('"数据质量","truncated","是"'));
assert.ok(csvLines.includes('"数据质量","truncated_note","部分数据（超过 200k 条上限）"'));
assert.ok(csvLines.includes('"证据","evidence_expired","是"'));
assert.ok(csvLines.includes('"证据","evidence_expired_reason","查询范围超出证据保留期"'));
assert.ok(csvLines.includes('"证据摘要","retention_hours","24"'));

// CSV 公式注入：= + - @ 开头加单引号；Markdown 名称转义 | 与 Markdown 语法。
const hardening = {
  total: 1,
  by_type: { '=1+1': 2, '-cmd': 3, '@x': 4, '+x': 5, 'safe': 6 },
  by_status: { 'a|b': 1 },
  top_evidence: [{ pipeline: 'p|1', dir: 1, name: '<b>|x' }],
};
const hardCsv = cardsMod.reportCsv(hardening).slice(1);
assert.ok(hardCsv.includes('"类型","\'=1+1","2"'));
assert.ok(hardCsv.includes('"类型","\'-cmd","3"'));
assert.ok(hardCsv.includes('"类型","\'@x","4"'));
assert.ok(hardCsv.includes('"类型","\'+x","5"'));
assert.ok(hardCsv.includes('"类型","safe","6"'));
const hardMarkdown = cardsMod.reportMarkdown(hardening);
assert.ok(hardMarkdown.includes('| a\\|b | 1 |'), 'Markdown 表格必须转义竖线');
assert.ok(hardMarkdown.includes('p\\|1'), '证据管线名必须转义竖线');
assert.ok(hardMarkdown.includes('\\<b\\>\\|x'), '证据名必须转义 Markdown 特殊字符');
assert.ok(!hardMarkdown.includes('<b>'), 'Markdown 导出不能输出原始 HTML 标签');

// 空/坏数据也要能安全导出（不抛异常、不渲染 HTML）。
assert.ok(cardsMod.reportMarkdown(null).includes('# 告警统计报告'));
assert.ok(cardsMod.reportCsv(undefined).startsWith('\uFEFF"分组"'));
assert.ok(cardsMod.reportCsv(undefined).includes('"总计"'));

// 所有已知卡片 + 未知未来类型都能静态渲染；未知卡片降级为安全 key/value，
// 危险链接被丢弃，服务端文本不会被当作 HTML。
const now = Date.now();
const rendered = renderToStaticMarkup(
  cardsMod.default({
    cards: [
      { type: 'situation', title: '在线态势', data: { total: 1, running: 1, pipelines: [{ id: 'p1', state: 'running' }] } },
      { type: 'pipelines', data: { total: 1, pipelines: [{ id: 'p1', state: 'running' }] } },
      { type: 'pipeline_detail', data: { id: 'p1', state: 'running', sources: [{ node: 'n1', type: 'rtsp_source' }] } },
      { type: 'selfcheck', data: { counts: { ok: 1 }, checks: [{ label: 'x', level: 'ok' }] } },
      { type: 'health', data: { status: 'ok', hls: true, rtmp: true } },
      { type: 'alerts', data: { total: 0, items: [] } },
      { type: 'alert_stats', data: { total: 0, by_status: {} } },
      { type: 'evidence', data: { files: [{ pipeline: 'p1', dir: 1, name: 'a.jpg' }] } },
      { type: 'logs', data: { lines: ['line'] } },
      { type: 'algorithms', data: { summary: { rule_count: 1 }, models: [] } },
      { type: 'algorithms', data: { summary: { rule_count: 1 }, models: [], models_endpoint_unavailable: true, degraded: true } },
      { type: 'templates', data: { total: 0, templates: [] } },
      { type: 'report', data: report },
      { type: 'confirm', title: '确认', data: { action_id: 'a1', tool: 'stop_pipeline', target: 'p1', title: '停止 p1', detail: 'd', expires_at: now + 60_000 } },
      { type: 'action_result', data: { status: 'failed', message: '失败', target: 'p1' } },
      {
        type: 'future_unknown',
        title: '未来卡片',
        data: { answer: 42, nested: [{ name: 'x' }], raw: '<script>alert(1)</script>' },
        actions: [
          { label: '实施台', href: '#/impl' },
          { label: '危险', href: 'javascript:alert(1)' },
        ],
      },
    ],
  }),
);
assert.ok(rendered.includes('未来卡片'), '未知类型必须有安全兜底卡片');
assert.ok(rendered.includes('answer'), '未知对象必须以 key/value 呈现');
assert.ok(!rendered.includes('javascript:'), '危险卡片链接不得进入 DOM');
assert.ok(rendered.includes('href="#/impl"'), '安全卡片链接应保留');
assert.ok(rendered.includes('数据截止'), '报告卡必须渲染数据截止时间');
assert.ok(rendered.includes('部分数据：统计超过 200k 条上限'), '报告卡必须渲染部分数据提示');
assert.ok(rendered.includes('证据已过期：查询范围超出证据保留期'), '报告卡必须渲染证据过期原因');
assert.ok(rendered.includes('证据摘要'), '报告卡必须渲染证据摘要');
assert.ok(rendered.includes('模型目录接口不可用'), '算法卡必须渲染模型目录降级提示');
assert.ok(
  rendered.includes('href="#/alerts?pipeline=p%201&amp;tab=evidence"'),
  '证据行必须链接到编码后的告警中心证据库',
);
assert.ok(
  !rendered.includes('href="javascript:'),
  '证据链接同样必须经过 safeHref',
);
assert.ok(!rendered.includes('<script>alert(1)</script>'), '卡片文本不得变成 HTML');

console.log('agentUi tests passed');
