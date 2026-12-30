// Test the production bundle with deterministic, loopback-only API fixtures.
import { chromium } from 'playwright-core';
import assert from 'node:assert/strict';
import path from 'node:path';

const browser = await chromium.launch({
  executablePath: process.env.CHROME_BIN || undefined,
  headless: true,
});
try {
  const page = await browser.newPage({ hasTouch: true, viewport: { width: 1440, height: 960 } });
  page.setDefaultTimeout(10000);
  const errors = [];
  const ranges = [];
  let configReads = 0;
  let confirmations = 0;
  let chats = 0;
  const chatRequests = [];
  let healthChecks = 0;
  const online = { ok: true, enabled: true, backend: 'ok', llm: 'configured', tool_calling: true };
  let health = { ...online, backend: 'unreachable', tool_calling: false, tool_error: 'http_404' };
  let healthStatus = 200;
  const stream = { node_name: 'src', type: 'rtsp_source', stream_state: 'recovering', fps: 0 };
  page.on('pageerror', error => errors.push(error.message));
  await page.route('**/*', async route => {
    const request = route.request();
    const url = new URL(request.url());
    const p = url.pathname;
    if (url.origin !== 'http://127.0.0.1:5173') return route.abort();
    if (p === '/' || /^\/assets\/[\w.-]+$/.test(p)) {
      return route.fulfill({ path: path.join(process.env.WEB_DIST || 'dist', p === '/' ? 'index.html' : p) });
    }
    const token = request.headers().authorization;
    let json = {};
    if (p.endsWith('/whoami')) json = { role: token === 'Bearer demo' ? 'impl' : 'anon', auth_enabled: true };
    if (p.endsWith('/pipeline/list')) json = { pipelines: [{ id: 'cam1', running: true, config_revision: 'r1' }] };
    if (p.endsWith('/get-config')) {
      configReads++;
      json = { graph: { nodes: [], edges: [] } };
    }
    if (p.endsWith('/metrics')) json = {
      pipelines: { cam1: [stream] },
      resources: { cpu: { current: 96, since_ms: Date.now() - 30000, limit: 95 } },
    };
    if (p.endsWith('/metrics/history')) {
      ranges.push([url.searchParams.get('minutes'), token]);
      json = { samples: [40, 88, 96].map((cpu, i) => ({ cpu, timestamp_ms: Date.now() - (2 - i) * 5000 })) };
    }
    if (p === '/agent/health') {
      healthChecks++;
      return route.fulfill({ status: healthStatus, json: health });
    }
    if (p === '/agent/chat') {
      chats++;
      const body = request.postDataJSON();
      chatRequests.push(body);
      if (body.message === '过期后的问题') {
        return route.fulfill({ status: 403, json: { error: { code: 'invalid_session' } } });
      }
      if (chats > 1) {
        return route.fulfill({ json: { session_id: body.session_id || 'two', reply: '答复 ' + body.message } });
      }
    }
    if (p === '/agent/chat') json = {
      session_id: 'one', reply: '测试', cards: [{ type: 'pipeline_detail', data: {
        id: 'cam1', streams: [stream], inference: [{ node: 'infer', target_fps: 10, actual_fps: 3 }],
        diagnostics: ['检查摄像头和网络'],
      } }],
      pending_action: { action_id: 'a', tool: 'request_ack_alert', target: 'event', title: '确认告警',
        detail: '测试确认', expires_at: Date.now() + 1800 },
    };
    if (p === '/agent/confirm') {
      confirmations++;
      await new Promise(resolve => setTimeout(resolve, 2600));
      json = { ok: true, card: { type: 'action_result', data: { status: 'ok' } }, message: '确认成功' };
    }
    return route.fulfill({ json });
  });
  await page.goto('http://127.0.0.1:5173/');
  const button = name => page.getByRole('button', { name, exact: true }).first();
  await page.getByPlaceholder('Bearer Token').waitFor();
  assert.equal(await page.locator('.agent-ball').count(), 0);
  await page.getByPlaceholder('Bearer Token').fill('demo');
  await page.locator('.login-btn').click();
  await page.getByText('拉流等待恢复', { exact: true }).waitFor();
  assert.deepEqual(ranges, []);
  await page.locator('.resource-trigger.warning').click();

  const modal = page.getByRole('dialog', { name: '资源趋势' });
  await modal.getByText(/峰值 96%/).waitFor();
  await modal.getByText('阈值 95%').waitFor();
  await modal.getByText('暂无有效采样').first().waitFor();
  const updated = page.waitForResponse(r => r.url().endsWith('history?minutes=60'));
  await button('60 分钟').click();
  await updated;
  await modal.getByText(/峰值 96%/).waitFor();
  assert.deepEqual(ranges, [['15', 'Bearer demo'], ['60', 'Bearer demo']]);
  await page.keyboard.press('Escape');
  await modal.waitFor({ state: 'hidden' });
  await page.getByText(/服务器同步/).first().click();
  const ball = page.locator('.agent-ball');
  const dragBall = async (x, y) => {
    const rect = await ball.boundingBox();
    await page.mouse.move(rect.x + 20, rect.y + 20);
    await page.mouse.down();
    await page.mouse.move(x, y, { steps: 5 });
    await page.mouse.up();
    assert.equal(await page.locator('.agent-drawer').count(), 0);
    return ball.boundingBox();
  };
  await button('查看助手连接诊断').waitFor();
  const edge = await dragBall(1, 1);
  assert(Math.abs(edge.x) < 1 && Math.abs(edge.y) < 1);
  const moved = await dragBall(760, 330);
  assert(Math.abs(moved.x - 740) < 1 && Math.abs(moved.y - 310) < 1);
  // A small movement should still count as a click.
  await page.mouse.move(760, 330);
  await page.mouse.down();
  await page.mouse.move(762, 331);
  await page.mouse.up();
  const diagnostics = page.getByRole('region', { name: '助手连接诊断' });
  await diagnostics.getByText('不可达', { exact: true }).waitFor();
  await diagnostics.getByText(/模型网关返回 404/).waitFor();
  assert.equal(await page.getByLabel('给助手发送消息').count(), 0);
  for (const [width, height] of [[390, 780], [1440, 960]]) {
    await page.setViewportSize({ width, height });
    const header = await page.locator('.agent-head').boundingBox();
    const retry = await button('重新检测').boundingBox();
    assert(header.height < 80 && retry.y + retry.height < height, '诊断和重试应在首屏可见');
    assert(await diagnostics.evaluate(el => el.scrollWidth <= el.clientWidth));
    if (process.env.TEST_SHOTS) await page.locator('.agent-drawer').screenshot({
      path: path.join(process.env.TEST_SHOTS, 'agent-offline-' + width + '.png'),
    });
  }
  healthStatus = 404;
  health = { error: { code: 'agent_not_configured', message: 'sensitive-example' } };
  const before = healthChecks;
  await button('重新检测').click();
  await diagnostics.getByText(/AI_STREAM_AGENT_URL/).waitFor();
  assert.equal(healthChecks, before + 1);
  assert.ok(!(await diagnostics.innerText()).includes('sensitive-example'));
  healthStatus = 503;
  await button('重新检测').click();
  await diagnostics.getByText(/无法连接助手服务/).waitFor();
  healthStatus = 200;
  health = { ...online, enabled: false, llm: 'unconfigured', tool_calling: null };
  await button('重新检测').click();
  await diagnostics.getByText('未启用', { exact: true }).waitFor();
  await diagnostics.getByText('不完整', { exact: true }).waitFor();
  assert.equal(chats, 0);
  await page.keyboard.press('Escape');
  await button('查看助手连接诊断').click();
  healthStatus = 200;
  health = online;
  await button('重新检测').click();
  const composer = page.getByLabel('给助手发送消息');
  await composer.fill('保留草稿');
  health = { ...online, backend: 'unreachable' };
  await page.evaluate(() => window.dispatchEvent(new Event('focus')));
  await diagnostics.getByText('不可达', { exact: true }).waitFor();
  health = online;
  await button('重新检测').click();
  await composer.waitFor();
  assert.equal(await composer.inputValue(), '保留草稿');
  assert.equal(chats, 0);
  await button('关闭助手').click();
  await page.setViewportSize({ width: 390, height: 780 });
  const mobile = await ball.boundingBox();
  assert(mobile.x >= 0 && mobile.x + mobile.width <= 390 && mobile.y + mobile.height <= 780);
  const touch = await page.context().newCDPSession(page);
  const dispatchTouch = (type, touchPoints) => touch.send('Input.dispatchTouchEvent', { type, touchPoints });
  await dispatchTouch('touchStart', [{ x: mobile.x + 20, y: mobile.y + 20 }]);
  await dispatchTouch('touchMove', [{ x: 120, y: 420 }]);
  await dispatchTouch('touchEnd', []);
  const dropped = await ball.boundingBox();
  assert(Math.abs(dropped.x - 100) < 2 && Math.abs(dropped.y - 400) < 2);
  assert.equal(await page.locator('.agent-drawer').count(), 0);
  await dispatchTouch('touchStart', [{ x: 120, y: 420 }]);
  await dispatchTouch('touchMove', [{ x: 250, y: 500 }]);
  await dispatchTouch('touchCancel', []);
  assert.deepEqual(await ball.boundingBox(), dropped);
  await touch.detach();
  await ball.tap();
  await composer.waitFor();
  await page.setViewportSize({ width: 1440, height: 960 });
  await page.getByLabel('给助手发送消息').fill('查看管道');
  await page.getByLabel('给助手发送消息').press('Enter');
  await page.getByText('检查摄像头和网络').waitFor();
  await button('确认执行').click();
  assert(await button('历史会话').isDisabled());
  await page.getByText('已确认执行', { exact: false }).first().waitFor();
  assert.equal(confirmations, 1);
  assert.equal(configReads, 1);
  await composer.fill('第一段的草稿');
  await button('新对话').click();
  assert.equal(await composer.inputValue(), '');
  await composer.fill('第二段问题');
  await composer.press('Enter');
  await page.getByText('答复 第二段问题').waitFor();
  assert.equal(chatRequests[1].session_id, undefined);
  await button('历史会话').click();
  const rows = page.locator('.agent-history-open');
  assert.equal(await rows.count(), 2);
  assert.equal(await rows.first().getAttribute('aria-current'), 'true');
  for (const width of [390, 1440]) {
    await page.setViewportSize({ width, height: 780 });
    for (const selector of ['.agent-head', '.agent-history']) {
      assert(await page.locator(selector).evaluate(el => el.scrollWidth <= el.clientWidth));
    }
    if (process.env.TEST_SHOTS) await page.locator('.agent-drawer').screenshot({
      path: path.join(process.env.TEST_SHOTS, 'agent-history-' + width + '.png'),
    });
  }
  await rows.filter({ hasText: '查看管道' }).click();
  await page.getByText('检查摄像头和网络').waitFor();
  assert.equal(await composer.inputValue(), '第一段的草稿');
  await composer.fill('追问');
  await composer.press('Enter');
  await page.getByText('答复 追问').waitFor();
  assert.equal(chatRequests[2].session_id, 'one');
  await page.reload();
  await button('打开 Sevnce AI Pipe 助手').waitFor();
  const restored = await ball.boundingBox();
  assert(Math.abs(restored.x / (page.viewportSize().width - restored.width) - dropped.x / (390 - dropped.width)) < 0.001);
  assert(Math.abs(restored.y / (page.viewportSize().height - restored.height) - dropped.y / (780 - dropped.height)) < 0.001);
  await ball.press('ArrowLeft');
  assert(Math.abs((await ball.boundingBox()).x - restored.x + 12) < 1);
  await ball.press('Home');
  const reset = await ball.boundingBox();
  assert.equal(reset.x + reset.width, 1440 - 24);
  await ball.press('Enter');
  await page.getByText('答复 追问').waitFor();
  await button('历史会话').click();
  await rows.filter({ hasText: '第二段问题' }).click();
  await composer.fill('过期后的问题');
  await composer.press('Enter');
  await button('带入新对话').waitFor();
  assert.equal(chatRequests[3].session_id, 'two');
  await button('带入新对话').click();
  assert.equal(await composer.inputValue(), '过期后的问题');
  assert.equal(chats, 4);
  await button('历史会话').click();
  page.once('dialog', dialog => dialog.accept());
  await button('删除会话 第二段问题').click();
  await rows.filter({ hasText: '第二段问题' }).waitFor({ state: 'detached' });
  assert.equal(await rows.count(), 1);
  assert.equal(confirmations, 1);
  await button('关闭助手').click();
  await button('监控大屏').click();
  await page.locator('.wall .resource-trigger.warning').waitFor();
  await page.locator('.wall-stat').getByText('0/1', { exact: true }).waitFor();
  assert.deepEqual(errors, []);
  console.log('Browser checks passed');
} finally {
  await browser.close();
}
