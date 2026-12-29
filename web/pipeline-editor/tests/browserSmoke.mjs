// Test the production bundle with deterministic, loopback-only API fixtures.
import { chromium } from 'playwright-core';
import assert from 'node:assert/strict';
import path from 'node:path';

const browser = await chromium.launch({
  executablePath: process.env.CHROME_BIN || undefined,
  headless: true,
});
try {
  const page = await browser.newPage({ viewport: { width: 1440, height: 960 } });
  page.setDefaultTimeout(10000);
  const errors = [];
  const ranges = [];
  let configReads = 0;
  let confirmations = 0;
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
    if (p === '/agent/health') json = { ok: true, enabled: true, tool_calling: true };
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
  await button('打开 Sevnce AI Pipe 助手').click();
  await page.getByLabel('给助手发送消息').fill('查看管道');
  await page.getByLabel('给助手发送消息').press('Enter');
  await page.getByText('检查摄像头和网络').waitFor();
  await button('确认执行').click();
  await page.getByText('已确认执行', { exact: false }).first().waitFor();
  assert.equal(confirmations, 1);
  assert.equal(configReads, 1);
  await button('关闭助手').click();
  await button('监控大屏').click();
  await page.locator('.wall .resource-trigger.warning').waitFor();
  await page.locator('.wall-stat').getByText('0/1', { exact: true }).waitFor();
  assert.deepEqual(errors, []);
  console.log('Browser checks passed');
} finally {
  await browser.close();
}
