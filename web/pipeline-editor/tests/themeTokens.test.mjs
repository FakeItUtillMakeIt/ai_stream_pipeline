// 主题完整性回归：
// 1) 所有视图 css 引用的 var(--x) 必须在 theme.css（或本文件局部）有定义；
// 2) 用户可见文案不得出现 "NVENC"（Global Constraint：统一叫硬件编码会话）。
import { readFileSync, readdirSync } from 'fs';
import assert from 'assert';
import path from 'path';

const SRC = 'src';
const cssFiles = [
  'styles.css',
  'components/wall.css',
  ...readdirSync(path.join(SRC, 'styles')).filter((f) => f.endsWith('.css')).map((f) => `styles/${f}`),
];

// 收集定义：theme.css 的 :root 块 + 各文件内局部自定义属性定义
const defined = new Set();
const used = new Map(); // token -> [files]
for (const f of cssFiles) {
  const text = readFileSync(path.join(SRC, f), 'utf8');
  for (const m of text.matchAll(/(--[a-z0-9-]+)\s*:/g)) defined.add(m[1]);
  for (const m of text.matchAll(/var\((--[a-z0-9-]+)/g)) {
    if (!used.has(m[1])) used.set(m[1], []);
    used.get(m[1]).push(f);
  }
}
const missing = [...used.keys()].filter((t) => !defined.has(t));
assert.deepStrictEqual(missing, [], `未定义却被引用的 token: ${missing.map((t) => `${t} (${used.get(t).join(',')})`).join('; ')}`);

// 用户可见文案检查（tsx 中的 title/文本；开发者日志不在范围）
const wall = readFileSync(path.join(SRC, 'components/WallView.tsx'), 'utf8');
assert.ok(!/NVENC/.test(wall), 'WallView 用户可见文案含 NVENC 字样');

console.log('themeTokens tests passed');
