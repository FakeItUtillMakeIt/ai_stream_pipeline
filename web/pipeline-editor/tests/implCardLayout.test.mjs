// 实施台卡片布局回归：
// 预览框高度必须是确定值（不依赖 aspect-ratio 的固有尺寸传递）。
// 背景：Chromium 在 grid 行内动态挂载 aspect-ratio+百分比宽度 的盒子时，
// 行轨道高度不会正确重算，运行卡片被 overflow:hidden 裁掉按钮区。
import { readFileSync } from 'fs';
import assert from 'assert';

const css = readFileSync('src/styles.css', 'utf8');
const pcv = css.match(/\.pcv \{[^}]*\}/);
assert.ok(pcv, '.pcv 规则缺失');
assert.ok(!/aspect-ratio/.test(pcv[0]), '.pcv 不得使用 aspect-ratio（grid 行动态尺寸缺陷）');
assert.ok(/height:\s*\d+px/.test(pcv[0]), '.pcv 必须有确定像素高度');

// 卡片区必须 flex-wrap（grid 行动态尺寸缺陷会裁剪详情/按钮）
const grid = css.match(/\.impl-grid \{[^}]*\}/);
assert.ok(grid && /display:\s*flex/.test(grid[0]) && /flex-wrap:\s*wrap/.test(grid[0]),
  '.impl-grid 必须 flex-wrap');
// 详情框内部滚动兜底
const diag = css.match(/\.impl-diagbox \{[^}]*\}/);
assert.ok(diag && /overflow-y:\s*auto/.test(diag[0]), '.impl-diagbox 必须可滚动');

console.log('implCardLayout tests passed');
