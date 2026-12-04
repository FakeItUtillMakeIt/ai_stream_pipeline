// 实施台卡片布局回归：
// 预览框高度必须是确定值（不依赖 aspect-ratio 的固有尺寸传递）。
// 背景：Chromium 在 grid 行内动态挂载 aspect-ratio+百分比宽度 的盒子时，
// 行轨道高度不会正确重算，运行卡片被 overflow:hidden 裁掉按钮区。
import { readFileSync } from 'fs';
import assert from 'assert';

const css = readFileSync('src/styles.css', 'utf8');
const pcv = css.match(/\.pcv \{[^}]*\}/);
assert.ok(pcv, '.pcv 规则缺失');
// 卡片区已是 flex-wrap（grid 行动态尺寸缺陷不再适用），容器用源宽高比
assert.ok(/aspect-ratio/.test(pcv[0]), '.pcv 必须用 aspect-ratio（源宽高缩放）');
const pcvVideo = css.match(/\.pcv-video \{[^}]*\}/);
assert.ok(pcvVideo && /object-fit:\s*contain/.test(pcvVideo[0]), '.pcv-video 必须 contain（完整画面）');

// 卡片区必须 flex-wrap（grid 行动态尺寸缺陷会裁剪详情/按钮）
const grid = css.match(/\.impl-grid \{[^}]*\}/);
assert.ok(grid && /display:\s*flex/.test(grid[0]) && /flex-wrap:\s*wrap/.test(grid[0]),
  '.impl-grid 必须 flex-wrap');
// 详情框内部滚动兜底
const diag = css.match(/\.impl-diagbox \{[^}]*\}/);
assert.ok(diag && /overflow-y:\s*auto/.test(diag[0]), '.impl-diagbox 必须可滚动');

// 卡片不拉伸（flex-grow:0）：最后一排与上排列宽对齐
const card = css.match(/\.impl-card \{[^}]*\}/);
assert.ok(card && /flex:\s*0 0/.test(card[0]), '.impl-card 必须 flex-grow:0（末排对齐）');

console.log('implCardLayout tests passed');
