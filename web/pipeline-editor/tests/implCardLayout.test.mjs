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

console.log('implCardLayout tests passed');
