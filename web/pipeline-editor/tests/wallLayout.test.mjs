import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const css = readFileSync('src/components/wall.css', 'utf8');
const rule = (selector) => {
  const escaped = selector.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  return css.match(new RegExp(`${escaped}\\s*\\{([^}]*)\\}`))?.[1] ?? '';
};

assert.match(rule('.wall-left'), /overflow-y:\s*auto/);
assert.match(rule('.wall-left > .wall-panel'), /flex:\s*none/);
assert.match(rule('.wall-panel-head'), /flex:\s*none/);
console.log('wallLayout tests passed');
