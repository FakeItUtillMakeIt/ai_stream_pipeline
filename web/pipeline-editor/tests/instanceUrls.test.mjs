import { build } from 'esbuild';
import { createRequire } from 'module';
import assert from 'assert';

await build({
  entryPoints: ['src/graph/instanceUrls.ts'],
  bundle: true,
  platform: 'node',
  format: 'cjs',
  outfile: '/tmp/opencode/instanceUrls.test.cjs',
  logLevel: 'silent',
});

const require = createRequire(import.meta.url);
const { ensureInstanceSinkUrls } = require('/tmp/opencode/instanceUrls.test.cjs');

const base = {
  id: 'template1',
  graph: {
    nodes: [
      { id: 'src1', type: 'file_source', params: { url: 'rtsp://camera-a' } },
      {
        id: 'sink1',
        type: 'rtmp_sink',
        params: {
          output_url: 'rtmp://localhost/live/child_intrusion_fighting',
          play_url: '/live/child_intrusion_fighting/index.m3u8',
        },
      },
    ],
    edges: [],
  },
};

const a = ensureInstanceSinkUrls(structuredClone(base), 'template1_2');
const b = ensureInstanceSinkUrls(structuredClone(base), 'template1_3');
assert.equal(a.graph.nodes[1].params.output_url, 'rtmp://localhost/live/template1_2');
assert.equal(a.graph.nodes[1].params.play_url, '/live/template1_2/index.m3u8');
assert.equal(b.graph.nodes[1].params.output_url, 'rtmp://localhost/live/template1_3');
assert.notEqual(a.graph.nodes[1].params.output_url, b.graph.nodes[1].params.output_url);

const absolute = ensureInstanceSinkUrls(structuredClone(base), 'cam 01');
assert.equal(absolute.graph.nodes[1].params.play_url, '/live/cam_01/index.m3u8');

const manual = {
  id: 'p1',
  graph: {
    nodes: [
      { id: 'sink1', type: 'rtmp_sink', params: { output_url: 's3://bucket/out.mp4', play_url: 'https://cdn.example/video.mp4' } },
    ],
    edges: [],
  },
};
const untouched = ensureInstanceSinkUrls(structuredClone(manual), 'p1');
assert.equal(untouched.graph.nodes[0].params.output_url, 's3://bucket/out.mp4');
assert.equal(untouched.graph.nodes[0].params.play_url, 'https://cdn.example/video.mp4');

const signed = structuredClone(base);
signed.graph.nodes[0].params.url = 'rtsp://template1:pass@template1/camera';
signed.graph.nodes[1].params = {
  output_url: 'rtmp://template1/live/template1?key=template1',
  play_url: 'https://live/live/template1/index.m3u8?key=template1',
};
const copy = ensureInstanceSinkUrls(signed, 'template1_copy');
assert.equal(copy.graph.nodes[0].params.url, 'rtsp://template1:pass@template1/camera');
assert.equal(copy.graph.nodes[1].params.output_url, 'rtmp://template1/live/template1_copy?key=template1');
assert.equal(copy.graph.nodes[1].params.play_url, 'https://live/live/template1_copy/index.m3u8?key=template1');
console.log('instanceUrls tests passed');
