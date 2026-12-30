"""CPU-only checks for the opt-in GPU runner and deployment inspection."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import rtsp_soak as soak

sys.path.insert(0, str(soak.ROOT / 'scripts'))
import check_runtime as runtime


def snapshot(frames, state='connected'):
    return {
        'resources': {'warnings': []}, 'alert_storage': {'ok': True},
        'pipelines': {'a': [{'type': 'rtsp_source', 'stream_state': state}]},
        'inference': {
            'nodes': [dict(pipeline='a', role='stream', node='detect', failed_count=0,
                           completed_count=frames, batched=True)],
            'batch_workers': [{'failed_batches': 0}],
        },
    }


class SoakTest(unittest.TestCase):
    def test_isolated_graph(self):
        graph = soak.pipeline('a', 'rtsp://127.0.0.1/sample', '/tmp/test.engine')['graph']
        nodes = {n['id']: n for n in graph['nodes']}
        self.assertEqual(nodes.keys(), soak.NODES)
        self.assertTrue(all({e['from'], e['to']} <= nodes.keys() for e in graph['edges']))
        self.assertEqual(nodes['src1']['params']['url'], 'rtsp://127.0.0.1/sample')
        self.assertEqual(nodes['infer_yolov8']['params']['detector_config']['model_path'],
                         '/tmp/test.engine')

    def test_recovery_requires_connection_and_new_detection(self):
        self.assertEqual(soak.counts(snapshot(12, 'recovering'), {'a'}), {})
        self.assertEqual(soak.counts(snapshot(12), {'a'}), {'a': 12})
        runner = object.__new__(soak.Soak)
        runner.names = {'a'}
        runner.args = soak.argparse.Namespace(timeout=5)
        with patch.object(runner, 'api', side_effect=[snapshot(12), snapshot(13)]) as api, \
             patch.object(soak, 'emit'), patch.object(soak.time, 'sleep'):
            runner.wait_for_frames('reconnected', soak.time.monotonic(), {'a': 12})
            self.assertEqual(api.call_count, 2)

    def test_failures_stop_test(self):
        for key, counter in (('nodes', 'failed_count'), ('batch_workers', 'failed_batches')):
            data = snapshot(1)
            data['inference'][key][0][counter] = 1
            with self.assertRaises(RuntimeError):
                soak.counts(data, {'a'})

    def test_abort_cleans_up_children_and_does_not_inherit_deployment(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            with patch.dict(soak.os.environ, AI_STREAM_STATE_DIR='/other', MTX_RTSPADDRESS=':8554'):
                runner = soak.Soak(soak.argparse.Namespace(streams=1, engine=work / 'source.engine'), work)
            self.assertNotIn('AI_STREAM_STATE_DIR', runner.env)
            self.assertNotIn('MTX_RTSPADDRESS', runner.env)
            try:
                runner.start('media', [sys.executable, '-c', 'import time; time.sleep(60)'])
                process = runner.children['media']
                with self.assertRaises(FileNotFoundError):
                    runner.start('server', [work / 'nonexistent'])
            finally:
                runner.close()
            self.assertIsNotNone(process.poll())
            self.assertFalse(runner.children)

    def test_final_stall_is_not_hidden_by_high_average(self):
        runner = object.__new__(soak.Soak)
        runner.names = {'a'}
        runner.args = soak.argparse.Namespace(interval=5, min_fps=1)
        rows = [(0, {'a': 0}, {}), (5, {'a': 100}, {}), (10, {'a': 100}, {})]
        with patch.object(runner, 'sample', side_effect=rows), patch.object(soak.time, 'sleep'):
            with self.assertRaisesRegex(RuntimeError, 'stalled'):
                runner.measure(10)

    def test_abnormal_server_exit_is_not_a_successful_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            runner = soak.Soak(soak.argparse.Namespace(streams=1, engine=work / 'source.engine'), work)
            runner.start('server', [sys.executable, '-c', 'raise SystemExit(3)'])
            runner.children['server'].wait(timeout=5)
            with self.assertRaisesRegex(RuntimeError, 'server shutdown failed: 3'):
                runner.close()

    def test_rate_per_stream_and_growth_limits(self):
        self.assertEqual(soak.rates({'a': 1}, {'a': 51}, 2, 25), {'a': 25})
        for final in ({'a': 51}, {'a': 100, 'b': 1}, {'a': 100, 'b': 50}):
            with self.assertRaises(RuntimeError):
                soak.rates({'a': 1, 'b': 1}, final, 2, 25)
        self.assertEqual(soak.growth({'fds': 5}, {'fds': 6}, {'fds': 1}), {'fds': 1})
        for observed in (-1, 7):
            with self.assertRaises(RuntimeError):
                soak.growth({'gpu_mb': 5}, {'gpu_mb': observed}, {'gpu_mb': 1})


class InspectionTest(unittest.TestCase):
    def test_only_requested_streams_must_progress(self):
        health = dict(status='healthy', recovery={'status': 'ready'}, alert_storage={'ok': True})
        listing = {'pipelines': [dict(id='a', running=True)]}
        with patch.object(runtime, 'get', side_effect=[health, snapshot(1), snapshot(2), listing]):
            self.assertEqual(runtime.check_service(8080, ['a'], 0), [])
        after = snapshot(3)
        after['inference']['nodes'][0]['failed_count'] = 1
        with patch.object(runtime, 'get', side_effect=[health, snapshot(1), after, listing]):
            self.assertEqual(runtime.check_service(8080, ['a'], 0), ['a:inference_failed'])
        health['recovery']['status'] = 'degraded'
        before = snapshot(2)
        before['resources']['warnings'] = ['disk']
        with patch.object(runtime, 'get', side_effect=[health, before, snapshot(2, 'stalled'), listing]):
            self.assertCountEqual(runtime.check_service(8080, ['a', 'b'], 0), [
                'recovery_degraded', 'resource_disk', 'a:rtsp_stalled',
                'a:inference_not_advancing', 'b:not_running'])

    def test_capacity_is_read_only_and_does_not_follow_links(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            evidence = root / 'evidence'
            evidence.mkdir()
            (root / 'unrelated').write_bytes(b'outside')
            (evidence / 'link').symlink_to(root)
            file = evidence / 'video.mp4'
            with file.open('wb') as stream:
                stream.truncate(runtime.MIB + 1)
            self.assertEqual(runtime.directory_bytes(evidence), runtime.MIB + 1)
            _, issues = runtime.storage(evidence, 1, 10**15)
            self.assertCountEqual(issues, [f'{evidence}:low_space', f'{evidence}:over_budget'])
            self.assertEqual(file.stat().st_size, runtime.MIB + 1)
            with patch.object(runtime, 'directory_bytes', side_effect=AssertionError):
                runtime.storage(evidence, 0, 0)


if __name__ == '__main__':
    unittest.main()
