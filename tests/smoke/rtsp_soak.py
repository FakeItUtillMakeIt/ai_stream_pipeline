#!/usr/bin/env python3
"""Linux GPU soak test. Only manages child processes on private loopback ports."""
import argparse
import collections
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
HOST = '127.0.0.1'
GRAPH = ROOT / 'config/pipelines/media_ai_plane_demo.json'
NODES = {'src1', 'decode1', 'media_color1', 'tee1', 'ai_sample', 'preprocess_det', 'infer_yolov8'}
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def emit(event, **values):
    print(json.dumps(dict(event=event, **values), allow_nan=False), flush=True)


def pipeline(name, url, engine, with_rules=False):
    graph = json.loads(GRAPH.read_text())['graph']
    graph['nodes'] = [n for n in graph['nodes'] if n['id'] in NODES]
    graph['edges'] = [e for e in graph['edges'] if {e['from'], e['to']} <= NODES]
    nodes = {n['id']: n for n in graph['nodes']}
    if nodes.keys() != NODES:
        raise ValueError('demo graph missing required nodes')
    nodes['src1'].update(type='rtsp_source', params=dict(
        url=url, source_id=name, reconnect_attempts=3, recovery_interval_s=2))
    nodes['infer_yolov8']['params']['detector_config'].update(
        model_path=str(engine), batch_inference=True)
    if with_rules:
        rules = ['person_intrusion', 'person_loitering', 'human_gathering', 'absence',
                 'sleep_on_duty', 'fall_down', 'falling', 'missing_helmet',
                 'missing_safety_belt', 'missing_work_clothes', 'smoking', 'phone_call',
                 'moving_phone_call', 'rising']
        graph['nodes'].extend([
            dict(id='track', type='tracker', params=dict(tracker_type='ocsort', sub_stream_id=name)),
            dict(id='alert', type='alert', params=dict(process_type='parallel',
                 rules=[dict(type=r, params=dict(name=r)) for r in rules]))])
        graph['edges'].extend([{'from': 'infer_yolov8', 'to': 'track'},
                               {'from': 'track', 'to': 'alert'}])
    return dict(id=name, graph=graph)


def resources(pid, system):
    proc = Path('/proc') / str(pid)
    return dict(rss_mb=int((proc / 'statm').read_text().split()[1]) *
                os.sysconf('SC_PAGE_SIZE') // (1024 * 1024),
                threads=len(os.listdir(proc / 'task')), fds=len(os.listdir(proc / 'fd')),
                gpu_mb=system['gpu_memory_mb'])


def growth(first, last, limits):
    delta = {key: last[key] - value for key, value in first.items()
             if min(value, last[key]) >= 0}
    for key, limit in limits.items():
        if limit is not None and (key not in delta or delta[key] > limit):
            raise RuntimeError(f'{key} growth {delta.get(key)} exceeds {limit} or unavailable')
    return delta


def counts(metrics, names):
    nodes = metrics['inference']['nodes']
    if any(n['failed_count'] for n in nodes) or any(
            w['failed_batches'] for w in metrics['inference']['batch_workers']):
        raise RuntimeError('inference failed')
    if not metrics['alert_storage']['ok']:
        raise RuntimeError('alert storage unhealthy')
    connected = {name for name, nodes_ in metrics['pipelines'].items()
                 if any(n['type'] == 'rtsp_source' and n['stream_state'] == 'connected'
                        for n in nodes_)}
    live = names & connected
    return {n['pipeline']: n['completed_count'] for n in nodes
            if n['pipeline'] in live and n['batched']}


def rates(first, last, elapsed, minimum):
    if first.keys() != last.keys():
        raise RuntimeError('stream disappeared during sampling')
    fps = {k: (last[k] - v) / elapsed for k, v in first.items()}
    slow = [k for k, v in fps.items() if v <= 0 or v < minimum]
    if slow:
        raise RuntimeError(f'below {minimum} fps or stalled: {fps}')
    return {k: round(v, 2) for k, v in fps.items()}


def free_port():
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        return sock.getsockname()[1]


class Soak:
    def __init__(self, args, work):
        self.args = args
        self.work = work
        self.names = {f'cam{i}' for i in range(args.streams)}
        self.token = secrets.token_hex(24)
        self.children = {}
        self.tail = collections.deque(maxlen=24)
        self.env = {k: v for k, v in os.environ.items()
                    if not k.startswith(('AI_STREAM_', 'MTX_'))}
        self.rtsp = free_port()
        self.url = f'rtsp://{HOST}:{self.rtsp}/sample'
        (work / 'mtx.yml').write_text(f"""rtspAddress: {HOST}:{self.rtsp}
rtspTransports: [tcp]
rtmp: no
hls: no
webrtc: no
srt: no
paths:
  sample:
""")
        # Keep the test engine reference stable across server recovery.
        self.engine = work / 'detect.engine'
        self.engine.symlink_to(args.engine.resolve())
        config = work / 'config/logging'
        config.mkdir(parents=True)
        (config / 'logging.json').write_text(json.dumps({
            'level': 'warn', 'max_file_size_mb': 2, 'max_files': 2, 'include_date_in_name': False
        }))

    def start(self, name, command, **env):
        process = subprocess.Popen(command, cwd=self.work, env={**self.env, **env},
                                   stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        self.children[name] = process

        def drain():
            with process.stdout as output:
                for line in output:
                    self.tail.append(name + ': ' + line[:500].decode(errors='replace').rstrip())
        threading.Thread(target=drain, daemon=True).start()

    def stop(self, name, crash=False):
        process = self.children[name]
        if process.poll() is None:
            if crash:
                process.kill()
            else:
                process.terminate()
            try:
                process.wait(timeout=12)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise RuntimeError(f'{name} shutdown timed out')
        del self.children[name]
        if name == 'server' and not crash and process.returncode != 0:
            raise RuntimeError(f'server shutdown failed: {process.returncode}')

    def close(self):
        errors = []
        for name in reversed(list(self.children)):
            try:
                self.stop(name)
            except RuntimeError as exc:
                errors.append(str(exc))
        if errors:
            raise RuntimeError(str(errors))

    def check(self):
        for name, process in self.children.items():
            if process.poll() is not None:
                raise RuntimeError(f'{name} exited with {process.returncode}')

    def api(self, path, body=None, timeout=30):
        self.check()
        request = urllib.request.Request(f'http://{HOST}:{self.port}/{path}',
                                         headers={'Authorization': 'Bearer ' + self.token,
                                                  'Content-Type': 'application/json'},
                                         data=None if body is None else json.dumps(body).encode())
        with OPENER.open(request, timeout=timeout) as response:
            return json.load(response)

    def media(self):
        self.start('media', [self.args.mediamtx, 'mtx.yml'])
        deadline = time.monotonic() + 10
        while True:
            self.check()
            try:
                with socket.create_connection((HOST, self.rtsp), timeout=1):
                    break
            except OSError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(.1)
        self.start('publisher', ['ffmpeg', '-nostdin', '-v', 'warning', '-re', '-stream_loop',
                                 '-1', '-i', str(self.args.video.resolve()), '-an',
                                 '-c:v', 'copy', '-rtsp_transport', 'tcp', '-f', 'rtsp', self.url])
        time.sleep(1)
        self.check()

    def server(self, deadline):
        self.port = free_port()
        self.start('server', [self.args.server.resolve(), HOST, str(self.port)],
                   AI_STREAM_STATE_DIR=str(self.work / 'state'), AI_STREAM_API_TOKEN=self.token,
                   AI_STREAM_BATCH_INFERENCE='1', AI_STREAM_BATCH_MAX='8',
                   AI_STREAM_BATCH_WAIT_MS='25', OPENBLAS_NUM_THREADS='1')
        while time.monotonic() < deadline:
            try:
                if self.api('ready', timeout=2)['status'] == 'ready':
                    return
            except urllib.error.HTTPError as exc:
                if exc.code != 503 or json.load(exc)['status'] != 'starting':
                    raise
            except (urllib.error.URLError, TimeoutError):
                pass
            time.sleep(.2)
        raise RuntimeError('server readiness timeout')

    def wait_for_frames(self, event, since, previous):
        # A restored process has fresh counters. A reconnected one must advance
        # beyond the counters observed while the publisher was offline.
        pending = self.names.copy()
        while time.monotonic() - since < self.args.timeout:
            current = counts(self.api('api/v1/metrics', timeout=3), self.names)
            pending = {k for k in self.names if current.get(k, 0) <= previous.get(k, 0)}
            elapsed = time.monotonic() - since
            if not pending and elapsed <= self.args.timeout:
                emit(event, seconds=round(elapsed, 2), streams=len(current))
                return
            time.sleep(.5)
        raise RuntimeError(f'{event} timeout, pending {sorted(pending)}')

    def sample(self):
        metrics = self.api('api/v1/metrics', timeout=5)
        frames = counts(metrics, self.names)
        if frames.keys() != self.names:
            raise RuntimeError(f'missing live streams: {sorted(self.names - frames.keys())}')
        if self.args.with_rules:
            alerts = {name: n for name in self.names for n in metrics['pipelines'][name]
                      if n['type'] == 'alert'}
            if alerts.keys() != self.names:
                raise RuntimeError('missing alert nodes')
            # Use cumulative packet counters so a stalled rule worker cannot pass on
            # detector throughput or a stale instantaneous FPS reading alone.
            frames.update({f'{k}/alert': n['total_packets'] for k, n in alerts.items()})
        usage = resources(self.children['server'].pid, metrics['system'])
        emit('sample', time=round(time.time(), 2), completed=frames, **usage)
        return time.monotonic(), frames, usage

    def measure(self, duration):
        start, first, initial = self.sample()
        last = first
        remaining = duration
        while True:
            # Avoid taking two final samples only milliseconds apart.
            delay = remaining if remaining < self.args.interval + 0.5 else self.args.interval
            time.sleep(delay)
            now, current, usage = self.sample()
            stalled = [k for k in last if current[k] <= last[k]]
            if stalled:
                raise RuntimeError(f'stalled pipeline or counter reset: {stalled}')
            remaining = start + duration - now
            if remaining <= 0:
                break
            last = current
        fps = rates(first, current, now - start, self.args.min_fps)
        emit('window', seconds=round(now - start, 2), fps=fps, growth=growth(initial, usage, {}))
        return initial, usage

    def disconnect(self):
        self.check()
        self.stop('media')
        self.stop('publisher')
        time.sleep(self.args.outage)
        metrics = self.api('api/v1/metrics')
        offline = {k for k, nodes in metrics['pipelines'].items()
                   if any(n['stream_state'] in ('reconnecting', 'recovering') for n in nodes)}
        if offline != self.names:
            raise RuntimeError(f'outage not observed for {self.names - offline}')
        before = {n['pipeline']: n['completed_count'] for n in metrics['inference']['nodes']}
        if before.keys() != self.names:
            raise RuntimeError('lost inference counters during outage')
        since = time.monotonic()
        self.media()
        self.wait_for_frames('reconnected', since, before)

    def run(self):
        emit('config', streams=self.args.streams, duration=self.args.duration, faults=self.args.faults,
             min_fps=self.args.min_fps, restart=self.args.restart)
        self.media()
        self.server(time.monotonic() + self.args.timeout)
        for name in sorted(self.names):
            self.api('api/v1/pipeline/build', pipeline(name, self.url, self.engine, self.args.with_rules))
            self.api('api/v1/pipeline/start', dict(id=name))
        self.wait_for_frames('started', time.monotonic(), {})
        for index in range(self.args.faults + 1):
            if index:
                self.disconnect()
            time.sleep(self.args.warmup)
            initial, end = self.measure(self.args.duration / (self.args.faults + 1))
            if not index:
                baseline = initial
        limits = {key: getattr(self.args, 'max_' + key) for key in end}
        emit('resource_growth', delta=growth(baseline, end, limits))
        if self.args.restart:
            self.check()
            since = time.monotonic()
            self.stop('server', crash=True)
            self.server(since + self.args.timeout)
            self.wait_for_frames('restored', since, {})
            time.sleep(self.args.warmup)
            self.measure(10)
        self.check()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--video', type=Path, default=ROOT / 'tests/data/sample_5s.mp4')
    parser.add_argument('--with-rules', action='store_true', help='include tracker and 14 human alert rules')
    parser.add_argument('--server', type=Path, default=ROOT / 'build/examples/http_server/ai_stream_server')
    parser.add_argument('--mediamtx', default='mediamtx')
    parser.add_argument('--restart', action='store_true', help='kill and restore the test server')
    for key, default in dict(streams=8, duration=600, warmup=10, faults=2, outage=5,
                             interval=5, timeout=90, min_fps=23).items():
        parser.add_argument('--' + key.replace('_', '-'), type=int, default=default)
    for key in ('rss-mb', 'gpu-mb', 'threads', 'fds'):
        parser.add_argument('--max-' + key, type=int, help='max growth since first warmup')
    args = parser.parse_args()
    if not args.video.is_file():
        parser.error('video must exist')
    if not args.engine.is_file() or not args.server.is_file():
        parser.error('engine and server must exist')
    if '/' in args.mediamtx:
        args.mediamtx = str(Path(args.mediamtx).resolve())
    if any(value is not None and value < 0 for key, value in vars(args).items()
           if key.startswith('max_')):
        parser.error('growth limits cannot be negative')
    if (min(args.faults, args.min_fps, args.warmup) < 0 or
            min(args.streams, args.interval, args.outage, args.timeout) < 1 or
            args.duration < 10 * (args.faults + 1)):
        parser.error('invalid values, each measurement window must last at least 10s')
    return args


def main():
    args = parse_args()
    with tempfile.TemporaryDirectory(prefix='rtsp-soak-') as directory:
        test = Soak(args, Path(directory))
        try:
            try:
                test.run()
            finally:
                test.close()
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            print('\n'.join(test.tail), file=sys.stderr)
            emit('failed', reason=str(exc))
            return 1
    emit('passed')
    return 0


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    sys.exit(main())
