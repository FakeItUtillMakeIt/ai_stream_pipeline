#!/usr/bin/env python3
"""Read-only local service, inference progress and storage checks for cron."""
import argparse
import http.client
import json
import os
from pathlib import Path
import stat
import sys
import time

MIB = 1024 * 1024


def get(port, path):
    connection = http.client.HTTPConnection('127.0.0.1', port, timeout=5)
    try:
        token = os.environ.get('AI_STREAM_API_TOKEN')
        headers = {'Authorization': 'Bearer ' + token} if token else {}
        connection.request('GET', path, headers=headers)
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f'{path} HTTP {response.status}')
        return json.load(response)
    finally:
        connection.close()


def check_service(port, expected, interval):
    issues = []
    health = get(port, '/health')
    if health['status'] != 'healthy':
        issues.append('api_unhealthy')
    if health['recovery']['status'] != 'ready':
        issues.append('recovery_' + health['recovery']['status'])
    if not health['alert_storage']['ok']:
        issues.append('alert_storage')
    metrics = get(port, '/api/v1/metrics')
    issues.extend('resource_' + key for key in metrics['resources']['warnings'])
    if not expected:
        return issues

    def detectors(data, name):
        return {n['node']: n for n in data['inference']['nodes'] if n['pipeline'] == name}

    time.sleep(interval)
    latest = get(port, '/api/v1/metrics')
    running = {p['id'] for p in get(port, '/api/v1/pipeline/list')['pipelines'] if p['running']}
    for name in expected:
        if name not in running:
            issues.append(f'{name}:not_running')
            continue
        for node in latest['pipelines'].get(name, []):
            if node['type'] == 'rtsp_source' and node['stream_state'] != 'connected':
                issues.append(f"{name}:rtsp_{node['stream_state']}")
        first, last = detectors(metrics, name), detectors(latest, name)
        if not first or first.keys() != last.keys() or any(
                last[k]['completed_count'] <= first[k]['completed_count'] for k in first):
            issues.append(f'{name}:inference_not_advancing')
        if any(last[k]['failed_count'] > first[k]['failed_count'] for k in first.keys() & last.keys()):
            issues.append(f'{name}:inference_failed')
    return issues


def directory_bytes(root):
    # Do not follow symlinks. Report scan errors instead of trusting partial totals.
    total = 0
    with os.scandir(root) as entries:
        for entry in entries:
            try:
                info = entry.stat(follow_symlinks=False)
                if stat.S_ISREG(info.st_mode):
                    total += info.st_size
                elif stat.S_ISDIR(info.st_mode):
                    total += directory_bytes(entry.path)
            except FileNotFoundError:  # a concurrent rotation or expiry
                continue
    return total


def storage(path, limit, reserve):
    if not path.is_dir():
        raise NotADirectoryError(str(path))
    fs = os.statvfs(path)
    free = fs.f_bavail * fs.f_frsize // MIB
    report = dict(path=str(path), free_mb=free, limit_mb=limit)
    issues = []
    if free < reserve:
        issues.append(f'{path}:low_space')
    if fs.f_files and not fs.f_favail:
        issues.append(f'{path}:no_inodes')
    if limit:
        used = directory_bytes(path)
        report['used_mb'] = round(used / MIB, 2)
        if used > limit * MIB:
            issues.append(f'{path}:over_budget')
    return report, issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--expect', action='append', default=[], help='expected detection pipeline ID')
    parser.add_argument('--interval', type=int, default=5, help='progress check interval in seconds')
    parser.add_argument('--storage', nargs=2, action='append', default=[], metavar=('DIR', 'MAX_MIB'))
    parser.add_argument('--min-free-mb', type=int, default=1024)
    args = parser.parse_args()
    if not 0 < args.port < 65536 or args.interval <= 0 or args.min_free_mb < 0:
        parser.error('invalid port, interval or free space')
    if any(not limit.isdecimal() for _, limit in args.storage):
        parser.error('storage budgets must be non-negative integers')
    try:
        issues = check_service(args.port, args.expect, args.interval)
    except (OSError, http.client.HTTPException, KeyError, ValueError, TypeError, RuntimeError) as exc:
        # Do not include tokens, response bodies or stream URLs in monitoring logs.
        issues = [str(exc) if isinstance(exc, RuntimeError) else 'api_' + type(exc).__name__]
    reports = []
    for root, limit in args.storage:
        try:
            report, errors = storage(Path(root), int(limit), args.min_free_mb)
            reports.append(report)
            issues.extend(errors)
        except OSError as exc:
            issues.append(f'{root}:{type(exc).__name__}')
    print(json.dumps(dict(ok=not issues, issues=issues, storage=reports), ensure_ascii=False))
    return int(bool(issues))


if __name__ == '__main__':
    sys.exit(main())
