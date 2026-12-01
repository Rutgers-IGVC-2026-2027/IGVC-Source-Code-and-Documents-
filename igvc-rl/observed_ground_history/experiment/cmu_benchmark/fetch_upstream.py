"""Fetch only the pinned two-package source set; verify official Git blob IDs."""
import hashlib
import json
import sys
import urllib.request
from pathlib import Path


def fetch(destination):
    manifest = json.loads(Path(__file__).with_name('SOURCE.json').read_text())
    for entry in manifest['files']:
        url = ('https://raw.githubusercontent.com/' + manifest['repo'] + '/' +
               manifest['pin'] + '/' + entry['path'])
        # ASSUMPTION (tunable; bounded retrieval): allow 60 s per pinned source file.
        content = urllib.request.urlopen(url, timeout=60).read()
        blob = b'blob ' + str(len(content)).encode() + b'\0' + content
        if hashlib.sha1(blob).hexdigest() != entry['git_blob']:
            raise ValueError('upstream Git blob mismatch: ' + entry['path'])
        if hashlib.sha256(content).hexdigest() != entry['sha256']:
            raise ValueError('upstream SHA-256 mismatch: ' + entry['path'])
        path = destination / Path(entry['path']).relative_to('src/base_autonomy')
        path.parent.mkdir(parents=True, exist_ok=True)
        # Preserve existing source; choose a fresh task-owned destination.
        with path.open('xb') as output:
            output.write(content)
    print('Verified', len(manifest['files']), 'pinned upstream files')


if __name__ == '__main__':
    fetch(Path(sys.argv[1]))
