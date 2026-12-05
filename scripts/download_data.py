import hashlib
import json
from pathlib import Path
import time
import urllib.request

URL = 'https://www.kaggle.com/api/v1/datasets/download/bittlingmayer/amazonreviews'
EXPECTED = '84900f1c3e34c43000ef0c00082b9eafcc69ead0d03661a70cf2095b97b41670'
OUT = Path('data/raw')


def checksum(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    archive = OUT / 'amazonreviews.zip'
    elapsed = None
    if not archive.exists():
        started = time.monotonic()
        temporary = OUT / 'amazonreviews.zip.part'
        request = urllib.request.Request(URL, headers={'User-Agent': 'distributed-ml-coursework'})
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open('wb') as f:
            for block in iter(lambda: response.read(1024 * 1024), b''):
                f.write(block)
        elapsed = time.monotonic() - started
        if checksum(temporary) != EXPECTED:
            raise RuntimeError('Archive differs from the measured dataset; inspect it before changing the checksum.')
        temporary.replace(archive)
    if checksum(archive) != EXPECTED:
        raise RuntimeError('Existing archive checksum mismatch')
    source = OUT / 'source.json'
    if not source.exists():
        source.write_text(json.dumps({'url': URL, 'sha256': EXPECTED, 'bytes': archive.stat().st_size,
                                      'download_seconds': elapsed}, indent=2) + '\n')
    print('Dataset archive verified:', EXPECTED)


if __name__ == '__main__':
    main()
