#!/usr/bin/env python3
"""Thana Bullions video maker.

Asks thanabullions.com for videos to make, renders each one from its recipe and sends the MP4 back.
Two kinds of recipe:
  template "spotlight"  the product is cut out of its photo and animated in a lit scene (motion.py)
  scenes (the default)  slow camera moves over finished pictures, with crossfades

Runs on GitHub Actions (see .github/workflows/render.yml). Needs Pillow, numpy and ffmpeg.

  python3 render.py --check          only ask whether there is anything to make (sets the step output)
  python3 render.py                  make every waiting video
  python3 render.py --local recipe.json out.mp4   render one recipe from local files (testing)

Environment: THANA_SITE (https://thanabullions.com) and THANA_KEY (the key from
Social posts > Connections > Video maker).
"""
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

SITE = os.environ.get('THANA_SITE', '').strip().rstrip('/')
KEY = os.environ.get('THANA_KEY', '').strip()
API = SITE + '/wp-json/thana-social/v1/video'
UA = 'ThanaVideoMaker/1.0 (+github actions)'


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- talking to the site

def call(method, path, params=None, body=None, ctype='application/json', timeout=120):
    url = API + path + ('?' + urllib.parse.urlencode(params) if params else '')
    req = urllib.request.Request(url, data=body, method=method)
    req.add_header('X-Thana-Video-Key', KEY)
    req.add_header('User-Agent', UA)
    if body is not None:
        req.add_header('Content-Type', ctype)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode('utf-8') or 'null')
    except urllib.error.HTTPError as e:
        detail = e.read().decode('utf-8', 'replace')[:300]
        raise RuntimeError('HTTP %s from %s: %s' % (e.code, path, detail))


def download(url, dest):
    site_host = urllib.parse.urlparse(SITE).hostname or ''
    u = urllib.parse.urlparse(url)
    host = u.hostname or ''
    # Only fetch pictures and music from the store itself (or its WordPress.com file hosts).
    local = host in ('127.0.0.1', 'localhost') and host == site_host  # local tests only
    if (u.scheme != 'https' and not local) or not (host == site_host or host.endswith('.' + site_host) or host.endswith('.wp.com') or host.endswith('.files.wordpress.com')):
        raise RuntimeError('refusing to download from ' + host)
    req = urllib.request.Request(url, headers={'User-Agent': UA})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, 'wb') as f:
        shutil.copyfileobj(r, f)
    return dest


# ---------------------------------------------------------------- rendering

def ease(t):
    """Smooth start and stop (ease in-out sine)."""
    t = max(0.0, min(1.0, t))
    return 0.5 - 0.5 * math.cos(math.pi * t)


# Camera moves: (zoom from, zoom to, centre from, centre to), centres as fractions of the picture.
MOVES = {
    'in':     (1.00, 1.10, (0.5, 0.50), (0.5, 0.47)),
    'out':    (1.10, 1.00, (0.5, 0.47), (0.5, 0.50)),
    'close':  (1.05, 1.24, (0.5, 0.50), (0.52, 0.47)),
    'left':   (1.10, 1.12, (0.56, 0.5), (0.44, 0.5)),
    'right':  (1.10, 1.12, (0.44, 0.5), (0.56, 0.5)),
    'up':     (1.10, 1.12, (0.5, 0.56), (0.5, 0.44)),
    'settle': (1.06, 1.00, (0.5, 0.5), (0.5, 0.5)),
    'still':  (1.00, 1.00, (0.5, 0.5), (0.5, 0.5)),
}


def scene_frames(Image, path, W, H, n, move):
    """Yields n frames of one picture with a smooth, sub-pixel camera move."""
    src = Image.open(path).convert('RGB')
    sw, sh = src.size
    base = max(W / sw, H / sh)  # cover the frame
    z0, z1, c0, c1 = MOVES.get(move, MOVES['in'])
    for i in range(n):
        t = ease(i / max(1, n - 1))
        z = z0 + (z1 - z0) * t
        s = base * z
        half_w, half_h = W / (2 * s), H / (2 * s)
        cx = (c0[0] + (c1[0] - c0[0]) * t) * sw
        cy = (c0[1] + (c1[1] - c0[1]) * t) * sh
        cx = min(max(cx, half_w), sw - half_w)
        cy = min(max(cy, half_h), sh - half_h)
        # Output pixel (x, y) shows source point (cx + (x - W/2)/s, cy + (y - H/2)/s).
        a = 1.0 / s
        data = (a, 0.0, cx - half_w, 0.0, a, cy - half_h)
        yield src.transform((W, H), Image.AFFINE, data, resample=Image.BICUBIC)


def render(recipe, files, out_path, music_path=None):
    """Renders a recipe whose pictures are already downloaded to `files` (same order as scenes)."""
    from PIL import Image
    W = int(recipe.get('w', 1080))
    H = int(recipe.get('h', 1920))
    fps = int(recipe.get('fps', 30))
    fade = float(recipe.get('fade', 0.45))
    scenes = recipe['scenes']
    xf = max(0, int(round(fade * fps)))
    counts = [max(xf + 2, int(round(float(sc.get('dur', 3)) * fps))) for sc in scenes]
    total = sum(counts) - xf * (len(scenes) - 1)
    seconds = total / fps

    cmd = ['ffmpeg', '-y', '-loglevel', 'error',
           '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (W, H), '-r', str(fps), '-i', '-']
    if music_path:
        cmd += ['-stream_loop', '-1', '-i', music_path]
    else:
        cmd += ['-f', 'lavfi', '-i', 'anullsrc=channel_layout=stereo:sample_rate=44100']
    afade = 'afade=t=in:d=0.3,afade=t=out:st=%.2f:d=1.2' % max(0.0, seconds - 1.2)
    cmd += ['-map', '0:v', '-map', '1:a', '-t', '%.3f' % seconds,
            '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20', '-maxrate', '8M', '-bufsize', '16M',
            '-profile:v', 'high', '-level', '4.1', '-pix_fmt', 'yuv420p', '-g', str(fps * 2),
            '-af', afade, '-c:a', 'aac', '-b:a', '128k', '-ar', '44100', '-ac', '2',
            '-movflags', '+faststart', out_path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    written = 0
    pending = []  # last frames of the previous scene, waiting to be blended into the next
    try:
        for k, (sc, path, n) in enumerate(zip(scenes, files, counts)):
            last = k == len(scenes) - 1
            tail = 0 if last else xf
            new_pending = []
            for i, fr in enumerate(scene_frames(Image, path, W, H, n, sc.get('move', 'in'))):
                if i < len(pending):
                    fr = Image.blend(pending[i], fr, (i + 1) / (len(pending) + 1))
                if i >= n - tail:
                    new_pending.append(fr)
                else:
                    p.stdin.write(fr.tobytes())
                    written += 1
            pending = new_pending
        for fr in pending:
            p.stdin.write(fr.tobytes())
            written += 1
    finally:
        p.stdin.close()
        rc = p.wait()
    if rc != 0:
        raise RuntimeError('ffmpeg failed (code %d)' % rc)
    return written / fps


def spotlight_recipe(job, fonts):
    """The recipe as motion.render_spotlight wants it: local font files and colours as tuples."""
    r = dict(job)
    r['fonts'] = fonts
    r['palette'] = {k: tuple(int(c) for c in v) for k, v in (job.get('palette') or {}).items()}
    for k in ('bg', 'bg2', 'glow'):
        if k not in r['palette']:
            raise RuntimeError('the recipe has no colours')
    return r


def make_spotlight(job, work, music):
    import motion
    files = {'product': download(job['product'], os.path.join(work, 'product'))}
    if job.get('logo'):
        try:
            files['logo'] = download(job['logo'], os.path.join(work, 'logo'))
        except Exception as e:  # the end card works without it
            log('  logo skipped:', e)
    fonts = {}
    for k in ('display', 'semi', 'med', 'bold'):
        fonts[k] = download(job['fonts'][k], os.path.join(work, 'font-%s.ttf' % k))
    out = os.path.join(work, 'video.mp4')
    secs = motion.render_spotlight(spotlight_recipe(job, fonts), files, out, music)
    return out, secs


def make(job, work):
    music = None
    if job.get('music'):
        try:
            music = download(job['music'], os.path.join(work, 'music'))
        except Exception as e:  # music is a nice-to-have
            log('  music skipped:', e)
    if job.get('template') == 'spotlight':
        out, secs = make_spotlight(job, work, music)
        return out, secs, bool(music)
    files = []
    for i, sc in enumerate(job['scenes']):
        files.append(download(sc['img'], os.path.join(work, 'scene%02d' % i)))
    out = os.path.join(work, 'video.mp4')
    secs = render(job, files, out, music)
    return out, secs, bool(music)


# ---------------------------------------------------------------- main

def main(argv):
    if len(argv) >= 4 and argv[1] == '--local':
        recipe = json.load(open(argv[2]))
        if recipe.get('template') == 'spotlight':
            import motion
            files = {'product': recipe['product'], 'logo': recipe.get('logo') or None}
            secs = motion.render_spotlight(spotlight_recipe(recipe, recipe['fonts']), files, argv[3], recipe.get('music') or None)
        else:
            files = [sc['img'] for sc in recipe['scenes']]
            secs = render(recipe, files, argv[3], recipe.get('music') or None)
        log('made %s (%.1f s, %d bytes)' % (argv[3], secs, os.path.getsize(argv[3])))
        return 0
    if not SITE or not KEY:
        log('THANA_SITE and THANA_KEY must be set (GitHub: Settings > Secrets and variables > Actions).')
        if os.environ.get('GITHUB_OUTPUT'):
            with open(os.environ['GITHUB_OUTPUT'], 'a') as f:
                f.write('jobs=no\n')
        return 0
    if len(argv) >= 2 and argv[1] == '--check':
        try:
            n = int((call('GET', '/jobs', {'peek': 1}) or {}).get('count', 0))
        except Exception as e:  # don't fail the run (GitHub would email about every one); the store shows the status
            log('could not reach the store:', e)
            n = 0
        log('videos waiting:', n)
        if os.environ.get('GITHUB_OUTPUT'):
            with open(os.environ['GITHUB_OUTPUT'], 'a') as f:
                f.write('jobs=%s\n' % ('yes' if n else 'no'))
        return 0
    done = 0
    for _round in range(5):
        jobs = (call('GET', '/jobs') or {}).get('jobs', [])
        if not jobs:
            break
        for job in jobs:
            jid = int(job.get('id', 0))
            label = 'test video' if jid == 0 else 'post #%d' % jid
            log('making the video for', label, '(spotlight)' if job.get('template') == 'spotlight' else '(%d pictures)' % len(job.get('scenes', [])))
            work = tempfile.mkdtemp(prefix='thana-')
            try:
                t0 = time.time()
                out, secs, music = make(job, work)
                size = os.path.getsize(out)
                log('  rendered %.1f s of video in %.0f s (%.1f MB)' % (secs, time.time() - t0, size / 1e6))
                with open(out, 'rb') as f:
                    call('POST', '/done', {'id': jid, 'rev': job.get('rev', ''), 'seconds': '%.1f' % secs, 'music': 1 if music else 0},
                         body=f.read(), ctype='video/mp4', timeout=300)
                log('  sent back to the site')
                done += 1
            except Exception as e:
                log('  failed:', e)
                try:
                    call('POST', '/fail', {'id': jid, 'rev': job.get('rev', ''), 'error': str(e)[:300]}, body=b'{}')
                except Exception as e2:
                    log('  could not report the problem:', e2)
            finally:
                shutil.rmtree(work, ignore_errors=True)
    log('videos made:', done)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
