// Renders index.html frame by frame with Playwright and encodes it with ffmpeg.
// Usage:
//   node render.cjs stills 1 4.5 10 ...      -> PNG stills at the given seconds
//   node render.cjs video [--fps 30] [--audio music.wav]
// Needs the `playwright` package (NODE_PATH) and ffmpeg on PATH.
const { chromium } = require('playwright');
const { spawn } = require('child_process');
const path = require('path');
const fs = require('fs');

const here = __dirname;
const outDir = path.resolve(here, '../../dist/marketing');
fs.mkdirSync(outDir, { recursive: true });

const args = process.argv.slice(2);
const mode = args[0] || 'video';
const opt = (name, def) => { const i = args.indexOf(`--${name}`); return i >= 0 ? args[i + 1] : def; };

(async () => {
  const browser = await chromium.launch({ channel: process.env.PW_CHANNEL || 'msedge', args: ['--font-render-hinting=none', '--force-color-profile=srgb'] });
  const page = await browser.newPage({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 1 });
  page.on('pageerror', e => console.error('pageerror', e.message));
  await page.goto('file:///' + path.join(here, 'index.html').replace(/\\/g, '/'));
  await page.evaluate(() => window.__ready);
  const duration = await page.evaluate(() => window.DURATION);

  if (mode === 'stills') {
    for (const s of args.slice(1)) {
      await page.evaluate(t => window.seek(t), Number(s));
      const file = path.join(outDir, `still-${String(s).replace('.', '_')}.png`);
      await page.screenshot({ path: file });
      console.log(file);
    }
    await browser.close();
    return;
  }

  const fps = Number(opt('fps', 30));
  const audio = opt('audio', null);
  const out = path.join(outDir, opt('out', 'nuvra-announcement.mp4'));
  const ff = [
    '-y', '-f', 'image2pipe', '-framerate', String(fps), '-c:v', 'png', '-i', '-',
    ...(audio ? ['-i', audio] : []),
    '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
    '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709',
    ...(audio ? ['-c:a', 'aac', '-b:a', '192k', '-shortest'] : []),
    out,
  ];
  const enc = spawn('ffmpeg', ff, { stdio: ['pipe', 'ignore', 'inherit'] });
  const total = Math.round(duration * fps);
  for (let i = 0; i < total; i++) {
    await page.evaluate(t => window.seek(t), i / fps);
    const buf = await page.screenshot({ type: 'png' });
    if (!enc.stdin.write(buf)) await new Promise(r => enc.stdin.once('drain', r));
    if (i % fps === 0) process.stdout.write(`\r${i}/${total}`);
  }
  enc.stdin.end();
  await new Promise(r => enc.on('close', r));
  await browser.close();
  console.log(`\n${out}`);
})();
