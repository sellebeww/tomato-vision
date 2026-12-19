// Browser test for the static GitHub Pages demo (site/). Expectations come from the published data files
// (data/models.json, data/perbandingan.json), never from hand-typed numbers.
// Usage: python3 -m http.server 8765 -d site &   chrome --headless=new --remote-debugging-port=9235 about:blank &
//        node tests/site_smoke.mjs [baseUrl] [--site folder-being-served]
import assert from 'node:assert/strict';
import {mkdir, writeFile} from 'node:fs/promises';
import {existsSync, readdirSync} from 'node:fs';
import path from 'node:path';
const argv = process.argv.slice(2), siteIndex = argv.indexOf('--site');
const siteDir = path.resolve(siteIndex >= 0 ? argv[siteIndex + 1] : 'site');   // local copy of the served folder (for uploads)
const base = argv.find((a, i) => !a.startsWith('--') && i !== siteIndex + 1 || (siteIndex < 0 && !a.startsWith('--'))) || 'http://127.0.0.1:8765/';
const getJSON = async name => { const r = await fetch(new URL(name, base)); assert.ok(r.ok, name + ' must be served'); return r.json(); };
const models = await getJSON('data/models.json');
const comparison = await getJSON('data/perbandingan.json');
const defaultModel = models.models.find(m => m.id === models.default);
const pct = v => (Number(v) * 100).toFixed(1).replace('.', ',') + '%';

const pages = await (await fetch('http://127.0.0.1:9235/json/list')).json();
const page = pages.find(p => p.type === 'page');
assert(page, 'No browser page');
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise((resolve, reject) => { ws.onopen = resolve; ws.onerror = reject; });
let counter = 0;
const pending = new Map(), errors = [], failedRequests = [];
ws.onmessage = event => {
  const message = JSON.parse(event.data);
  if (message.id) {
    const item = pending.get(message.id);
    if (item) { clearTimeout(item.timer); pending.delete(message.id); message.error ? item.reject(Error(JSON.stringify(message.error))) : item.resolve(message.result); }
  } else if (message.method === 'Runtime.exceptionThrown') errors.push(JSON.stringify(message.params.exceptionDetails.exception?.description || message.params.exceptionDetails.text));
  else if (message.method === 'Runtime.consoleAPICalled' && message.params.type === 'error') errors.push('console.error: ' + message.params.args.map(a => a.value ?? a.description).join(' '));
  else if (message.method === 'Network.loadingFailed' && !message.params.canceled) failedRequests.push(message.params.errorText);
  else if (message.method === 'Network.responseReceived' && message.params.response.status >= 400) failedRequests.push(message.params.response.status + ' ' + message.params.response.url);
  else if (message.method === 'Log.entryAdded' && message.params.entry.level === 'error') errors.push('log: ' + message.params.entry.text + ' ' + (message.params.entry.url || ''));
};
const command = (method, params = {}) => new Promise((resolve, reject) => {
  const id = ++counter;
  const timer = setTimeout(() => { pending.delete(id); reject(Error('CDP timeout: ' + method)); }, 60000);
  pending.set(id, {resolve, reject, timer}); ws.send(JSON.stringify({id, method, params}));
});
async function evaluate(expression) {
  const result = await command('Runtime.evaluate', {expression, returnByValue: true, awaitPromise: true});
  if (result.exceptionDetails) throw Error(JSON.stringify(result.exceptionDetails));
  return result.result.value;
}
async function until(expression, tries = 600) {
  for (let i = 0; i < tries; i++) { if (await evaluate(expression)) return; await new Promise(r => setTimeout(r, 200)); }
  throw Error('Timed out: ' + expression);
}
const count = selector => evaluate(`document.querySelectorAll(${JSON.stringify(selector)}).length`);
const text = selector => evaluate(`document.querySelector(${JSON.stringify(selector)})?.textContent||''`);
await mkdir('outputs/browser', {recursive: true});
async function screenshot(name) {
  const result = await command('Page.captureScreenshot', {format: 'png', captureBeyondViewport: true});
  await writeFile('outputs/browser/site-' + name + '.png', Buffer.from(result.data, 'base64'));
}
await Promise.all(['Runtime', 'Page', 'Network', 'Log', 'DOM'].map(d => command(d + '.enable')));
await command('Network.setCacheDisabled', {cacheDisabled: true});
await command('Emulation.setDeviceMetricsOverride', {width: 1280, height: 900, deviceScaleFactor: 1, mobile: false});
await command('Page.navigate', {url: base});

// Default model loads in the browser; model card and selector reflect models.json
await until("document.querySelector('#status').textContent.includes('dimuat')");
assert.match(await text('#status'), /dimuat/);
assert.equal(await count('#model-select option'), models.models.length);
assert.ok((await text('#model-card')).includes(defaultModel.label));
assert.match(await text('#model-card'), /Macro-F1 validasi silang/);
await screenshot('desktop-prediction');

// Upload through the real file input: two local photos (data/raw, if present) and one non-image file
const rawDir = path.resolve('data/raw');
const uploads = existsSync(rawDir) ? readdirSync(rawDir).filter(f => /\.(jpe?g|png)$/i.test(f)).sort().slice(0, 2).map(f => path.join(rawDir, f)) : [];
const doc = await command('DOM.getDocument');
const input = await command('DOM.querySelector', {nodeId: doc.root.nodeId, selector: '#upload'});
if (uploads.length) {
  await command('DOM.setFileInputFiles', {nodeId: input.nodeId, files: uploads});
  await until("!document.querySelector('#predict').disabled");
  assert.match(await text('#file-info'), new RegExp(uploads.length + ' foto dipilih'));
  await evaluate("document.querySelector('#predict').click()");
  await until("!document.querySelector('#download-predictions').disabled");
  assert.equal(await count('.prediction-card'), uploads.length);
  assert.equal(await count('.prediction-card .error'), 0);
  assert.match(await text('.prediction-card h3'), /Dugaan: (Segar|Tidak segar|Busuk)/);
  assert.equal(await count('.prediction-card progress'), 3 * uploads.length);
  assert.equal(await count('.prediction-card .gauge'), uploads.length);
  assert.match(await text('.prediction-card .gauge-head b'), /^\d+ \/ 100$/);
  await evaluate("document.querySelector('.prediction-card .focus button').click()");   // peta fokus: grid 5x5 = 25 forward pass
  await until("document.querySelector('.prediction-card canvas.focus-canvas')", 1500);
  assert.equal(await evaluate("document.querySelector('.focus-canvas').width"), 224);
  assert.match(await text('.prediction-card .focus-note'), /sebab-akibat/);
  await screenshot('desktop-results');
}
await command('DOM.setFileInputFiles', {nodeId: input.nodeId, files: [path.resolve('README.md')]});
await evaluate("document.querySelector('#upload').dispatchEvent(new Event('change'))");
await until("!document.querySelector('#predict').disabled");
await evaluate("document.querySelector('#predict').click()");
await until("document.querySelector('.prediction-card .error')");
assert.match(await text('.prediction-card .error'), /Format tidak didukung/);

// Switching to another exported model
if (models.models.length > 1) {
  const other = models.models.find(m => m.id !== models.default);
  await evaluate(`(()=>{const s=document.querySelector('#model-select');s.value=${JSON.stringify(other.id)};s.dispatchEvent(new Event('change'))})()`);
  await until(`document.querySelector('#status').textContent.includes('dimuat')&&document.querySelector('#status').textContent.includes(${JSON.stringify(other.id)})`);
  await evaluate(`(()=>{const s=document.querySelector('#model-select');s.value=${JSON.stringify(models.default)};s.dispatchEvent(new Event('change'))})()`);
  await until(`document.querySelector('#status').textContent.includes(${JSON.stringify(models.default)})&&document.querySelector('#status').textContent.includes('dimuat')`);
}

// Comparison tab rendered from perbandingan.json
await evaluate("document.querySelector('[data-panel=comparison]').click()");
await until("!document.querySelector('#comparison').hidden");
assert.equal(await count('#cmp-rows .cmp-row'), comparison.model.length);
assert.equal(await count('#cmp-rows .cmp-row.pick'), 1);
assert.equal(await count('#cmp-limits li'), comparison.batas.length);
assert.match(await text('#cmp-summary'), /transfer learning/);
assert.equal(await count('#cmp-cross tbody tr'), comparison.lintas_sumber.length);
assert.match(await text('#cmp-focus'), new RegExp(String(comparison.fokus.n_gambar)));
await screenshot('desktop-comparison');
await evaluate("document.querySelector('[data-panel=prediction]').click()");

// Responsive layout (phone widths), every tab
for (const [width, height] of [[390, 844], [360, 640]]) {
  await command('Emulation.setDeviceMetricsOverride', {width, height, deviceScaleFactor: 1, mobile: true});
  for (const id of ['prediction', 'comparison']) {
    await evaluate(`document.querySelector('[data-panel="${id}"]').click();window.scrollTo(0,0)`);
    await until(`!document.querySelector('#${id}').hidden`);
    assert.equal(await evaluate('document.documentElement.scrollWidth<=window.innerWidth+1'), true, `Mobile overflow ${width}px: ${id}`);
    await screenshot(`mobile${width}-${id}`);
  }
}

// Nothing may leave the origin and nothing may fail
const external = await evaluate("performance.getEntriesByType('resource').map(e=>e.name).filter(n=>!n.startsWith(location.origin))");
assert.deepEqual(external, [], 'External requests found');
assert.deepEqual(failedRequests, [], 'Failed requests');
assert.deepEqual(errors, [], 'Browser errors');
console.log(JSON.stringify({site_smoke: 'passed', default_model: models.default, models: models.models.length,
  checks: ['model load', 'file upload + 3 probabilities', 'invalid file rejected', 'comparison tab from perbandingan.json',
    'mobile 390 and 360 px', 'no external requests', 'no console errors'], screenshots: 'outputs/browser/site-*.png'}, null, 2));
ws.close();
