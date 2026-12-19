'use strict';
// Tomato Vision: static demo for GitHub Pages. Inference runs in the browser (tomato-core.js / worker.js).
// Every number on the page comes from data/models.json, data/perbandingan.json and model_info.json (src/model_terbaik.py).
const $ = id => document.getElementById(id);
const labels = {segar: 'Segar', tidak_segar: 'Tidak segar', busuk: 'Busuk'};
const classKeys = Object.keys(labels);
const MAX_BYTES = 10_000_000, MAX_PIXELS = 25_000_000, MAX_CANVAS_PIXELS = 16_000_000, MAX_FILES = 20;
const FOCUS_GRID = 5;
const ALLOWED = new Set(['image/jpeg', 'image/png', 'image/webp']);
const el = (tag, text, css) => { const node = document.createElement(tag); if (text !== undefined) node.textContent = text; if (css) node.className = css; return node; };
const pct = value => (Number(value) * 100).toFixed(1).replace('.', ',') + '%';
const num = (value, digits = 3) => Number(value).toFixed(digits).replace('.', ',');
const idNumber = value => Number(value).toLocaleString('id-ID');
const mb = bytes => (bytes / 1e6).toFixed(2).replace('.', ',') + ' MB';

let comparison = null, models = null, modelInfo = null, current = null, engine = null;
let modelReady = false, busy = false, selected = [], predictions = [], objectUrls = [], previewURL = '';

function download(value, name) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(value, null, 2)], {type: 'application/json'}));
  const a = el('a'); a.href = url; a.download = name; document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function setPanel(id) {
  if (!$(id)?.classList.contains('tab-panel')) id = 'prediction';
  document.querySelectorAll('.tab-panel').forEach(n => n.hidden = n.id !== id);
  document.querySelectorAll('.tab').forEach(n => { const active = n.dataset.panel === id; n.classList.toggle('active', active); n.setAttribute('aria-pressed', String(active)); });
}
document.querySelectorAll('.tab').forEach(button => button.onclick = () => { history.replaceState(null, '', '#' + button.dataset.panel); setPanel(button.dataset.panel); });
window.addEventListener('hashchange', () => setPanel(location.hash.slice(1)));
function setStatus(text, state) {
  $('status-text').textContent = text;
  $('status').className = 'status ' + (state || 'loading');
}
async function getJSON(path, optional) {
  const response = await fetch(path);
  if (!response.ok) { if (optional) return null; throw Error(path + ' tidak dapat dimuat'); }
  return response.json();
}

// ---------------- inference engine (worker, with main-thread fallback) ----------------
function createEngine() {
  const pending = new Map();
  let worker = null, local = null, counter = 0, workerFailed = false;
  function startWorker(specUrl, weightsUrl) {
    return new Promise((resolve, reject) => {
      if (!worker) {
        try { worker = new Worker('worker.js'); } catch (error) { reject(error); return; }
        worker.onmessage = event => {
          const m = event.data, task = pending.get(m.id);
          if (m.type === 'progress') { task?.onProgress?.(m.done, m.total); return; }
          if (!task) return;
          pending.delete(m.id);
          if (m.type === 'error') task.reject(Error(m.message)); else task.resolve(m.type === 'ready' ? m.spec : m.result);
        };
        worker.onerror = event => { event.preventDefault?.(); pending.forEach(t => t.reject(Error('Worker berhenti.'))); pending.clear(); };
      }
      const id = ++counter;
      pending.set(id, {resolve, reject});
      worker.postMessage({type: 'init', id, specUrl, weightsUrl});
    });
  }
  async function startLocal(specUrl, weightsUrl) {
    const [specResponse, weightsResponse] = await Promise.all([fetch(specUrl), fetch(weightsUrl)]);
    if (!specResponse.ok || !weightsResponse.ok) throw Error('Model tidak dapat diunduh.');
    const spec = await specResponse.json();
    local = TomatoCore.createModel(spec, await weightsResponse.arrayBuffer());
    return spec;
  }
  return {
    async load(entry) {
      const specUrl = new URL(entry.path + 'model.json', location.href).href;
      const weightsUrl = new URL(entry.path + 'weights.bin', location.href).href;
      if (!workerFailed) {
        try { return await startWorker(specUrl, weightsUrl); }
        catch (error) { if (/checksum|Ukuran bobot|tidak didukung|Format/.test(error.message)) throw error; workerFailed = true; worker?.terminate(); worker = null; console.warn('Worker gagal, memakai thread utama:', error); }
      }
      return startLocal(specUrl, weightsUrl);
    },
    focus(image, onProgress) {
      if (worker && !workerFailed) {
        const id = ++counter;
        return new Promise((resolve, reject) => {
          pending.set(id, {resolve, reject, onProgress});
          worker.postMessage({type: 'focus', id, grid: FOCUS_GRID, rgba: image.rgba, width: image.width, height: image.height}, [image.rgba]);
        });
      }
      return new Promise(resolve => setTimeout(resolve, 20)).then(() =>
        TomatoCore.focusPixels(local, new Uint8ClampedArray(image.rgba), image.width, image.height, 4, FOCUS_GRID, onProgress));
    },
    predict(image, onProgress) {
      if (worker && !workerFailed) {
        const id = ++counter;
        return new Promise((resolve, reject) => {
          pending.set(id, {resolve, reject, onProgress});
          worker.postMessage({type: 'predict', id, rgba: image.rgba, width: image.width, height: image.height}, [image.rgba]);
        });
      }
      return new Promise(resolve => setTimeout(resolve, 20)).then(() => {
        const result = TomatoCore.predictPixels(local, new Uint8ClampedArray(image.rgba), image.width, image.height, 4, onProgress);
        delete result._raw_views; return result;
      });
    },
  };
}

// ---------------- image decoding ----------------
function isHeic(file) { return /image\/hei[cf]/i.test(file.type) || /\.(heic|heif)$/i.test(file.name || ''); }
async function decodeImage(blob) {
  if (isHeic(blob)) throw Error('Format HEIC/HEIF (foto iPhone) belum didukung. Ubah ke JPG: Pengaturan → Kamera → Format → “Paling Kompatibel”, atau ekspor/bagikan foto sebagai JPG.');
  if (!ALLOWED.has(blob.type)) throw Error('Format tidak didukung. Gunakan JPG, PNG, atau WebP.');
  if (blob.size > MAX_BYTES) throw Error('Ukuran maksimal 10 MB per foto.');
  const url = URL.createObjectURL(blob);
  try {
    const img = new Image();
    img.decoding = 'async'; img.src = url;
    try { await img.decode(); } catch { throw Error('Foto tidak dapat dibaca atau rusak.'); }
    const w = img.naturalWidth, h = img.naturalHeight;   // the browser applies EXIF orientation
    if (!w || !h) throw Error('Foto kosong.');
    if (w * h > MAX_PIXELS) throw Error('Gambar melebihi 25 megapiksel (' + w + ' × ' + h + ').');
    let cw = w, ch = h;
    if (w * h > MAX_CANVAS_PIXELS) { const s = Math.sqrt(MAX_CANVAS_PIXELS / (w * h)); cw = Math.floor(w * s); ch = Math.floor(h * s); }
    const canvas = document.createElement('canvas'); canvas.width = cw; canvas.height = ch;
    const ctx = canvas.getContext('2d', {willReadFrequently: true});
    ctx.imageSmoothingQuality = 'high'; ctx.drawImage(img, 0, 0, cw, ch);
    return {rgba: ctx.getImageData(0, 0, cw, ch).data.buffer, width: cw, height: ch, original: [w, h], downscaled: cw !== w};
  } finally { URL.revokeObjectURL(url); }
}

// ---------------- "Tentang demo ini": every number comes from model_info.json (written by export_web + js_parity) ----------------
const sci = value => Number(value).toExponential(1).replace('.', ',');
const exportDate = iso => { const d = new Date(iso); return isNaN(d) ? '—' : d.toLocaleDateString('id-ID', {day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC'}); };
function renderAbout(id) {
  const parity = $('about-parity'), facts = $('about-facts');
  const entry = modelInfo?.models?.find(m => m.id === id) || modelInfo?.models?.find(m => m.id === modelInfo.default);
  if (!entry) { parity.textContent = 'Angka paritas tidak tersedia (model_info.json tidak dapat dimuat). Bobot yang dijalankan di sini berasal dari model TensorFlow/Keras yang sama, tetapi selisihnya tidak dapat ditampilkan.'; facts.replaceChildren(); return; }
  const js = entry.js_parity;
  parity.replaceChildren();
  parity.append('Hasil di browser dan di TensorFlow identik secara praktis (tidak harus identik bit demi bit). ');
  if (js) parity.append('Pada ' + js.cases + ' kasus uji, selisih maksimum keluaran jaringan antara JavaScript dan Keras adalah ', el('b', sci(js.max_network_error_vs_keras)),
    ' (batas uji ' + sci(js.tolerance.network) + '). Termasuk pengubahan ukuran foto, selisih probabilitas maksimum ', el('b', sci(js.max_end_to_end_probability_error)), ' (batas ' + sci(js.tolerance.end_to_end_probability) + ').');
  else parity.append('Selisih bobot yang diekspor terhadap Keras: ', el('b', sci(entry.keras_parity_max_abs_error)), '. Paritas JavaScript belum tercatat untuk model ini.');
  const rows = [['Model', (entry.label || entry.id) + ' · ' + idNumber(entry.parameters) + ' parameter'],
    ['Ukuran bobot', mb(entry.weights_bytes)],
    ['Diekspor', exportDate(modelInfo.exported_at) + ' · TensorFlow ' + modelInfo.export_environment.tensorflow + ', Keras ' + modelInfo.export_environment.keras]];
  facts.replaceChildren(...rows.flatMap(([k, v]) => [el('dt', k), el('dd', v)]));
}

// ---------------- model selection ----------------
function renderModelCard(entry, loadMs) {
  const rows = [['Model', entry.label || entry.id], ['Ukuran bobot', mb(entry.weights_bytes) + (loadMs !== undefined ? ' · dimuat dalam ' + Math.round(loadMs) + ' ms' : '')]];
  if (entry.cv) rows.push(['Macro-F1 validasi silang', num(entry.cv.macro_f1, 2) + ' (95%: ' + num(entry.cv.macro_f1_ci95_group_bootstrap[0], 2) + ' – ' + num(entry.cv.macro_f1_ci95_group_bootstrap[1], 2) + ')']);
  rows.push(['Ambang “perlu tinjauan”', pct(entry.confidence_threshold) + ' · dari prediksi out-of-fold']);
  $('model-card').replaceChildren(...rows.flatMap(([k, v]) => [el('dt', k), el('dd', v)]));
}
async function loadModel(id) {
  const entry = models.models.find(m => m.id === id) || models.models[0];
  modelReady = false; setControls();
  setStatus('Memuat model ' + entry.id + ' (' + mb(entry.weights_bytes) + ')…');
  const t0 = performance.now();
  try {
    await engine.load(entry);
    current = entry; modelReady = true;
    const loadMs = performance.now() - t0;
    renderModelCard(entry, loadMs); renderAbout(entry.id);
    setStatus('Model ' + (entry.label || entry.id) + ' dimuat dalam ' + Math.round(loadMs) + ' ms. Berjalan di browser Anda; foto tidak diunggah.', 'ready');
    document.documentElement.dataset.modelLoadMs = String(Math.round(loadMs));
  } catch (error) {
    setStatus('Model tidak dapat dimuat: ' + error.message + ' Muat ulang halaman atau coba browser lain.', 'failed');
  }
  setControls();
}

// ---------------- prediction UI ----------------
function clearObjectUrls() { objectUrls.forEach(u => URL.revokeObjectURL(u)); objectUrls = []; }
function renderPrediction(card, result, truth, image, blob) {
  card.querySelector('.pending')?.remove(); card.querySelector('.bar-progress')?.remove();
  const meta = card.querySelector('.meta');
  const review = result.needs_review;
  const h3 = el('h3'); h3.append(el('span', 'Dugaan: ' + labels[result.label], 'verdict ' + result.label), el('span', review ? 'Perlu tinjauan' : 'Kandidat', review ? 'badge warn' : 'badge ok'));
  meta.append(h3, el('p', 'Probabilitas model ' + pct(result.confidence) + ' · bukan kepastian', 'confidence'));
  const probs = el('div', undefined, 'probs');
  for (const key of classKeys) {
    const value = result.probabilities[key], wrap = el('div');
    const row = el('div', undefined, 'prob-label'); row.append(el('span', labels[key]), el('span', pct(value)));
    const bar = el('progress', undefined, key); bar.max = 1; bar.value = value; bar.setAttribute('aria-label', 'Probabilitas ' + labels[key] + ' ' + pct(value));
    wrap.append(row, bar); probs.append(wrap);
  }
  card.append(probs, renderGauge(result.freshness_index), el('p', result.notice, review ? 'review' : 'review ok'));
  card.append(renderFocusControl(blob));
  if (truth) {
    const ok = truth === result.label;
    card.append(el('p', 'Label pemilik: ' + labels[truth] + (ok ? ' · sesuai dengan dugaan model.' : ' · berbeda dari dugaan model.'), ok ? 'truth ok' : 'truth miss'));
  }
  const details = el('details', undefined, 'diag'), list = el('ul');
  details.append(el('summary', 'Detail diagnostik'));
  if (result.stability) list.append(el('li', 'Konsistensi pada variasi ringan (flip, ±10% kecerahan): ' + pct(result.stability.agreement)));
  list.append(el('li', 'Selisih dua kelas teratas: ' + pct(result.probability_margin)));
  const q = result.quality;
  if (q) list.append(el('li', 'Kecerahan ' + num(q.brightness, 2) + ' · kontras ' + num(q.contrast, 3) + ' · porsi warna tomat ' + pct(q.tomato_color_fraction)));
  const reasons = [...(result.review_reasons || [])];
  if (image?.downscaled) reasons.push('Foto ' + image.original.join(' × ') + ' diperkecil di browser sebelum diproses; hasil bisa sedikit berbeda dari aplikasi Python.');
  reasons.forEach(r => list.append(el('li', r)));
  details.append(list);
  if (review) details.open = true;
  card.append(details);
}
function renderGauge(index) {
  const box = el('div', undefined, 'gauge'), head = el('div', undefined, 'gauge-head'), bar = el('div', undefined, 'gauge-bar'), fill = el('span');
  head.append(el('span', 'Indeks kesegaran'), el('b', Math.round(index) + ' / 100'));
  fill.style.width = Math.max(2, index).toFixed(0) + '%'; bar.append(fill);
  bar.setAttribute('role', 'img'); bar.setAttribute('aria-label', 'Indeks kesegaran ' + Math.round(index) + ' dari 100');
  box.append(head, bar, el('small', '100 × (peluang segar + ½ peluang tidak segar). Turunan dari probabilitas model, bukan hasil ukur fisik.'));
  return box;
}
function drawFocus(map) {
  const size = Math.sqrt(map.tensor.length / 3), canvas = el('canvas', undefined, 'focus-canvas');
  canvas.width = canvas.height = size; canvas.setAttribute('role', 'img');
  const ctx = canvas.getContext('2d'), base = ctx.createImageData(size, size);
  for (let i = 0, j = 0; i < map.tensor.length; i += 3, j += 4) { base.data[j] = map.tensor[i]; base.data[j + 1] = map.tensor[i + 1]; base.data[j + 2] = map.tensor[i + 2]; base.data[j + 3] = 255; }
  ctx.putImageData(base, 0, 0);
  const top = Math.max(...map.drops, 0), g = map.grid, heat = el('canvas');
  heat.width = heat.height = g;
  const hctx = heat.getContext('2d'), cells = hctx.createImageData(g, g);
  map.drops.forEach((d, i) => { const a = top > 0.02 ? Math.max(0, d) / top : 0; cells.data.set([230, 57, 0, Math.round(a * 190)], i * 4); });
  hctx.putImageData(cells, 0, 0);
  ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high'; ctx.drawImage(heat, 0, 0, size, size);
  canvas.setAttribute('aria-label', 'Peta fokus: warna oranye menandai bagian foto yang paling menopang dugaan ' + labels[map.target]);
  return {canvas, top};
}
function renderFocusControl(blob) {
  const box = el('div', undefined, 'focus'), button = el('button', 'Lihat bagian foto yang diperhatikan model', 'secondary'), note = el('p', undefined, 'focus-note');
  button.type = 'button';
  box.append(button, note);
  button.onclick = async () => {
    if (busy) return;
    button.disabled = true; note.textContent = 'Menghitung peta fokus…';
    try {
      const image = await decodeImage(blob);
      const map = await engine.focus({rgba: image.rgba, width: image.width, height: image.height}, (done, total) => { note.textContent = 'Peta fokus ' + done + ' / ' + total + '…'; });
      const {canvas, top} = drawFocus(map);
      const text = top > 0.02
        ? 'Oranye = bagian yang paling menopang dugaan “' + labels[map.target] + '”: bila ditutup, probabilitasnya turun sampai ' + (top * 100).toFixed(0) + ' poin persen.'
        : 'Tidak ada satu bagian pun yang dominan: menutup bagian mana pun hampir tidak mengubah dugaan.';
      box.replaceChildren(canvas, el('p', text + ' Ini sensitivitas model terhadap bagian foto, bukan bukti sebab-akibat.', 'focus-note'));
    } catch (error) { note.textContent = error.message; button.disabled = false; }
  };
  return box;
}
function renderSummary() {
  const ok = predictions.filter(p => !p.error), chip = $('result-summary');
  if (ok.length < 2) { chip.hidden = true; return; }
  const counts = classKeys.map(k => [k, ok.filter(p => p.label === k).length]).filter(([, n]) => n);
  chip.textContent = ok.length + ' foto · ' + counts.map(([k, n]) => n + ' ' + labels[k].toLowerCase()).join(' · ') +
    ' · ' + ok.filter(p => p.needs_review).length + ' perlu tinjauan';
  chip.hidden = false;
}
async function analyze(items) {
  if (busy || !modelReady || !items.length) return;
  busy = true; setControls(); predictions = []; clearObjectUrls(); $('result').replaceChildren(); $('result-summary').hidden = true;
  if (items.length > MAX_FILES) { $('result').append(el('p', 'Hanya ' + MAX_FILES + ' foto pertama yang dianalisis (dipilih ' + items.length + ').', 'review')); items = items.slice(0, MAX_FILES); }
  if (matchMedia('(max-width: 980px)').matches) $('result').closest('.panel').scrollIntoView({behavior: 'smooth', block: 'start'});
  for (let i = 0; i < items.length; i++) {
    const {blob, name, truth} = items[i];
    const card = el('article', undefined, 'prediction-card');
    const head = el('div', undefined, 'result-head'), meta = el('div', undefined, 'meta');
    const thumb = el('img'); thumb.alt = 'Foto yang dianalisis: ' + name;
    thumb.onerror = () => { thumb.hidden = true; };
    if (ALLOWED.has(blob.type)) { const url = URL.createObjectURL(blob); objectUrls.push(url); thumb.src = url; } else thumb.hidden = true;
    meta.append(el('small', name)); head.append(thumb, meta); card.append(head);
    const message = el('p', 'Menganalisis foto ' + (i + 1) + ' / ' + items.length + '…', 'pending');
    const progress = el('div', undefined, 'bar-progress'), fill = el('span'); progress.append(fill);
    meta.append(message, progress);
    $('result').append(card);
    try {
      const image = await decodeImage(blob);
      const result = await engine.predict({rgba: image.rgba, width: image.width, height: image.height}, (done, total) => {
        message.textContent = 'Menganalisis foto ' + (i + 1) + ' / ' + items.length + ' · tampilan ' + done + '/' + total + '…';
        fill.style.width = Math.round(100 * done / total) + '%';
      });
      predictions.push({file: name, downscaled_in_browser: image.downscaled, ...result});
      renderPrediction(card, result, truth, image, blob);
    } catch (error) {
      progress.remove();
      message.textContent = name + ': ' + error.message; message.className = 'error'; message.setAttribute('role', 'alert');
      predictions.push({file: name, error: error.message});
    }
  }
  busy = false; setControls(); renderSummary();
}
function setControls() {
  $('predict').disabled = busy || !modelReady || !selected.length;
  $('download-predictions').disabled = busy || !predictions.some(p => !p.error);
  $('upload').disabled = $('camera').disabled = busy;
  $('model-select').disabled = busy || !models || models.models.length < 2;
  document.querySelectorAll('.example-button').forEach(b => b.disabled = busy || !modelReady);
}
function selectFiles(list) {
  selected = Array.from(list); predictions = [];
  if (previewURL) { URL.revokeObjectURL(previewURL); previewURL = ''; }
  const first = selected.find(f => ALLOWED.has(f.type));
  $('selection').hidden = !selected.length;
  $('preview-frame').hidden = !first;
  if (first) { previewURL = URL.createObjectURL(first); $('preview').src = previewURL; }
  $('file-info').textContent = selected.length ? selected.length + ' foto dipilih' + (first ? ' · pratinjau: ' + first.name : '') +
    (selected.length > MAX_FILES ? ' · hanya ' + MAX_FILES + ' pertama yang akan dianalisis' : '') : 'Belum ada foto dipilih.';
  setControls();
}
$('upload').onchange = () => selectFiles($('upload').files);
$('camera').onchange = () => selectFiles($('camera').files);
$('predict').onclick = () => analyze(selected.map(file => ({blob: file, name: file.name})));
$('model-select').onchange = () => loadModel($('model-select').value);
$('download-predictions').onclick = () => download({generated_by: 'Tomato Vision static demo (inference in browser)',
  model: current ? {id: current.id, architecture: current.architecture, review_threshold: current.confidence_threshold} : undefined,
  predictions}, 'tomato-predictions.json');
const drop = $('drop');
['dragenter', 'dragover'].forEach(type => drop.addEventListener(type, event => { event.preventDefault(); drop.classList.add('dragging'); }));
['dragleave', 'drop'].forEach(type => drop.addEventListener(type, event => { event.preventDefault(); drop.classList.remove('dragging'); }));
drop.addEventListener('drop', event => {
  const files = Array.from(event.dataTransfer?.files || []);
  if (!files.length || busy) return;
  const transfer = new DataTransfer(); files.forEach(f => transfer.items.add(f)); $('upload').files = transfer.files; selectFiles(transfer.files);
});

// ---------------- ringkasan perbandingan model (data/perbandingan.json) ----------------
function renderComparison() {
  const c = comparison;
  if (!c) { $('cmp-summary').textContent = 'Data perbandingan tidak tersedia.'; return; }
  $('cmp-summary').textContent = c.ringkasan;
  $('cmp-rows').replaceChildren(...c.model.map(m => {
    const row = el('div', undefined, 'cmp-row' + (m.terpilih ? ' pick' : '')), bar = el('div', undefined, 'cmp-bar'), fill = el('span');
    fill.style.width = (m.macro_f1 * 100).toFixed(1) + '%'; bar.append(fill);
    const name = el('div', undefined, 'cmp-name'); name.append(el('b', m.nama), el('small', m.keluarga));
    row.append(name, bar, el('span', num(m.macro_f1, 2), 'cmp-val'));
    row.title = '95%: ' + num(m.ci[0], 2) + ' – ' + num(m.ci[1], 2); return row;
  }));
  $('cmp-note').textContent = 'Macro-F1 (1,00 = sempurna; tebakan acak = 0,33). Tahan kursor pada baris untuk selang 95%. ' + c.catatan;
  $('cmp-limits').replaceChildren(...c.batas.map(t => el('li', t)));
  renderCross(c);
  renderFocusTest(c);
}
function renderCross(c) {
  const panel = $('cmp-cross-panel'), rows = c.lintas_sumber;
  if (!rows) { panel.hidden = true; return; }
  const cell = value => { const td = el('td'), bar = el('span', undefined, 'x-bar'); bar.style.width = (value * 100).toFixed(0) + '%'; td.append(bar, el('b', pct(value))); return td; };
  const head = el('tr'); ['Uji (foto yang tidak ikut latih)', 'Hanya foto sendiri', 'Sumber baru', 'Model dipakai'].forEach(t => head.append(el('th', t)));
  const body = rows.map(r => { const tr = el('tr'), first = el('td'); first.append(el('b', r.uji), el('small', r.ukuran + ' · ' + idNumber(r.n) + ' foto')); tr.append(first, cell(r.hanya_foto_sendiri), cell(r.sumber_baru), cell(r.model_akhir)); return tr; });
  $('cmp-cross').replaceChildren(el('thead'), el('tbody'));
  $('cmp-cross').firstChild.append(head); $('cmp-cross').lastChild.append(...body);
}
function renderFocusTest(c) {
  const f = c.fokus, panel = $('cmp-focus-panel');
  if (!f) { panel.hidden = true; return; }
  const p = v => Math.round(v * 100) + '%';
  $('cmp-focus').textContent = 'Pada ' + idNumber(f.n_gambar) + ' foto rumah kaca (' + idNumber(f.n_kotak) + ' tomat berkotak, tidak dipakai melatih), bagian foto yang paling memengaruhi dugaan berada di dalam tomat pada ' +
    p(f.hit_rate) + ' foto (selang 95% ' + p(f.hit_rate_ci95[0]) + '–' + p(f.hit_rate_ci95[1]) + '). Menebak sel secara acak: ' + p(f.peluang_acak) + '. ' + f.ringkas;
}
function renderHeroFacts() {
  const entry = models.models.find(m => m.id === models.default), facts = [];
  if (comparison) facts.push([String(comparison.n_foto), ' foto · ', String(comparison.n_grup), ' buah']);
  if (entry) facts.push(['Bobot ', mb(entry.weights_bytes)]);
  facts.push(['Tanpa unggah ke server']);
  if (comparison?.n_eksternal) $('honest-note').textContent = 'Model dilatih dari ' + comparison.n_foto + ' foto sendiri ditambah ' + idNumber(comparison.n_eksternal) +
    ' gambar tomat dari dataset publik (CC BY 4.0), jadi masih bisa salah pada pencahayaan, latar, kamera, atau varietas yang berbeda. Gunakan sebagai alat bantu, bukan penentu.';
  $('hero-facts').replaceChildren(...facts.map(parts => { const li = el('li'); parts.forEach((p, i) => li.append(i % 2 === 1 ? p : el('b', p))); return li; }));
}

async function init() {
  setPanel(location.hash.slice(1));
  engine = createEngine();
  try {
    [models, comparison, modelInfo] = await Promise.all([getJSON('data/models.json'), getJSON('data/perbandingan.json', true), getJSON('model_info.json', true).catch(() => null)]);
  } catch (error) { setStatus('Data demo tidak dapat dimuat: ' + error.message, 'failed'); return; }
  const select = $('model-select');
  select.replaceChildren(...models.models.map(m => { const o = el('option', m.label || m.id); o.value = m.id; return o; }));
  select.value = models.default;
  renderAbout(models.default); renderHeroFacts(); renderComparison();
  await loadModel(models.default);
}
init();
