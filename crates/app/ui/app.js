// Tranza UI. Plain JS on purpose: no build step, so `cargo build` makes the whole app.
const { invoke } = window.__TAURI__.core;
const { listen } = window.__TAURI__.event;
const dialog = window.__TAURI__.dialog;

const $ = (id) => document.getElementById(id);
const STAGE_TEXT = {
  queued: 'Waiting', loading: 'Loading model…', downloading: 'Downloading', decoding: 'Reading audio…',
  isolating: 'Isolating vocals',
  transcribing: 'Transcribing',
  done: 'Done', skipped: 'Already done', error: 'Failed', cancelled: 'Cancelled',
};
const LANG_NAME = { en: 'English', nl: 'Dutch', 'nl+en': 'Dutch + English', 'en+nl': 'English + Dutch' };

let settings = null;
let models = [];
let extensions = [];
// Queue entries: { kind: 'file', path } or { kind: 'server', song }, plus key, name, stage, progress,
// message, lyrics, language, outputs, seconds.
let items = [];
let serverOutDir = '';
let selected = -1;
let busy = false;
let download = null; // { model, done, total }
// Fixed when a batch starts, so progress matches the settings it runs with.
let run = { isolate: false, mixed: false, started: 0 };
let canIsolate = false;

// Rough share of a song's time per step, for the overall percentage.
const STEP_WEIGHT = { downloading: 8, decoding: 2, isolating: 45, transcribing: 45 };
const ACTIVE = ['loading', 'downloading', 'decoding', 'isolating', 'transcribing'];
const FINISHED = ['done', 'skipped', 'error', 'cancelled'];

function stepsFor(it) {
  const steps = [];
  if (it.kind === 'server') steps.push('downloading');
  steps.push('decoding');
  if (run.isolate) steps.push('isolating');
  steps.push('transcribing');
  return steps;
}

// 0..1: how far along this song is, across all its steps.
function songFraction(it) {
  if (FINISHED.includes(it.stage)) return 1;
  const steps = stepsFor(it);
  const i = steps.indexOf(it.stage);
  if (i < 0) return 0;
  const total = steps.reduce((t, s) => t + STEP_WEIGHT[s], 0);
  const before = steps.slice(0, i).reduce((t, s) => t + STEP_WEIGHT[s], 0);
  return (before + (STEP_WEIGHT[it.stage] * (it.progress || 0)) / 100) / total;
}

function duration(ms) {
  const s = Math.max(0, Math.round(ms / 1000));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}

// A song's length in seconds: measured once decoded, from the server's
// listing for server songs, else the average of the songs we do know.
function songLength(it, known) {
  return it.audioSeconds || it.song?.duration || known || 180;
}

// 0..1 across the batch, with long songs counting for more than short ones.
function batchFraction() {
  const lengths = batch.map((i) => i.audioSeconds || i.song?.duration).filter(Boolean);
  const avg = lengths.length ? lengths.reduce((a, b) => a + b, 0) / lengths.length : 0;
  let total = 0, done = 0;
  for (const it of batch) {
    const len = songLength(it, avg);
    total += len;
    done += len * songFraction(it);
  }
  return total ? done / total : 0;
}

// "about 2 min left", once there is enough progress to guess from.
function timeLeft(elapsedMs, fraction) {
  if (fraction < 0.03 || elapsedMs < 4000) return '';
  const left = (elapsedMs * (1 - fraction)) / fraction / 1000;
  if (left < 5) return 'almost done';
  if (left < 60) return `about ${Math.ceil(left / 5) * 5} s left`;
  return `about ${Math.round(left / 60)} min left`;
}

// The line under a working song: step, what it does, where, time left.
function detailLine(it) {
  if (download) return `Downloading the ${download.model} model first, see below`;
  if (it.stage === 'loading') return it.message || 'Loading the speech model…';
  if (it.stage === 'queued') return '';
  const steps = stepsFor(it);
  const i = steps.indexOf(it.stage);
  const parts = [];
  if (i >= 0) parts.push(`Step ${i + 1} of ${steps.length}`);
  const what = {
    downloading: 'Downloading from the server',
    decoding: 'Reading the audio',
    isolating: 'Removing the music',
    transcribing: 'Listening for lyrics',
  }[it.stage];
  if (what) parts.push(what);
  if (it.stage === 'transcribing' && run.mixed) {
    parts.push((it.progress || 0) < 50 ? 'Dutch pass (1 of 2)' : 'English pass (2 of 2)');
  }
  if (it.detail) parts.push(it.detail);
  if (it.stageStart && it.progress > 0 && it.progress < 100) {
    const left = timeLeft(Date.now() - it.stageStart, it.progress / 100);
    if (left) parts.push(left === 'almost done' ? 'step almost done' : `step: ${left.replace('about ', '~')}`);
  }
  return parts.join(' · ');
}

// ---------------------------------------------------------------- init

// What the graphics card does in this build, in words.
function renderGpu(gpu) {
  $('gpu-row').hidden = !gpu.whisper && !gpu.isolation;
  let note;
  if (gpu.name) note = `— ${gpu.name}`;
  else if (gpu.whisper && gpu.isolation) note = '— no Vulkan GPU found for Whisper; vocal isolation can still use it';
  else if (gpu.whisper) note = '— no GPU found, runs on the processor';
  else note = '— for vocal isolation';
  $('gpu-name').textContent = note;
}

async function init() {
  const snap = await invoke('get_state');
  settings = snap.settings;
  models = snap.models;
  extensions = snap.extensions;
  busy = snap.busy;
  $('isolate-row').hidden = !snap.can_isolate;
  canIsolate = snap.can_isolate;
  renderGpu(snap.gpu);
  serverOutDir = snap.server_out_dir;
  $('formats').textContent = 'mp3, flac, wav, ogg, opus, m4a and more';
  renderSettings();
  render();
  const argFiles = await invoke('initial_files');
  if (argFiles.length) addPaths(argFiles);

  await listen('job', (e) => onJob(e.payload));
  await listen('download', (e) => { download = e.payload; renderStatus(); });
  await listen('models-changed', (e) => { models = e.payload; download = null; renderSettings(); renderStatus(); });
  await listen('batch-done', () => { busy = false; download = null; render(); });

  const webview = window.__TAURI__.webview.getCurrentWebview();
  await webview.onDragDropEvent(async (e) => {
    const t = e.payload.type;
    $('drop').classList.toggle('over', t === 'enter' || t === 'over');
    if (t === 'drop') addPaths(e.payload.paths);
  });
}

// ---------------------------------------------------------------- tabs

$('tabs').addEventListener('click', (e) => {
  const tab = e.target.closest('button')?.dataset.tab;
  if (!tab) return;
  for (const b of $('tabs').querySelectorAll('button')) b.classList.toggle('on', b.dataset.tab === tab);
  $('tab-files').hidden = tab !== 'files';
  $('tab-server').hidden = tab !== 'server';
  if (tab === 'server') window.openServerTab?.();
});

// ---------------------------------------------------------------- settings

function renderSettings() {
  const sel = $('model');
  sel.innerHTML = '';
  for (const m of models) {
    const o = document.createElement('option');
    o.value = m.id;
    o.textContent = `${m.id} — ${m.installed ? 'installed' : `${m.size_mb} MB download`}`;
    o.title = m.description;
    sel.appendChild(o);
  }
  sel.value = settings.model;
  sel.title = models.find((m) => m.id === settings.model)?.description ?? '';
  for (const id of ['language', 'format', 'cpu']) {
    for (const b of $(id).querySelectorAll('button')) b.classList.toggle('on', b.dataset.v === settings[id]);
  }
  $('isolate').checked = !!settings.isolate;
  $('gpu').checked = !!settings.gpu;
  $('reset-out').hidden = !settings.out_dir;
  renderOutDir();
}

// Server songs have no folder of their own: say where their lyrics go.
function renderOutDir() {
  const el = $('outdir');
  el.textContent = settings.out_dir ?? 'Next to each audio file';
  el.title = settings.out_dir ?? '';
  const note = $('outdir-note');
  note.hidden = !!settings.out_dir || !items.some((i) => i.kind === 'server');
  note.textContent = `Server songs: ${serverOutDir}`;
  note.title = serverOutDir;
}

async function saveSettings(patch) {
  settings = { ...settings, ...patch };
  renderSettings();
  try { await invoke('save_settings', { settings }); } catch (e) { setStatus(String(e)); }
}

$('model').addEventListener('change', (e) => saveSettings({ model: e.target.value }));
$('isolate').addEventListener('change', (e) => saveSettings({ isolate: e.target.checked }));
$('gpu').addEventListener('change', (e) => saveSettings({ gpu: e.target.checked }));
for (const id of ['language', 'format', 'cpu']) {
  $(id).addEventListener('click', (e) => {
    const v = e.target.closest('button')?.dataset.v;
    if (v) saveSettings({ [id]: v });
  });
}
$('pick-out').addEventListener('click', async () => {
  const dir = await dialog.open({ directory: true, title: 'Save lyrics to…' });
  if (dir) saveSettings({ out_dir: dir });
});
$('reset-out').addEventListener('click', () => saveSettings({ out_dir: null }));

// ---------------------------------------------------------------- queue

async function addPaths(paths) {
  if (!paths?.length || busy) return;
  const files = await invoke('expand_paths', { paths });
  const added = addItems(files.map((path) => ({ kind: 'file', path, key: path, name: path.split(/[\\/]/).pop() })));
  if (!added) setStatus(files.length ? 'Those songs are already in the list.' : 'No audio files found there.');
  else setStatus('');
}

/** Add queue entries that aren't there yet; returns how many were new. */
function addItems(entries) {
  if (busy) return 0;
  const known = new Set(items.map((i) => i.key));
  let added = 0;
  for (const e of entries) {
    if (known.has(e.key)) continue;
    known.add(e.key);
    items.push({ ...e, stage: 'queued', progress: 0 });
    added++;
  }
  render();
  return added;
}

function inQueue(key) { return items.some((i) => i.key === key); }

$('add-files').addEventListener('click', async () => {
  const picked = await dialog.open({
    multiple: true, title: 'Choose songs',
    filters: [{ name: 'Audio', extensions }],
  });
  if (picked) addPaths(Array.isArray(picked) ? picked : [picked]);
});
$('add-folder').addEventListener('click', async () => {
  const dir = await dialog.open({ directory: true, title: 'Choose a folder of songs' });
  if (dir) addPaths([dir]);
});
$('clear').addEventListener('click', () => { items = []; selected = -1; render(); window.onQueueChanged?.(); });

$('start').addEventListener('click', async () => {
  // Re-run everything that isn't finished; finished songs are kept as they are.
  const todo = items.filter((i) => !['done', 'skipped'].includes(i.stage));
  const jobs = todo.length ? todo : items;
  for (const i of jobs) Object.assign(i, { stage: 'queued', progress: 0, message: null, detail: null, stageStart: 0 });
  batch = jobs;
  startRun();
  busy = true;
  render();
  try {
    await invoke('transcribe', {
      items: jobs.map((i) => (i.kind === 'server' ? { kind: 'server', song: i.song } : { kind: 'file', path: i.path })),
    });
  } catch (e) {
    busy = false;
    setStatus(String(e));
    render();
  }
});
$('cancel').addEventListener('click', () => invoke('cancel'));

function startRun() {
  run = { isolate: canIsolate && !!settings.isolate, mixed: settings.language === 'mixed', started: Date.now() };
}

// Elapsed time and estimates move even between progress events.
setInterval(() => { if (busy) render(); }, 1000);

let batch = [];
function onJob(ev) {
  const item = batch[ev.index];
  if (!item) return;
  // A "loading" event concerns the whole batch: show it on the first song only.
  if (item.stage !== ev.stage) {
    item.stageStart = Date.now();
    item.detail = null;
  }
  item.stage = ev.stage;
  item.progress = ev.progress ?? 0;
  if (ev.detail) item.detail = ev.detail;
  if (ev.audio_seconds) item.audioSeconds = ev.audio_seconds;
  if (ev.message !== undefined) item.message = ev.message;
  if (ev.lyrics != null) item.lyrics = ev.lyrics;
  if (ev.language) item.language = ev.language;
  if (ev.outputs?.length) item.outputs = ev.outputs;
  if (ev.seconds) item.seconds = ev.seconds;
  if (['done', 'skipped'].includes(ev.stage) && (selected < 0 || !items[selected]?.lyrics)) {
    selected = items.indexOf(item);
  }
  if (ev.stage !== 'loading') download = null;
  render();
}

// ---------------------------------------------------------------- render

function render() {
  renderOutDir();
  const q = $('queue');
  q.innerHTML = '';
  items.forEach((it, idx) => {
    const li = document.createElement('li');
    li.className = 'item' + (idx === selected ? ' sel' : '');
    li.onclick = () => { selected = idx; render(); };

    const name = document.createElement('span');
    name.className = 'name';
    if (it.kind === 'server') {
      const b = document.createElement('span');
      b.className = 'badge';
      b.textContent = 'server';
      name.append(b);
    }
    name.append(it.name);
    name.title = it.kind === 'server' ? `${it.song.album} (on the server)` : it.path;

    const right = document.createElement('span');
    right.className = `state ${it.stage}`;
    let label = STAGE_TEXT[it.stage] ?? it.stage;
    const measured = ['downloading', 'isolating', 'transcribing'].includes(it.stage);
    if (measured) label += ` ${it.progress || 0}%`;
    if (it.stage === 'done' && it.language) label += ` · ${LANG_NAME[it.language] ?? it.language}`;
    right.textContent = label;
    if (!busy) {
      const x = document.createElement('button');
      x.className = 'remove';
      x.textContent = '×';
      x.title = 'Remove';
      x.onclick = (e) => {
        e.stopPropagation();
        items.splice(idx, 1);
        if (selected >= items.length) selected = items.length - 1;
        render();
        window.onQueueChanged?.();
      };
      right.append(' ', x);
    }
    li.append(name, right);

    if (ACTIVE.includes(it.stage)) {
      const line = detailLine(it);
      if (line) {
        const d = document.createElement('div');
        d.className = 'detail';
        d.textContent = line;
        d.title = line;
        li.appendChild(d);
      }
      const bar = document.createElement('div');
      bar.className = 'bar' + (measured ? '' : ' indeterminate');
      const fill = document.createElement('i');
      if (measured) fill.style.width = `${it.progress || 0}%`;
      bar.appendChild(fill);
      li.appendChild(bar);
    }
    if (it.message && ['error', 'done'].includes(it.stage)) {
      const m = document.createElement('div');
      m.className = 'msg';
      m.textContent = it.message;
      li.appendChild(m);
    }
    q.appendChild(li);
  });

  const n = items.length;
  $('queue-count').textContent = n ? `${n} song${n === 1 ? '' : 's'}` : 'No songs yet';
  $('clear').hidden = !n || busy;
  $('start').disabled = !n || busy;
  $('start').textContent = busy ? 'Working…' : 'Transcribe';
  $('cancel').hidden = !busy;
  for (const id of ['add-files', 'add-folder', 'model', 'pick-out', 'isolate', 'gpu', 'add-all']) $(id).disabled = busy;
  for (const b of document.querySelectorAll('.seg button')) b.disabled = busy;

  renderViewer();
  renderStatus();
}

function renderViewer() {
  const it = items[selected];
  const has = it && it.lyrics != null;
  $('empty').hidden = has;
  $('viewer').hidden = !has;
  if (!has) return;
  $('v-title').textContent = it.kind === 'server' ? it.name : it.name.replace(/\.[^.]+$/, '');
  const meta = [];
  if (it.language) meta.push(LANG_NAME[it.language] ?? it.language);
  if (it.seconds) meta.push(`${Math.round(it.seconds)} s`);
  if (it.outputs?.length) meta.push(it.outputs[0]);
  $('v-meta').textContent = meta.join(' · ');
  $('v-text').textContent = it.lyrics || 'No vocals recognised in this song.';
  $('show').disabled = !it.outputs?.length;
}

let statusText = '';
function setStatus(t) { statusText = t; renderStatus(); }
function renderStatus() {
  if (download) {
    const mb = (b) => (b / 1e6).toFixed(0);
    const pct = download.total ? ` (${Math.floor((download.done / download.total) * 100)}%)` : '';
    $('status').textContent = `Downloading model ${download.model} (first time only): ${mb(download.done)}${download.total ? ' / ' + mb(download.total) : ''} MB${pct}`;
    $('overall').hidden = !download.total;
    if (download.total) $('overall').firstElementChild.style.width = `${(download.done / download.total) * 100}%`;
    return;
  }
  $('overall').hidden = !busy;
  if (busy && batch.length) {
    const fraction = batchFraction();
    const pct = Math.floor(fraction * 100);
    $('overall').firstElementChild.style.width = `${pct}%`;
    const current = batch.findIndex((i) => !FINISHED.includes(i.stage));
    const elapsed = Date.now() - run.started;
    const parts = [
      batch.length > 1 ? `Song ${current < 0 ? batch.length : current + 1} of ${batch.length}` : null,
      `${pct}% overall`,
      `${duration(elapsed)} elapsed`,
      timeLeft(elapsed, fraction) || null,
    ];
    $('status').textContent = parts.filter(Boolean).join(' · ');
    return;
  }
  $('status').textContent = statusText;
}

$('copy').addEventListener('click', async () => {
  const it = items[selected];
  if (!it?.lyrics) return;
  await navigator.clipboard.writeText(it.lyrics);
  $('copy').textContent = 'Copied';
  setTimeout(() => ($('copy').textContent = 'Copy'), 1200);
});
$('show').addEventListener('click', () => {
  const out = items[selected]?.outputs?.[0];
  if (out) invoke('reveal', { path: out }).catch((e) => setStatus(String(e)));
});

init().catch((e) => setStatus(String(e)));
