// Tranza UI. Plain JS on purpose: no build step, so `cargo build` makes the whole app.
const { invoke } = window.__TAURI__.core;
const { listen } = window.__TAURI__.event;
const dialog = window.__TAURI__.dialog;

const $ = (id) => document.getElementById(id);
const STAGE_TEXT = {
  queued: 'Waiting', loading: 'Loading model…', downloading: 'Downloading', decoding: 'Reading audio…',
  isolating: 'Isolating vocals',
  transcribing: 'Transcribing',
  timing: 'Timing lines',
  converting: 'Converting…',
  done: 'Done', skipped: 'Already done', error: 'Failed', cancelled: 'Cancelled',
};
const LANG_NAME = { en: 'English', nl: 'Dutch', 'nl+en': 'Dutch + English', 'en+nl': 'English + Dutch' };

let settings = null;
let models = [];
let extensions = [];
// Queue entries: { kind: 'file', path } or { kind: 'server', song }, plus key, name, stage, progress,
// message, lyrics, lrc, genius, language, outputs, seconds.
let items = [];
// Convert mode works on lyrics files, so it has a list of its own. This is
// the list of the kind that isn't showing.
let otherList = { items: [], selected: -1 };
let songsMode = 'transcribe'; // the mode the song list's results are from
let stopConverting = false;
let gpuUsable = false;
let serverOutDir = '';
let selected = -1;
let busy = false;
let download = null; // { model, done, total }
// Fixed when a batch starts, so progress matches the settings it runs with.
let run = { isolate: false, mixed: false, sync: false, align: false, started: 0 };
let canIsolate = false;
let canAlign = false;
// Which version the lyrics pane shows, if the song has it: 'txt', 'lrc' or 'genius'.
let view = 'txt';

// Rough share of a song's time per step, for the overall percentage.
const STEP_WEIGHT = { downloading: 8, decoding: 2, isolating: 45, transcribing: 45, timing: 12 };
const ACTIVE = ['loading', 'downloading', 'decoding', 'isolating', 'transcribing', 'timing', 'converting'];
const MEASURED = ['downloading', 'isolating', 'transcribing', 'timing'];
const FINISHED = ['done', 'skipped', 'error', 'cancelled'];

function stepsFor(it) {
  const steps = [];
  if (it.kind === 'server') steps.push('downloading');
  steps.push('decoding');
  if (run.isolate) steps.push('isolating');
  if (!run.sync) steps.push('transcribing');
  if (run.align) steps.push('timing');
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
    timing: 'Timing each line to the vocals',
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
  gpuUsable = gpu.whisper || gpu.isolation;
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
  canIsolate = snap.can_isolate;
  canAlign = snap.can_align;
  renderGpu(snap.gpu);
  serverOutDir = snap.server_out_dir;
  // Songs passed at launch need a mode that takes songs.
  const argFiles = await invoke('initial_files');
  if (argFiles.length && converting()) settings.mode = 'transcribe';
  if (!converting()) songsMode = settings.mode;
  renderSettings();
  render();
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
  if (tab) showTab(tab);
});

function showTab(tab) {
  for (const b of $('tabs').querySelectorAll('button')) b.classList.toggle('on', b.dataset.tab === tab);
  $('tab-files').hidden = tab !== 'files';
  $('tab-server').hidden = tab !== 'server';
  if (tab === 'server') window.openServerTab?.();
}

// ---------------------------------------------------------------- settings

function converting() { return settings?.mode === 'convert'; }

// Exact .lrc timing is measured on the isolated vocals.
function needsVocals() {
  return canAlign && !converting() && (settings.mode === 'sync' || settings.format !== 'txt');
}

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
  for (const id of ['language', 'format', 'cpu', 'mode']) {
    for (const b of $(id).querySelectorAll('button')) b.classList.toggle('on', b.dataset.v === settings[id]);
  }
  for (const b of $('lead').querySelectorAll('button')) b.classList.toggle('on', Number(b.dataset.v) === (settings.lead_ms || 0));
  const sync = settings.mode === 'sync';
  // The sync mode needs the timing model, which comes with vocal isolation.
  $('mode').querySelector('[data-v="sync"]').hidden = !canAlign;
  const conv = converting();
  for (const id of ['model-row', 'language-row', 'format-row']) $(id).hidden = sync || conv;
  for (const id of ['cpu-row', 'genius-row', 'tabs']) $(id).hidden = conv;
  $('isolate-row').hidden = conv || !canIsolate;
  $('gpu-row').hidden = conv || !gpuUsable;
  if (conv) showTab('files');
  $('drop-title').textContent = conv ? 'Drop .lrc or .txt files or folders here' : 'Drop songs or folders here';
  $('formats').textContent = conv ? 'If a song has both, the .lrc is used' : 'mp3, flac, wav, ogg, opus, m4a and more';
  $('lead-row').hidden = conv || !canAlign || (!sync && settings.format === 'txt');
  $('empty-hint').innerHTML = conv
    ? 'Add lyrics files and press <b>Convert</b> to get texts you can paste into Genius.'
    : sync
    ? 'Add a song, check its lyrics here, then press <b>Make .lrc</b>.'
    : 'Add a song, press <b>Transcribe</b>, then pick it in the list.';
  $('isolate').checked = !!settings.isolate || needsVocals();
  $('isolate').disabled = busy || needsVocals();
  $('isolate-note').textContent = needsVocals()
    ? '— always on for .lrc, the timing needs it'
    : '— much better on busy mixes, about twice as slow';
  $('gpu').checked = !!settings.gpu;
  $('genius').checked = !!settings.genius;
  $('reset-out').hidden = !settings.out_dir;
  renderOutDir();
}

// Server songs have no folder of their own: say where their lyrics go.
function renderOutDir() {
  const el = $('outdir');
  el.textContent = settings.out_dir ?? (converting() ? 'Next to each lyrics file' : 'Next to each audio file');
  el.title = settings.out_dir ?? '';
  const note = $('outdir-note');
  note.hidden = !!settings.out_dir || !items.some((i) => i.kind === 'server');
  note.textContent = `Server songs: ${serverOutDir}, in a folder per album`;
  note.title = serverOutDir;
}

async function saveSettings(patch) {
  settings = { ...settings, ...patch };
  renderSettings();
  try { await invoke('save_settings', { settings }); } catch (e) { setStatus(String(e)); }
}

$('model').addEventListener('change', (e) => saveSettings({ model: e.target.value }));
$('isolate').addEventListener('change', (e) => saveSettings({ isolate: e.target.checked }));
$('genius').addEventListener('change', (e) => saveSettings({ genius: e.target.checked }));
$('gpu').addEventListener('change', (e) => saveSettings({ gpu: e.target.checked }));
for (const id of ['language', 'format', 'cpu']) {
  $(id).addEventListener('click', (e) => {
    const v = e.target.closest('button')?.dataset.v;
    if (v) saveSettings({ [id]: v });
  });
}
$('mode').addEventListener('click', (e) => {
  const v = e.target.closest('button')?.dataset.v;
  if (!v || v === settings.mode) return;
  if ((v === 'convert') !== converting()) {
    [otherList, items, selected] = [{ items, selected }, otherList.items, otherList.selected];
    setStatus('');
  }
  // Results of the other mode don't apply any more.
  const stale = v !== 'convert' && v !== songsMode;
  if (v !== 'convert') songsMode = v;
  for (const it of stale ? items : []) {
    if (FINISHED.includes(it.stage)) Object.assign(it, { stage: 'queued', progress: 0, message: null, lyrics: null, lrc: null, genius: null });
  }
  saveSettings({ mode: v }).then(render);
});
$('lead').addEventListener('click', (e) => {
  const v = e.target.closest('button')?.dataset.v;
  if (v != null) saveSettings({ lead_ms: Number(v) });
});
$('pick-out').addEventListener('click', async () => {
  const dir = await dialog.open({ directory: true, title: 'Save lyrics to…' });
  if (dir) saveSettings({ out_dir: dir });
});
$('reset-out').addEventListener('click', () => saveSettings({ out_dir: null }));

// ---------------------------------------------------------------- queue

async function addPaths(paths) {
  if (!paths?.length || busy) return;
  const conv = converting();
  const files = await invoke(conv ? 'expand_lyrics_paths' : 'expand_paths', { paths });
  const added = addItems(files.map((path) => ({ kind: 'file', path, key: path, name: path.split(/[\\/]/).pop() })));
  if (!added) {
    const none = conv ? 'No .lrc or .txt files found there.' : 'No audio files found there.';
    setStatus(files.length ? 'Those are already in the list.' : none);
  }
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
    multiple: true, title: converting() ? 'Choose lyrics files' : 'Choose songs',
    filters: [converting() ? { name: 'Lyrics', extensions: ['lrc', 'txt'] } : { name: 'Audio', extensions }],
  });
  if (picked) addPaths(Array.isArray(picked) ? picked : [picked]);
});
$('add-folder').addEventListener('click', async () => {
  const dir = await dialog.open({ directory: true, title: converting() ? 'Choose a folder of lyrics files' : 'Choose a folder of songs' });
  if (dir) addPaths([dir]);
});
$('clear').addEventListener('click', () => { items = []; selected = -1; render(); window.onQueueChanged?.(); });

$('start').addEventListener('click', async () => {
  if (converting()) return convertAll();
  // Re-run everything that isn't finished; finished songs are kept as they are.
  const todo = items.filter((i) => !['done', 'skipped'].includes(i.stage));
  const jobs = todo.length ? todo : items;
  for (const i of jobs) Object.assign(i, { stage: 'queued', progress: 0, message: null, detail: null, stageStart: 0, lrc: null });
  batch = jobs;
  startRun();
  busy = true;
  render();
  try {
    await invoke('transcribe', {
      items: jobs.map((i) => {
        const lyrics = run.sync && i.pasted?.trim() ? i.pasted : null;
        return i.kind === 'server' ? { kind: 'server', song: i.song, lyrics } : { kind: 'file', path: i.path, lyrics };
      }),
    });
  } catch (e) {
    busy = false;
    setStatus(String(e));
    render();
  }
});
$('cancel').addEventListener('click', () => { stopConverting = true; invoke('cancel'); });

async function convertAll() {
  const todo = items.filter((i) => i.stage !== 'done');
  batch = todo.length ? todo : items;
  for (const i of batch) Object.assign(i, { stage: 'queued', message: null });
  busy = true;
  stopConverting = false;
  let failed = 0;
  for (const it of batch) {
    if (stopConverting) { it.stage = 'cancelled'; continue; }
    it.stage = 'converting';
    render();
    try {
      const r = await invoke('convert_lyrics', { path: it.path });
      Object.assign(it, { stage: 'done', lyrics: r.text, genius: r.text, outputs: [r.output] });
    } catch (e) {
      Object.assign(it, { stage: 'error', message: String(e) });
      failed++;
    }
  }
  if (!items[selected]?.genius) selected = items.findIndex((i) => i.genius);
  busy = false;
  const done = batch.filter((i) => i.stage === 'done').length;
  statusText = `${done} converted${failed ? `, ${failed} failed` : ''}`;
  render();
}

function startRun() {
  const sync = settings.mode === 'sync';
  run = {
    isolate: canIsolate && (!!settings.isolate || needsVocals()),
    mixed: !sync && settings.language === 'mixed',
    sync,
    align: needsVocals(),
    started: Date.now(),
  };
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
  if (ev.lrc != null) item.lrc = ev.lrc;
  if (ev.genius != null) item.genius = ev.genius;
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
    const measured = MEASURED.includes(it.stage);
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
      m.className = it.stage === 'error' ? 'msg' : 'msg info';
      m.textContent = it.message;
      li.appendChild(m);
    }
    q.appendChild(li);
  });

  const n = items.length;
  const noun = converting() ? 'file' : 'song';
  $('queue-count').textContent = n ? `${n} ${noun}${n === 1 ? '' : 's'}` : `No ${noun}s yet`;
  $('clear').hidden = !n || busy;
  $('start').disabled = !n || busy;
  $('start').textContent = busy ? 'Working…' : converting() ? 'Convert' : settings?.mode === 'sync' ? 'Make .lrc' : 'Transcribe';
  $('cancel').hidden = !busy;
  for (const id of ['add-files', 'add-folder', 'model', 'pick-out', 'gpu', 'genius', 'add-all', 'e-load', 'e-clear']) $(id).disabled = busy;
  if (settings) $('isolate').disabled = busy || needsVocals();
  $('e-text').readOnly = busy;
  for (const b of document.querySelectorAll('.seg button')) b.disabled = busy;

  renderViewer();
  renderStatus();
}

// The song whose lyrics the editor holds, so typing isn't undone by re-renders.
let editorKey = null;

// The saved file that holds this version (the first one if it wasn't saved).
function shownFile(it, version) {
  const files = it.outputs ?? [];
  const isGenius = (f) => f.endsWith('.genius.txt');
  const fits = {
    genius: isGenius,
    lrc: (f) => f.endsWith('.lrc'),
    txt: (f) => f.endsWith('.txt') && !isGenius(f),
  }[version];
  return files.find(fits) ?? files[0];
}

function renderViewer() {
  const it = items[selected];
  const sync = settings?.mode === 'sync';
  const editing = sync && it && !['done', 'skipped'].includes(it.stage);
  const has = it && it.lyrics != null && !editing;
  $('editor').hidden = !editing;
  $('empty').hidden = has || editing;
  $('viewer').hidden = !has;
  if (editing) return renderEditor(it);
  editorKey = null;
  if (!has) return;
  $('v-title').textContent = it.kind === 'server' ? it.name : it.name.replace(/\.[^.]+$/, '');
  const meta = [];
  if (it.language) meta.push(LANG_NAME[it.language] ?? it.language);
  if (it.seconds) meta.push(`${Math.round(it.seconds)} s`);
  // Syncing gives no plain version: that is the text the user put in.
  const versions = converting() ? { genius: it.genius } : { txt: sync && it.lrc != null ? null : it.lyrics, lrc: it.lrc, genius: it.genius };
  const shown = versions[view] != null ? view : ['txt', 'lrc', 'genius'].find((v) => versions[v] != null);
  let count = 0;
  for (const b of $('v-view').querySelectorAll('button')) {
    b.hidden = versions[b.dataset.v] == null;
    b.classList.toggle('on', b.dataset.v === shown);
    count += !b.hidden;
  }
  $('v-view').hidden = count < 2;
  const file = shownFile(it, shown);
  $('show').dataset.file = file ?? '';
  if (file) meta.push(file);
  $('v-meta').textContent = meta.join(' · ');
  $('v-text').textContent = versions[shown] || 'No vocals recognised in this song.';
  $('show').disabled = !it.outputs?.length;
}

function renderEditor(it) {
  $('e-title').textContent = it.kind === 'server' ? it.name : it.name.replace(/\.[^.]+$/, '');
  const box = $('e-text');
  if (editorKey !== it.key) {
    editorKey = it.key;
    box.value = it.pasted ?? it.found?.text ?? '';
    if (it.kind === 'file' && it.found === undefined && it.pasted === undefined) {
      it.found = 'pending';
      invoke('find_lyrics', { path: it.path }).then((f) => {
        it.found = f ?? null;
        if (editorKey === it.key && it.pasted === undefined) box.value = f?.text ?? '';
        renderEditorMeta(it);
      }).catch(() => { it.found = null; renderEditorMeta(it); });
    }
  }
  renderEditorMeta(it);
}

function renderEditorMeta(it) {
  let meta;
  if (it.pasted?.trim() && it.pasted !== it.found?.text) meta = 'Your text · used for this song';
  else if (it.found === 'pending') meta = 'Looking for lyrics…';
  else if (it.found) meta = `Found ${it.found.source} · edit if needed`;
  else if (it.kind === 'server') meta = 'Uses the lyrics in the song file if it has them, or paste them here';
  else meta = 'No lyrics found in the song or next to it: paste them here';
  $('e-meta').textContent = meta;
  if (it.stage === 'error' && it.message) $('e-meta').textContent = it.message;
}

$('e-text').addEventListener('input', () => {
  const it = items[selected];
  if (!it) return;
  it.pasted = $('e-text').value;
  renderEditorMeta(it);
});
$('e-clear').addEventListener('click', () => {
  const it = items[selected];
  if (!it) return;
  it.pasted = '';
  $('e-text').value = '';
  renderEditorMeta(it);
  $('e-text').focus();
});
$('e-load').addEventListener('click', async () => {
  const it = items[selected];
  const file = await dialog.open({ title: 'Choose a lyrics file', filters: [{ name: 'Lyrics', extensions: ['txt', 'lrc'] }] });
  if (!file || !it) return;
  try {
    const text = await invoke('read_lyrics_file', { path: file });
    it.pasted = text;
    if (items[selected] === it) $('e-text').value = text;
    renderEditorMeta(it);
  } catch (e) { setStatus(String(e)); }
});
$('v-view').addEventListener('click', (e) => {
  const v = e.target.closest('button')?.dataset.v;
  if (v) { view = v; renderViewer(); }
});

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
  if (busy && converting()) {
    const n = batch.filter((i) => FINISHED.includes(i.stage)).length;
    $('overall').firstElementChild.style.width = `${(n / batch.length) * 100}%`;
    $('status').textContent = `Converting ${Math.min(n + 1, batch.length)} of ${batch.length}`;
    return;
  }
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
  await navigator.clipboard.writeText($('v-text').textContent);
  $('copy').textContent = 'Copied';
  setTimeout(() => ($('copy').textContent = 'Copy'), 1200);
});
$('show').addEventListener('click', () => {
  const out = $('show').dataset.file;
  if (out) invoke('reveal', { path: out }).catch((e) => setStatus(String(e)));
});

init().catch((e) => setStatus(String(e)));
