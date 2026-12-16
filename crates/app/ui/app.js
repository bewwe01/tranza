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

// ---------------------------------------------------------------- init

async function init() {
  const snap = await invoke('get_state');
  settings = snap.settings;
  models = snap.models;
  extensions = snap.extensions;
  busy = snap.busy;
  $('isolate-row').hidden = !snap.can_isolate;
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
  for (const id of ['language', 'format']) {
    for (const b of $(id).querySelectorAll('button')) b.classList.toggle('on', b.dataset.v === settings[id]);
  }
  $('isolate').checked = !!settings.isolate;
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
for (const id of ['language', 'format']) {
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
  const run = todo.length ? todo : items;
  for (const i of run) Object.assign(i, { stage: 'queued', progress: 0, message: null });
  batch = run;
  busy = true;
  render();
  try {
    await invoke('transcribe', {
      items: run.map((i) => (i.kind === 'server' ? { kind: 'server', song: i.song } : { kind: 'file', path: i.path })),
    });
  } catch (e) {
    busy = false;
    setStatus(String(e));
    render();
  }
});
$('cancel').addEventListener('click', () => invoke('cancel'));

let batch = [];
function onJob(ev) {
  const item = batch[ev.index];
  if (!item) return;
  // A "loading" event concerns the whole batch: show it on the first song only.
  item.stage = ev.stage;
  item.progress = ev.progress ?? 0;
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
    const measured = ['downloading', 'isolating', 'transcribing'].includes(it.stage) && it.progress > 0;
    if (measured) label += ` ${it.progress}%`;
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

    if (['loading', 'downloading', 'decoding', 'isolating', 'transcribing'].includes(it.stage)) {
      const bar = document.createElement('div');
      bar.className = 'bar' + (measured ? '' : ' indeterminate');
      const fill = document.createElement('i');
      if (measured) fill.style.width = `${it.progress}%`;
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
  for (const id of ['add-files', 'add-folder', 'model', 'pick-out', 'isolate', 'add-all']) $(id).disabled = busy;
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
    $('status').textContent = `Downloading model ${download.model}: ${mb(download.done)}${download.total ? ' / ' + mb(download.total) : ''} MB${pct}`;
    return;
  }
  if (busy) {
    const done = batch.filter((i) => ['done', 'skipped', 'error', 'cancelled'].includes(i.stage)).length;
    $('status').textContent = `${done} of ${batch.length} finished`;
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
