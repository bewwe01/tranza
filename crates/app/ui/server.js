// Navidrome / Subsonic browser. Uses addItems / inQueue / setStatus from app.js.
(() => {
  let status = null; // { url, user }
  let mode = 'artists'; // or 'playlists'
  let stack = []; // views: { kind, id, title }
  let rows = []; // what the list shows now
  let viewSongs = []; // songs of the current album/playlist (for "Add all")
  let searchTimer = null;
  let loadSeq = 0;

  const fmtTime = (s) => (s ? `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}` : '');
  const host = (url) => url.replace(/^https?:\/\//, '');

  async function refreshStatus() {
    status = await invoke('server_status');
    if (status && status.real_names == null) {
      // Signed in with an older Tranza, which didn't ask for real file names.
      $('srv-url').value = status.url;
      $('srv-user').value = status.user;
      $('login-msg').textContent = 'Please sign in once more, so lyrics can be saved under each song\'s real file name.';
      status = null;
    }
    $('login').hidden = !!status;
    $('browser').hidden = !status;
    if (status) {
      $('srv-who').textContent = `${status.user} @ ${host(status.url)}`;
      $('srv-names').hidden = status.real_names;
    } else if (settings?.server == null) {
      $('srv-url').value ||= '';
    }
  }

  window.openServerTab = async () => {
    await refreshStatus();
    if (status && !stack.length) home();
    if (!status) $('srv-url').focus();
  };

  // ------------------------------------------------------------- sign in

  $('login').addEventListener('submit', async (e) => {
    e.preventDefault();
    const msg = $('login-msg');
    msg.classList.remove('error');
    msg.textContent = 'Connecting…';
    $('srv-connect').disabled = true;
    try {
      const st = await invoke('server_connect', {
        url: $('srv-url').value, user: $('srv-user').value, password: $('srv-pass').value,
      });
      $('srv-pass').value = '';
      settings.server = { url: st.url, user: st.user };
      msg.textContent = 'Works with Navidrome and other Subsonic servers. Your password is not stored.';
      await refreshStatus();
      home();
    } catch (err) {
      msg.textContent = String(err);
      msg.classList.add('error');
    } finally {
      $('srv-connect').disabled = false;
    }
  });

  $('srv-out').addEventListener('click', async () => {
    await invoke('server_disconnect');
    settings.server = null;
    $('srv-url').value = status?.url ?? '';
    $('srv-user').value = status?.user ?? '';
    stack = [];
    await refreshStatus();
  });

  // ------------------------------------------------------------- navigation

  function home() {
    $('srv-search').value = '';
    stack = [mode === 'artists' ? { kind: 'artists', title: 'Artists' } : { kind: 'playlists', title: 'Playlists' }];
    load();
  }

  function open(view) {
    stack.push(view);
    load();
  }

  $('srv-mode').addEventListener('click', (e) => {
    const v = e.target.closest('button')?.dataset.v;
    if (!v) return;
    mode = v;
    for (const b of $('srv-mode').querySelectorAll('button')) b.classList.toggle('on', b.dataset.v === v);
    home();
  });

  $('srv-search').addEventListener('input', () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => {
      const q = $('srv-search').value.trim();
      if (!q) return home();
      stack = [{ kind: 'search', id: q, title: `Search “${q}”` }];
      load();
    }, 300);
  });

  function renderCrumbs() {
    const c = $('crumbs');
    c.innerHTML = '';
    stack.forEach((v, i) => {
      if (i) c.append(' › ');
      if (i === stack.length - 1) {
        const s = document.createElement('span');
        s.className = 'here';
        s.textContent = v.title;
        c.append(s);
      } else {
        const b = document.createElement('button');
        b.textContent = v.title;
        b.onclick = () => { stack = stack.slice(0, i + 1); load(); };
        c.append(b);
      }
    });
  }

  async function load() {
    const seq = ++loadSeq;
    const view = stack[stack.length - 1];
    renderCrumbs();
    viewSongs = [];
    rows = [{ info: 'Loading…' }];
    renderList();
    try {
      const next = await fetchRows(view);
      if (seq !== loadSeq) return; // a newer view was opened meanwhile
      rows = next.length ? next : [{ info: 'Nothing here.' }];
    } catch (err) {
      if (seq !== loadSeq) return;
      rows = [{ info: String(err) }];
    }
    renderList();
  }

  const songRow = (s) => ({
    song: s,
    title: `${s.track ? s.track + '. ' : ''}${s.title}`,
    sub: [s.artist, s.album, fmtTime(s.duration)].filter(Boolean).join(' · '),
  });

  async function fetchRows(view) {
    switch (view.kind) {
      case 'artists':
        return (await invoke('server_artists')).map((a) => ({
          title: a.name, sub: `${a.album_count} album${a.album_count === 1 ? '' : 's'}`,
          open: { kind: 'artist', id: a.id, title: a.name },
        }));
      case 'artist':
        return (await invoke('server_albums', { artist: view.id })).map((al) => ({
          title: al.name, sub: [al.year, `${al.song_count} song${al.song_count === 1 ? '' : 's'}`].filter(Boolean).join(' · '),
          open: { kind: 'album', id: al.id, title: al.name },
        }));
      case 'album':
        viewSongs = await invoke('server_album_songs', { album: view.id });
        return viewSongs.map(songRow);
      case 'playlists':
        return (await invoke('server_playlists')).map((p) => ({
          title: p.name, sub: `${p.song_count} song${p.song_count === 1 ? '' : 's'}`,
          open: { kind: 'playlist', id: p.id, title: p.name },
        }));
      case 'playlist':
        viewSongs = await invoke('server_playlist_songs', { playlist: view.id });
        return viewSongs.map(songRow);
      case 'search': {
        const r = await invoke('server_search', { query: view.id });
        viewSongs = r.songs;
        const out = [];
        if (r.songs.length) out.push({ head: 'Songs' }, ...r.songs.map(songRow));
        if (r.albums.length) {
          out.push({ head: 'Albums' }, ...r.albums.map((al) => ({
            title: al.name, sub: [al.artist, al.year].filter(Boolean).join(' · '),
            open: { kind: 'album', id: al.id, title: al.name },
          })));
        }
        if (r.artists.length) {
          out.push({ head: 'Artists' }, ...r.artists.map((a) => ({
            title: a.name, sub: `${a.album_count} albums`, open: { kind: 'artist', id: a.id, title: a.name },
          })));
        }
        return out;
      }
    }
    return [];
  }

  const keyOf = (song) => `srv:${song.id}`;
  const entryOf = (song) => ({
    kind: 'server', song, key: keyOf(song), name: song.artist ? `${song.artist} – ${song.title}` : song.title,
  });

  function renderList() {
    const ul = $('srv-list');
    ul.innerHTML = '';
    for (const r of rows) {
      const li = document.createElement('li');
      if (r.info || r.head) {
        li.className = r.head ? 'head' : 'info';
        li.textContent = r.info ?? r.head;
        ul.append(li);
        continue;
      }
      const main = document.createElement('div');
      main.className = 'main';
      const b = document.createElement('b');
      b.textContent = r.title;
      const sm = document.createElement('small');
      sm.textContent = r.sub ?? '';
      main.append(b, sm);
      li.append(main);
      if (r.song) {
        const act = document.createElement('span');
        const added = inQueue(keyOf(r.song));
        act.className = 'act' + (added ? ' added' : '');
        act.textContent = added ? '✓ In list' : '+ Add';
        li.append(act);
        li.onclick = () => { if (!busy) { addItems([entryOf(r.song)]); renderList(); } };
      } else if (r.open) {
        const chev = document.createElement('span');
        chev.className = 'chev';
        chev.textContent = '›';
        li.append(chev);
        li.onclick = () => open(r.open);
      }
      ul.append(li);
    }
    const missing = viewSongs.filter((s) => !inQueue(keyOf(s)));
    $('add-all').hidden = !missing.length || viewSongs.length < 2;
    $('add-all').textContent = `+ Add all ${missing.length}`;
  }

  $('add-all').addEventListener('click', () => {
    addItems(viewSongs.map(entryOf));
    renderList();
  });

  window.onQueueChanged = () => { if (status) renderList(); };

  // Prefill the form with the last server after signing out.
  invoke('server_status').then((st) => {
    if (st) { $('srv-url').value = st.url; $('srv-user').value = st.user; }
  });
})();
