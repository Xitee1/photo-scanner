import { icon } from './icons.js';

const ACTIONS = ['auto', 'photo', 'scan', 'note', 'replace', 'none'];

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector) => document.querySelectorAll(selector);

// --- State ------------------------------------------------------------------

const server = {
  settings: null,
  scanner: { phase: 'idle', connected: false },
  photos: [],
  pending: 0,
  last: null,
};
const view = {
  photo: null, // name of the open photo, null shows the overview
  file: null, // open scan or note, null shows the master
  slot: null, // free place for a new scan ('scan') or note ('note') that is chosen
  details: false,
  edit: null,
  selection: new Set(),
  kind: 'photo',
  dialog: null,
};
let scannerSeen = 0;
let loaded = false; // the photos have arrived

const currentPhoto = () => server.photos.find((photo) => photo.name === view.photo);
const findFile = (photo, file) =>
  [...photo.scans, ...photo.notes].find((entry) => entry.file === file);
const isRunning = () => ['searching', 'scanning'].includes(server.scanner.phase);
/** Size in mm, that of A4 as long as no scanner has been connected. */
const glass = () => server.settings?.capabilities ?? { width: 210, height: 297 };
/** The right edge of the glass in whole mm. */
const edge = () => Math.ceil(glass().width);

// --- Texts ------------------------------------------------------------------

const language = navigator.language.startsWith('de') ? 'de' : 'en';
const texts = await (await fetch(`locales/${language}.json`)).json();
const t = (key, params = {}) =>
  (texts[key] ?? key).replace(/{(\w+)}/g, (_, name) => params[name] ?? '');
const escape = (text) =>
  String(text).replace(/[&<>"]/g, (c) => `&#${c.charCodeAt(0)};`);
const number = (value, digits = 0) =>
  value.toLocaleString(language, { minimumFractionDigits: digits, maximumFractionDigits: digits });
const date = (text) =>
  new Date(text.replace(' ', 'T')).toLocaleString(language, {
    dateStyle: 'medium',
    timeStyle: 'short',
  });
const megabytes = (bytes) => `${number(bytes / 1e6, bytes < 1e7 ? 1 : 0)} MB`;
const duration = (seconds) =>
  seconds < 100
    ? t('seconds', { n: seconds })
    : t('minutes', { n: number(seconds / 60, seconds < 600 ? 1 : 0) });

// --- Server -----------------------------------------------------------------

async function api(method, path, body) {
  const response = await fetch(`api/${path}`, {
    method,
    headers: body ? { 'Content-Type': 'application/json' } : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  if (response.ok) return response.status === 200 ? response.json() : null;
  const error = response.status === 409 ? await response.json() : { key: 'invalid' };
  showMessage(t(`message_${error.key}`, error.params));
  return undefined;
}

const photoPath = (name) => `photos/${encodeURIComponent(name)}`;
const imageUrl = (entry, size) =>
  `api/files/${encodeURIComponent(entry.file)}/preview.jpg?size=${size}&v=${entry.version}`;
const fullUrl = (entry) =>
  `api/files/${encodeURIComponent(entry.file)}/full.jpg?v=${entry.version}`;

function connect() {
  const protocol = location.protocol === 'https:' ? 'wss' : 'ws';
  const socket = new WebSocket(`${protocol}://${location.host}/api/events`);
  socket.onmessage = ({ data }) => receive(JSON.parse(data));
  socket.onclose = () => {
    showMessage(t('connection_lost'));
    setTimeout(connect, 2000);
  };
}

function receive({ type, ...data }) {
  if (type === 'message') {
    showMessage(t(`message_${data.key}`, data.params), data.undo);
  } else if (type === 'settings') {
    server.settings = { label: server.settings?.label, ...data };
    const ratio = `${Math.round(glass().width)} / ${Math.round(glass().height)}`;
    document.documentElement.style.setProperty('--glass', ratio);
    render();
  } else if (type === 'scanner') {
    if (isRunning() && data.phase === 'returning' && !data.stopped)
      playTone(data.failed ? 'failed' : 'ready');
    server.scanner = data;
    scannerSeen = performance.now();
    followSetup();
    renderSide();
    renderMain();
    renderDialog();
    showLive();
  } else if (type === 'photos') {
    const before = currentPhoto();
    Object.assign(server, data);
    if (before) showNewFile(before);
    if (!loaded) followAddress();
    loaded = true;
    render();
  }
}

/** Show a scan or note that was added to the open photo. */
function showNewFile(before) {
  const photo = currentPhoto();
  if (!photo || view.edit) return;
  const known = [...before.scans, ...before.notes].map((entry) => entry.file);
  const added = [...photo.scans, ...photo.notes].find((entry) => !known.includes(entry.file));
  if (!added) return;
  if (view.slot === 'note') view.kind = 'photo';
  Object.assign(view, { file: added.file, slot: null });
}

// --- Building blocks --------------------------------------------------------

const iconButton = (action, name, label, attributes = '') =>
  `<button class="icon-button" data-action="${action}" title="${label}" aria-label="${label}"
    ${attributes}>${icon(name)}</button>`;

const button = (action, label, style, { iconName, attributes = '' } = {}) =>
  `<button class="button ${style}" data-action="${action}" ${attributes}>
    ${iconName ? icon(iconName) : ''}${label}</button>`;

const select = (name, label, options, value, disabled = '', title = '') =>
  `<label class="field" title="${title}"><span>${label}</span><select name="${name}" ${disabled}>${options
    .map(([key, text]) => `<option value="${key}" ${key == value ? 'selected' : ''}>${text}</option>`)
    .join('')}</select>${icon('dropDown')}</label>`;

/** Stays in its place when there is nothing to choose, and says why when you point at it. */
function scannerSelect(name, label, options, value, reason) {
  if (options.length > 1) return select(name, label, options, value);
  if (options.length) return select(name, label, options, value, 'disabled', reason);
  return select(name, label, [['', '–']], '', 'disabled', t('message_not_connected'));
}

const input = (name, label, value) =>
  `<label class="field"><span>${label}</span>
    <input name="${name}" value="${escape(value)}" autocomplete="off" /></label>`;

const toggle = (name, label, on, action = 'toggle') =>
  `<button class="switch" role="switch" aria-checked="${on}" data-action="${action}"
    data-value="${name}"><span>${label}</span><i></i></button>`;

const progressBar = '<div class="progress"><i></i></div>';
const scanProgress = `<div class="caption" data-status></div>
  <div class="progress" data-progress><i></i></div>`;

/** Replace the content only if it changed, so images do not flicker. */
function update(element, html) {
  if (element.source === html) return false;
  element.source = html;
  const scrolled = [...element.querySelectorAll('[data-scroll]')].map((e) => [
    e.dataset.scroll,
    e.scrollTop,
    e.scrollLeft,
  ]);
  element.innerHTML = html;
  for (const [name, top, left] of scrolled) {
    const area = $(`[data-scroll="${name}"]`, element);
    if (area) Object.assign(area, { scrollTop: top, scrollLeft: left });
  }
  return true;
}

// --- App bar ----------------------------------------------------------------

function renderTop() {
  const { label, folder } = server.settings;
  const path = [label, folder].filter(Boolean).join('/');
  const zoom = `<div class="zoom" title="${t('zoom')}">${icon('image')}
    <input type="range" id="zoom" min="80" max="400" value="${zoomLevel()}"
      aria-label="${t('zoom')}" />${icon('image')}</div>`;
  const selection = `<div class="selection">
    ${iconButton('clear-selection', 'close', t('clear_selection'))}
    <span>${t('selected', { n: view.selection.size })}</span><span class="spacer"></span>
    ${iconButton('turn-selection', 'turnLeft', t('turn_left'), 'data-value="-90"')}
    ${iconButton('turn-selection', 'turnRight', t('turn_right'), 'data-value="90"')}
    ${iconButton('ask-describe', 'editNote', t('describe'))}
    ${view.selection.size > 1 ? iconButton('ask-merge', 'merge', t('merge')) : ''}
    ${iconButton('ask-delete-selection', 'delete', t('delete'))}</div>`;
  update(
    $('#top'),
    `<h1>${t('title')}</h1>
    <div class="folder" title="${t('folder_tooltip')}">${icon('folder')}
      <span>${escape(path)}</span></div>
    <span class="spacer"></span>${view.photo ? '' : zoom}
    ${iconButton('theme', 'theme', t('theme'))}
    ${iconButton('settings', 'settings', t('settings'))}
    ${view.selection.size && !view.photo ? selection : ''}`,
  );
}

const zoomLevel = () => localStorage.getItem('zoom') ?? 160;

// --- Scanner ----------------------------------------------------------------

function estimate() {
  if (!server.settings.estimates) return '';
  const { seconds, bytes } = server.settings.estimates[view.kind];
  const mb = number(Math.max(1, bytes / 1e6));
  // The time is not known before the first scan with these settings.
  if (seconds === null) return t('estimate_size', { mb });
  return t('estimate', { time: duration(Math.round(seconds / 5) * 5), mb });
}

function qualitySelects() {
  const { capabilities, scanner_settings: saved } = server.settings;
  const quality = saved?.[view.kind] ?? {};
  const field = (name, values = [], text = String, reason = 'only') => {
    const options = values.map((value) => [value, text(value)]);
    const title = t(reason, { what: options[0]?.[1] });
    return scannerSelect(name, t(name), options, quality[name], title);
  };
  const { dpi_x: across, dpi_y: along, colors, depths } = capabilities ?? {};
  const same = along?.length === 0;
  return `${field('dpi_x', across, String, 'only_dpi')}
    ${field('dpi_y', same ? [quality.dpi_y] : along, String, same ? 'same_dpi' : 'only_dpi')}
    ${field('color', colors, (key) => t(`color_${key}`))}
    ${field('depth', depths, (n) => t('bits', { n }))}`;
}

function renderSide() {
  if (!server.settings) return;
  const { scanner, settings } = server;
  const options = settings[view.kind];
  const running = isRunning();
  const saved = settings.scanner_settings?.streaks;
  const streaks = view.dialog?.streaks ?? saved;
  const kinds = ['photo', 'note']
    .map(
      (kind) => `<button role="radio" aria-checked="${view.kind === kind}" data-action="kind"
        data-value="${kind}">${icon(view.kind === kind ? 'check' : kind === 'photo' ? 'image' : 'note')}
        ${t(kind)}</button>`,
    )
    .join('');

  let label = t(settings.scan_button === 'auto' ? 'scan' : 'scan_new');
  if (view.kind === 'note') label = t('scan_note');
  else if (view.photo) label = t('add_scan');
  const possible = view.kind === 'photo' || view.photo || server.last;
  const start = button('scan', label, 'filled', {
    iconName: view.kind === 'note' ? 'note' : 'scanner',
    attributes: scanner.connected && possible ? '' : 'disabled',
  });
  const stop = button('stop', t('stop'), 'outlined', {
    iconName: 'stop',
    attributes: scanner.stopping ? 'disabled' : '',
  });

  update(
    $('#side'),
    `<div class="controls" data-scroll="controls">
      <div class="glass ${running ? 'running' : ''}" title="${t(saved ? 'keep_clear' : 'glass')}">
        <div data-live></div>${hatched(streaks)}<i class="beam" hidden></i></div>
      ${scanner.light || !scanner.current ? '' : `<button class="link" data-action="setup">${t('setup')}</button>`}
      <div class="segments" role="radiogroup" aria-label="${t('kind')}">${kinds}</div>
      <div class="columns">${qualitySelects()}</div>
      ${['cut_border', 'turn', 'remove_streaks', 'even_light']
        .map((name) => toggle(name, t(name), options[name]))
        .join('')}
    </div>
    <div class="start">
      ${scanner.connected ? '' : `<div class="caption">${t(scanner.driver ? 'disconnected' : 'no_driver')}</div>`}
      ${scanProgress}
      ${running || scanner.queued ? stop : start}
      <div class="caption">${estimate()}</div>
    </div>`,
  );
  animateScanner();
}

function animateScanner() {
  const { phase, total, remaining, kind, photos, queued, stopped, stopping } = server.scanner;
  const timed = total !== null;
  const status = $('[data-status]');
  if (!status) return;
  const left = Math.max(0, (remaining ?? 0) - (performance.now() - scannerSeen) / 1000);
  const time = timed ? t('time_left', { s: Math.max(1, Math.ceil(left)) }) : '';
  const key =
    kind === 'note' ? 'scanning_note' : photos > 1 ? 'scanning_photos' : 'scanning_photo';
  const phases = {
    idle: '',
    searching: t(kind === 'setup' ? 'scanning_sheet' : 'searching') + time,
    scanning: t(key, { n: photos }) + time,
    returning: t(queued ? 'queued' : stopped ? 'stopped' : 'returning'),
  };
  const text = stopping ? t('stopping') : phases[phase];
  for (const element of $$('[data-status]'))
    if (element.textContent !== text) element.textContent = text;

  const done = total ? 1 - left / total : (server.scanner.done ?? 0);
  // The search is the first part of the bar, the scan is the rest.
  const share = {
    idle: 0,
    searching: kind === 'setup' ? done : done * 0.15,
    scanning: 0.15 + done * 0.85,
    returning: stopped ? 0 : 1,
  }[phase];
  for (const bar of $$('[data-progress] i')) bar.style.width = `${share * 100}%`;
}

const hatched = (streaks) =>
  `<div class="hatched" ${streaks ? `style="${between(streaks)}"` : 'hidden'}></div>`;
const between = ([from, to]) =>
  `left:${(from / glass().width) * 100}%;width:${((to - from) / glass().width) * 100}%`;

/** Show what the scanner reads. The next picture is loaded before it replaces the old one. */
let live = new Image();
let liveVersion = null;
let liveLoading = false;
function showLive() {
  const { live: version, position } = server.scanner;
  for (const beam of $$('.beam')) {
    beam.hidden = position === null;
    beam.style.top = `${(position / glass().height) * 98.5}%`;
  }
  const place = $('#dialog [data-live]') ?? $('[data-live]');
  if (!version) {
    live.remove();
    liveVersion = null;
    return;
  }
  if (liveVersion && live.parentElement !== place) place.replaceChildren(live);
  if (liveLoading || liveVersion === version) return;
  liveLoading = true;
  const next = new Image();
  const height = glass().height / glass().width;
  next.onload = () => {
    liveLoading = false;
    next.style.height = `${(next.naturalHeight / next.naturalWidth / height) * 100}%`;
    live.remove();
    live = next;
    liveVersion = version;
    showLive();
  };
  next.onerror = () => (liveLoading = false);
  next.src = `api/scanner/live.jpg?v=${version}`;
}

// --- Overview ---------------------------------------------------------------

const busyBox = (text = '') => `<div class="busy">${progressBar}${text}</div>`;

/** A new scan is not upright until the master is ready. */
const isRaw = ({ busy, scans }, entry) =>
  busy && scans.includes(entry) && entry.used === undefined;

function gridItem(photo) {
  const { name, master, scans, notes, busy } = photo;
  const shown = master ?? scans[0];
  const [width, height] = master?.size_mm ?? [];
  const selected = view.selection.has(name);
  const id = `data-value="${escape(name)}"`;
  return `<div class="item ${selected ? 'selected' : ''}"
      style="${width ? `--aspect:${width / height}` : ''}">
    <div class="thumb">
      <button class="open" data-action="open" ${id} aria-label="${escape(t('open', { name }))}">
        ${shown ? `<img alt="" loading="lazy" src="${imageUrl(shown, 400)}" />` : ''}</button>
      <button class="icon-button pick" data-action="pick" ${id} title="${t('select')}"
        aria-label="${t('select')}" aria-pressed="${selected}">
        ${icon(selected ? 'checkCircle' : 'circle')}</button>
      <div class="badges">${notes.length ? `<span title="${t('has_note')}">${icon('note')}</span>` : ''}
        ${scans.length > 1 ? `${scans.length}${icon('stack')}` : ''}</div>
      ${busy ? busyBox(t('busy')) : ''}
    </div>
    <div class="name caption"><span title="${escape(photo.note)}">${escape(name)}</span>
      ${master?.check_turn ? `<span class="warning" title="${t('check_turn')}">${icon('warning')}</span>` : ''}
    </div>
  </div>`;
}

/** Stands for a scan until it is clear which photo it is. */
const pendingItem = () =>
  `<div class="item"><div class="thumb">${busyBox(t('busy'))}</div></div>`;

const overview = () =>
  `<div class="grid ${view.selection.size ? 'selecting' : ''}" data-scroll="grid">
    ${[...server.photos.map(gridItem), ...Array(server.pending).fill(pendingItem())].join('') ||
    `<div class="empty">${t('empty')}</div>`}</div>`;

// --- One photo --------------------------------------------------------------

function viewer(photo) {
  const { master, scans, notes, busy } = photo;
  const file = view.file && findFile(photo, view.file);
  const shown = file ?? master ?? scans[0];
  const isNote = notes.includes(file);
  const locked = busy ? 'disabled' : '';
  const remove = file
    ? iconButton('ask-delete-file', 'delete', t(isNote ? 'delete_note' : 'delete_scan'), locked)
    : iconButton('ask-delete-photo', 'delete', t('delete_photo'), locked);
  const what = isNote ? 'note' : 'photo';
  const canSplit = file && !isNote && scans.length > 1;
  const tools = `${canSplit ? iconButton('split', 'split', t('split'), locked) : ''}
    ${iconButton('turn', 'turnLeft', t(`turn_${what}_left`), `data-value="-90" ${locked}`)}
    ${iconButton('turn', 'turnRight', t(`turn_${what}_right`), `data-value="90" ${locked}`)}
    ${master?.crop_mm && !file ? iconButton('edit', 'crop', t('crop'), locked) : ''}`;

  const tile = (entry, label, caption = '', title = '', style = '', overlay = '') =>
    `<button class="tile ${style}" data-action="show" data-value="${escape(entry?.file ?? '')}"
      aria-current="${!view.slot && (file ?? null) === (entry === master ? null : entry)}"
      title="${title}">
      <div>${entry ? `<img alt="" src="${imageUrl(entry, 400)}" />` : ''}
        ${isRaw(photo, entry) ? busyBox() : overlay}</div>
      <span class="caption">${label}${caption ? `<br />${caption}` : ''}</span></button>`;
  const scanTiles = scans.map((scan) => {
    if (scan.used === false)
      return tile(scan, t('scan_n', { n: scan.number }), t('unused'), t('unused_tooltip'), 'unused');
    const deg = scan.angle_on_glass === undefined ? null : number(scan.angle_on_glass);
    return tile(
      scan,
      t('scan_n', { n: scan.number }),
      isRaw(photo, scan) ? t('busy') : deg === null ? '' : `${deg}°`,
      deg === null ? '' : t('angle_tooltip', { deg }),
    );
  });
  const pendingTile = `<div class="tile"><div>${busyBox()}</div>
    <span class="caption">${t('busy')}</span></div>`;
  const addTile = (kind, name, label) =>
    `<button class="tile add" data-action="slot" data-value="${kind}"
      aria-current="${view.slot === kind}">
      <div>${icon(name)}</div><span class="caption">${label}</span></button>`;

  const image = `${
    shown
      ? `<img alt="" draggable="false" src="${imageUrl(shown, 2000)}" data-full="${fullUrl(shown)}" />`
      : ''
  }
    ${busy && !file ? busyBox(t('master_busy')) : ''}`;
  let title = escape(shown?.file ?? photo.name);
  if (view.slot) title = t(view.slot === 'note' ? 'scan_note' : 'add_scan');

  return `<div class="viewer">
    <div class="toolbar">${iconButton('home', 'back', t('back'))}
      <b>${title}</b><span class="spacer"></span>${view.slot ? '' : tools}
      ${iconButton('details', 'info', t('details_tooltip'), `aria-pressed="${view.details}"`)}
      ${view.slot ? '' : remove}</div>
    <div class="stage">
      ${view.slot ? freePlace(view.slot, master ?? scans[0]) : image}
      <button class="icon-button step previous" data-action="step" data-value="-1"
        title="${t('previous')}" aria-label="${t('previous')}">${icon('previous')}</button>
      <button class="icon-button step next" data-action="step" data-value="1"
        title="${t('next')}" aria-label="${t('next')}">${icon('next')}</button>
    </div>
    <div class="strip" data-scroll="strip">
      ${tile(master, t(busy ? 'master_busy' : 'master'), '', '', '', busy ? busyBox() : '')}<hr />
      ${scanTiles.join('')}${pendingTile.repeat(server.pending)}
      ${addTile('scan', 'add', t('add_scan'))}<hr />
      ${notes.map((note) => tile(note, t('note_n', { n: note.number }))).join('')}
      ${addTile('note', 'note', t('scan_note'))}
    </div>
  </div>`;
}

/** Shows how to place the photo again, turned, or the note. */
const freePlace = (kind, photo) => `<div class="bed"><div class="lay ${kind}">${
  kind === 'note' ? icon('note') : photo ? `<img alt="" src="${imageUrl(photo, 400)}" />` : ''
}</div></div>`;

function details(photo) {
  const { master, scans, notes } = photo;
  const file = view.file && findFile(photo, view.file);
  const shown = file ?? master;
  const rows = [];
  const add = (label, value) => rows.push(`<dt>${t(label)}</dt><dd>${value}</dd>`);
  const millimetres = (size) => `${size.map((side) => number(side)).join(' × ')} mm`;
  if (shown) {
    if (shown.scanned) add('scanned', date(shown.scanned));
    if (shown.combined_from) {
      const n = shown.combined_from.length;
      add('combined_from', n === 1 ? t('scan_1') : t('scans', { n }));
    }
    if (shown.dpi) add('resolution', `${[...new Set([shown.dpi].flat())].join(' × ')} dpi`);
    if (shown.color)
      add('color', `${t(`color_${shown.color}`)}, ${t('bits', { n: shown.depth })}`);
    if (shown.angle_on_glass !== undefined) add('on_glass', `${number(shown.angle_on_glass, 1)}°`);
    if (shown.size_mm) add('size', millimetres(shown.size_mm));
    if (shown.angle !== undefined)
      add('turned', `${number((Number((shown.turn + shown.angle).toFixed(1)) + 360) % 360, 1)}°`);
    add('file', megabytes(shown.bytes));
  }
  let title = t('master');
  if (file) title = t(notes.includes(file) ? 'note_n' : 'scan_n', { n: file.number });
  const row = (entry, name) =>
    `<button class="file" data-action="show" data-value="${escape(entry.file)}">
      ${icon(name)}<span>${escape(entry.file)}</span></button>`;
  return `<div class="details" data-scroll="details">
    <header>${t('details')}<span class="spacer"></span>
      ${iconButton('details', 'close', t('close'))}</header>
    ${input('name', t('name'), photo.name)}
    ${input('taken', t('taken'), photo.taken)}
    <label class="field"><span>${t('note_text')}</span>
      <textarea name="note" placeholder="${t('note_placeholder')}">${escape(photo.note)}</textarea></label>
    <div class="heading">${title}</div><dl>${rows.join('')}</dl>
    <div class="heading">${t('files')}</div>
    ${master ? row(master, 'image') : ''}${scans.map((scan) => row(scan, 'image')).join('')}
    ${notes.map((note) => row(note, 'note')).join('')}
    ${
      photo.sidecar
        ? `<button class="file" data-action="sidecar">${icon('document')}
          <span>${escape(photo.sidecar)}</span></button>`
        : ''
    }</div>`;
}

const editor = () => `<div class="viewer">
  <div class="toolbar">${iconButton('edit-cancel', 'close', t('cancel'))}<b>${t('crop')}</b></div>
  <div class="stage" style="margin:14px 20px;overflow:visible"></div>
  <div class="edit">
    <div><span>${t('rotation')}</span>
      <input type="range" id="fine" min="-45" max="45" step="0.1" value="${view.edit.fine}"
        aria-label="${t('rotation')}" />
      <output>${number(view.edit.fine, 1)}°</output></div>
    <div>${iconButton('edit-turn', 'turnLeft', t('quarter_left'), 'data-value="-90"')}
      ${iconButton('edit-turn', 'turnRight', t('quarter_right'), 'data-value="90"')}
      ${button('edit-automatic', t('automatic'), 'text')}<span class="spacer"></span>
      ${button('edit-cancel', t('cancel'), 'text')}
      ${button('edit-save', t('save'), 'filled')}</div>
  </div></div>`;

const HANDLES = { nw: [0, 0], n: [50, 0], ne: [100, 0], e: [100, 50] };
Object.assign(HANDLES, { se: [100, 100], s: [50, 100], sw: [0, 100], w: [0, 50] });

/** The file of the scan may be turned, but the crop refers to how the photo lay on the glass. */
function placeScan({ size, fileTurn, angle, fine }) {
  const [width, height] = fileTurn % 180 ? size.toReversed() : size;
  return `width:${(width / size[0]) * 100}%;height:${(height / size[1]) * 100}%;
    transform:translate(-50%,-50%) rotate(${angle + fine - fileTurn}deg)`;
}

/** Draw the first scan with the crop frame. Everything is in mm on the straightened scan. */
function drawCanvas() {
  const stage = $('.stage');
  const { edit } = view;
  if (!edit || !stage) return;
  const [width, height] = edit.size;
  const sideways = edit.turn % 180 !== 0;
  const scale = Math.min(
    stage.clientWidth / (sideways ? height : width),
    stage.clientHeight / (sideways ? width : height),
  );
  stage.innerHTML = `<div class="canvas" style="width:${width * scale}px;height:${height * scale}px;
      transform:translate(-50%,-50%) rotate(${edit.turn}deg)">
    <img alt="" src="${edit.image}" style="${placeScan(edit)}" />
    <div class="crop">${Object.entries(HANDLES)
      .map(([name, [x, y]]) => `<i data-handle="${name}" style="left:${x}%;top:${y}%"></i>`)
      .join('')}</div></div>`;
  const frame = $('.crop', stage);
  const place = () => {
    const [left, top, w, h] = edit.crop.map((value) => value * scale);
    Object.assign(frame.style, {
      left: `${left}px`,
      top: `${top}px`,
      width: `${w}px`,
      height: `${h}px`,
    });
  };
  place();
  frame.onpointerdown = (down) => {
    down.preventDefault();
    frame.setPointerCapture(down.pointerId);
    const handle = down.target.closest('i')?.dataset.handle ?? '';
    const [left, top, w, h] = edit.crop;
    const turned = (-edit.turn * Math.PI) / 180;
    const clamp = (value, low, high) => Math.min(Math.max(value, low), high);
    frame.onpointermove = (move) => {
      const dx = (move.clientX - down.clientX) / scale;
      const dy = (move.clientY - down.clientY) / scale;
      const x = dx * Math.cos(turned) - dy * Math.sin(turned);
      const y = dx * Math.sin(turned) + dy * Math.cos(turned);
      let [x0, y0, x1, y1] = [left, top, left + w, top + h];
      if (!handle) {
        x0 = clamp(left + x, 0, width - w);
        y0 = clamp(top + y, 0, height - h);
        [x1, y1] = [x0 + w, y0 + h];
      }
      if (handle.includes('w')) x0 = clamp(left + x, 0, x1 - 5);
      if (handle.includes('e')) x1 = clamp(left + w + x, x0 + 5, width);
      if (handle.includes('n')) y0 = clamp(top + y, 0, y1 - 5);
      if (handle.includes('s')) y1 = clamp(top + h + y, y0 + 5, height);
      edit.crop = [x0, y0, x1 - x0, y1 - y0];
      place();
    };
    frame.onpointerup = () => (frame.onpointermove = null);
  };
}

// --- Zoom -------------------------------------------------------------------

const MAX_ZOOM = 4; // screen pixels per pixel of the file

/**
 * Belongs to the picture with this url. The lengths are in CSS pixels, without a width the whole
 * picture is shown.
 */
const zoom = { url: null, width: null, x: 0, y: 0 };

const picture = () => (view.edit ? null : $('#main .stage > img'));

/** Load the picture with all its pixels. This happens once zooming starts. */
function loadFull() {
  const { dataset, naturalWidth, naturalHeight } = picture();
  if (zoom.url === dataset.full) return zoom.loading;
  const url = dataset.full;
  const full = new Image();
  full.src = url;
  const loading = full.decode().then(
    () => {
      if (zoom.url !== url) return;
      const { naturalWidth: width, naturalHeight: height } = full;
      // A scan can be finer in one direction. Its pixels become square, the finer side counts.
      const isSquare = Math.abs(width / height / zoom.ratio - 1) < 0.02;
      if (isSquare) zoom.ratio = width / height;
      Object.assign(zoom, { full, pixels: Math.max(width, height * zoom.ratio) });
      placePicture();
    },
    () => {}, // the smaller picture stays
  );
  const ratio = naturalWidth / naturalHeight;
  Object.assign(zoom, { url, loading, ratio, width: null, full: null, pixels: null });
  placePicture();
  return loading;
}

/** The width with which the whole picture fits, and with one screen pixel per pixel of the file. */
const fitWidth = ({ clientWidth, clientHeight }) => Math.min(clientWidth, clientHeight * zoom.ratio);
const realWidth = () => zoom.pixels && zoom.pixels / devicePixelRatio;

/** Put the picture where the zoom says. */
function placePicture() {
  const image = picture();
  if (image?.dataset.full !== zoom.url) Object.assign(zoom, { url: null, full: null });
  if (!image || !zoom.url) return;
  const stage = image.parentElement;
  if (zoom.full && image.src !== zoom.full.src) image.src = zoom.full.src;
  const width = zoom.width ?? fitWidth(stage);
  const height = width / zoom.ratio;
  const place = (space, size, offset) => {
    const start = size < space ? (space - size) / 2 : Math.min(0, Math.max(space - size, offset));
    return Math.round(start * devicePixelRatio) / devicePixelRatio; // keeps the pixels sharp
  };
  zoom.x = place(stage.clientWidth, width, zoom.x);
  zoom.y = place(stage.clientHeight, height, zoom.y);
  const sides = { left: zoom.x, top: zoom.y, width, height };
  for (const [side, value] of Object.entries(sides)) image.style[side] = `${value}px`;
  stage.classList.toggle('zoomed', zoom.width !== null);
}

/** Change the width of the picture, the point under the pointer stays where it is. */
function zoomTo(width, { clientX, clientY }) {
  const stage = picture().parentElement;
  const { left, top } = stage.getBoundingClientRect();
  const [x, y] = [clientX - left, clientY - top];
  const factor = (width ?? fitWidth(stage)) / (zoom.width ?? fitWidth(stage));
  Object.assign(zoom, { width, x: x - (x - zoom.x) * factor, y: y - (y - zoom.y) * factor });
  placePicture();
}

function zoomBy(factor, pointer) {
  if (!picture().naturalWidth) return;
  loadFull();
  const fit = fitWidth(picture().parentElement);
  const width = (zoom.width ?? fit) * factor;
  const largest = Math.max(fit, zoom.pixels ? realWidth() * MAX_ZOOM : fit * MAX_ZOOM);
  if (factor < 1 && width <= fit) zoomTo(null, pointer);
  else zoomTo(Math.min(width, largest), pointer);
}

const isOnPicture = ({ target }) =>
  picture() && target.closest('.stage') && !target.closest('button');

$('#main').addEventListener(
  'wheel',
  (event) => {
    if (!isOnPicture(event)) return;
    event.preventDefault();
    const lines = event.deltaMode === WheelEvent.DOM_DELTA_LINE ? 30 : 1;
    // Pinching on a touchpad arrives as small steps with the control key.
    zoomBy(Math.exp(-event.deltaY * lines * (event.ctrlKey ? 0.01 : 0.002)), event);
  },
  { passive: false },
);

$('#main').addEventListener('dblclick', async (event) => {
  if (!isOnPicture(event) || !picture().naturalWidth) return;
  if (zoom.width) return zoomTo(null, event);
  const { full: url } = picture().dataset;
  picture().parentElement.classList.add('loading');
  await loadFull();
  picture()?.parentElement.classList.remove('loading');
  if (zoom.pixels && picture()?.dataset.full === url) zoomTo(realWidth(), event);
});

/** One finger or the mouse moves the picture, two fingers zoom it. */
const pointers = new Map();
$('#main').addEventListener('pointerdown', (event) => {
  if (!isOnPicture(event) || event.button) return;
  event.target.closest('.stage').setPointerCapture(event.pointerId);
  pointers.set(event.pointerId, event);
});
$('#main').addEventListener('pointermove', (event) => {
  const before = pointers.get(event.pointerId);
  if (!before || !picture()) return;
  const other = [...pointers.values()].find(({ pointerId }) => pointerId !== event.pointerId);
  pointers.set(event.pointerId, event);
  if (other) {
    const distance = (a) => Math.hypot(a.clientX - other.clientX, a.clientY - other.clientY);
    zoomBy(distance(event) / Math.max(1, distance(before)), {
      clientX: (event.clientX + other.clientX) / 2,
      clientY: (event.clientY + other.clientY) / 2,
    });
  } else if (zoom.width) {
    zoom.x += event.clientX - before.clientX;
    zoom.y += event.clientY - before.clientY;
    placePicture();
  }
});
for (const type of ['pointerup', 'pointercancel'])
  $('#main').addEventListener(type, ({ pointerId }) => pointers.delete(pointerId));

function renderMain() {
  const main = $('#main');
  if (main.contains(document.activeElement) && document.activeElement.matches('input,textarea'))
    return; // do not disturb typing, focusout renders again
  const photo = currentPhoto();
  if (!photo) Object.assign(view, { photo: null, file: null, edit: null });
  if (photo && view.file && !findFile(photo, view.file)) view.file = null;
  const showDetails = Boolean(photo && view.details && !view.edit);
  document.body.classList.toggle('details-open', showDetails);
  if (!photo) {
    update(main, overview());
  } else if (view.edit) {
    if (update(main, `<div class="photo">${editor()}</div>`)) drawCanvas();
  } else {
    update(
      main,
      `<div class="photo ${showDetails ? 'with-details' : ''}">${viewer(photo)}
        ${showDetails ? details(photo) : ''}</div>`,
    );
    placePicture();
  }
}

// --- Dialogs and messages ---------------------------------------------------

function settingsDialog() {
  const { settings, scanner } = server;
  const { buttons, streaks } = settings.scanner_settings ?? {};
  const options = (keys, label) => keys.map((key) => [key, label(key)]);
  const scanners = (scanner.scanners ?? []).map(({ id, label }) => [id, escape(label)]);
  const isThere = scanners.some(([id]) => id === settings.scanner);
  const buttonSelects = (settings.capabilities?.buttons ?? []).map((name) =>
    select(
      `button-${name}`,
      t('button_n', { n: name }),
      options(ACTIONS, (key) => t(`action_${key}`)),
      buttons[name],
    ),
  );
  const noButtons = scanner.current ? [['none', t('action_none')]] : [];
  const [from, to] = streaks ?? [];
  const setup = scanner.light
    ? `${t('setup_last', { date: date(scanner.light) })}
      ${streaks ? t('streaks_from_to', { from, to }) : t('no_streaks')}.`
    : t(scanner.current ? 'setup_never' : 'message_not_connected');
  return `<div class="dialog" role="dialog" aria-label="${t('settings')}" data-scroll="settings"><h2>${t('settings')}</h2>
    <div class="heading" style="margin-top:0">${t('folder_and_files')}</div>
    ${input('folder', t('folder', { label: escape(settings.label ?? '') }), settings.folder)}
    <div class="columns">${input('prefix', t('prefix'), settings.prefix)}
      ${select('digits', t('digits'), options([3, 4, 5], String), settings.digits)}</div>
    ${select(
      'file_format',
      t('file_format'),
      options(['tiff', 'tiff-zlib', 'png'], (key) => t(`file_format_${key}`)),
      settings.file_format,
    )}
    ${select('margin', t('margin'), options([3, 5, 10], (n) => t('mm', { n })), settings.margin)}
    <div class="heading">${t('scanning')}</div>
    ${scannerSelect(
      'scanner',
      t('scanner'),
      scanners,
      isThere ? settings.scanner : scanner.current,
      t('only_scanner'),
    )}
    ${select(
      'scan_button',
      t('scan_button'),
      options(['auto', 'photo'], (key) => t(`action_${key}`)),
      settings.scan_button,
    )}
    ${
      buttonSelects.join('') ||
      scannerSelect('button', t('buttons'), noButtons, 'none', t('no_buttons'))
    }
    ${toggle('sound', t('sound'), settings.sound, 'toggle-sound')}
    <div class="heading">${t('light_and_streaks')}</div>
    <div class="light"><div class="caption">${setup}</div>
      ${button('setup', t('setup'), 'outlined')}</div>
    <div class="actions">${button('close-dialog', t('done'), 'text')}</div></div>`;
}

/** Three steps with a white sheet: place it, scan it, mark the streaks. */
function setupDialog({ step: current, measured }) {
  const steps = ['place_sheet', 'scan', 'mark_streaks']
    .map((key, index) => {
      const done = index + 1 < current;
      return `<li class="${done ? 'done' : ''}" ${index + 1 === current ? 'aria-current="step"' : ''}>
        <b>${done ? icon('check') : index + 1}</b>${t(key)}</li>`;
    })
    .join('');
  const field = (index, key) =>
    `<label class="field"><span>${t(key)}</span><input type="number" min="0" max="${edge()}"
      data-streak="${index}" /></label>`;
  const handle = (index, key) =>
    `<button class="handle" role="slider" data-handle="${index}" aria-label="${t(key)}"
      aria-valuemin="0" aria-valuemax="${edge()}"></button>`;
  const content = {
    1: () => `<div class="place" role="img" aria-label="${t('place_sheet_text')}"><i></i></div>`,
    2: () => `<div class="sheet"><div data-live></div><i class="beam" hidden></i></div>
      ${scanProgress}`,
    3: () => `<div class="sheet"><img alt="${t('high_contrast')}"
        src="api/setup/sheet.png?v=${encodeURIComponent(measured)}" />
        <div class="marked"></div>${handle(0, 'streaks_from')}${handle(1, 'streaks_to')}</div>
      <div class="ruler">${Array.from({ length: Math.ceil(glass().width / 50) }, (_, n) => n * 50)
        .map((mm) => `<span style="left:${(mm / glass().width) * 100}%">${mm}</span>`)
        .join('')}</div>
      <div class="columns">${field(0, 'streaks_from')}${field(1, 'streaks_to')}</div>`,
  }[current]();
  const next = {
    1: button('scan-sheet', t('scan_sheet'), 'filled', { iconName: 'scanner' }),
    2: '',
    3: button('save-setup', t('save'), 'filled'),
  }[current];
  return `<div class="dialog" role="dialog" aria-label="${t('setup')}"><h2>${t('setup')}</h2>
    <ol class="steps">${steps}</ol>${content}
    <div class="actions">
      ${current === 3 ? `${button('save-no-streaks', t('no_streaks'), 'text')}<span class="spacer"></span>` : ''}
      ${button('close-dialog', t('cancel'), 'text')}${next}</div></div>`;
}

/** Go on when the scan of the white sheet has ended, or back if it has failed. */
function followSetup() {
  const { dialog } = view;
  if (dialog?.step !== 2) return;
  if (isRunning()) dialog.started = true;
  if (isRunning() || !dialog.started) return;
  const { setup } = server.scanner;
  view.dialog = { kind: 'setup', step: 1 };
  if (setup) {
    const { streaks, measured } = setup;
    Object.assign(view.dialog, { step: 3, measured, streaks: [...(streaks ?? [0, 10])] });
  }
}

/** Show the marked area in the dialog and on the glass. */
function showStreaks() {
  const { step: current, streaks } = view.dialog ?? {};
  if (current !== 3) return;
  $('.marked').style = between(streaks);
  $('.hatched').hidden = false;
  $('.hatched').style = between(streaks);
  for (const handle of $$('[data-handle][role=slider]')) {
    const value = streaks[handle.dataset.handle];
    handle.style.left = `${(value / glass().width) * 100}%`;
    handle.setAttribute('aria-valuenow', value);
  }
  for (const field of $$('[data-streak]'))
    if (field !== document.activeElement) field.value = streaks[field.dataset.streak];
}

function moveStreak(index, value) {
  const { streaks } = view.dialog;
  const mm = Math.round(value);
  if (index === 0) streaks[0] = Math.max(0, Math.min(streaks[1] - 1, mm));
  else streaks[1] = Math.min(edge(), Math.max(streaks[0] + 1, mm));
  showStreaks();
}

const confirmDialog = ({ title, text, action }) =>
  `<div class="dialog small" role="alertdialog" aria-label="${escape(title)}">
    <h2>${escape(title)}</h2>${text ? `<p>${escape(text)}</p>` : ''}
    <div class="actions">${button('close-dialog', t('cancel'), 'text')}
      ${action === 'merge' ? button(action, t('combine'), 'text') : button(action, t('delete'), 'text danger')}
    </div></div>`;

const describeDialog = () =>
  `<div class="dialog small" role="dialog" aria-label="${t('describe')}">
    <h2>${t('describe')}</h2>
    ${input('taken', t('taken'), '')}
    <label class="field"><span>${t('note_text')}</span><textarea name="note"></textarea></label>
    <div class="actions">${button('close-dialog', t('cancel'), 'text')}
      ${button('describe', t('save'), 'filled')}</div></div>`;

const sidecarDialog = ({ title, text }) =>
  `<div class="dialog" role="dialog" aria-label="${escape(title)}"><h2>${escape(title)}</h2>
    <pre>${escape(text)}</pre>
    <div class="actions">${button('close-dialog', t('close'), 'text')}</div></div>`;

function renderDialog() {
  const { dialog } = view;
  const kinds = {
    settings: settingsDialog,
    setup: setupDialog,
    confirm: confirmDialog,
    describe: describeDialog,
    sidecar: sidecarDialog,
  };
  update($('#dialog'), dialog ? `<div class="scrim">${kinds[dialog.kind](dialog)}</div>` : '');
  showStreaks();
}

/** A new message takes the place of the last one, only those with an undo button stay. */
function showMessage(text, undo) {
  const message = document.createElement('div');
  message.innerHTML = `<span>${escape(text)}</span>
    ${undo ? button('undo', t('undo'), 'text', { attributes: `data-value="${undo}"` }) : ''}`;
  message.dataset.undo = undo ?? '';
  if (!undo) $('#snackbar [data-undo=""]')?.remove();
  $('#snackbar').append(message);
  setTimeout(() => message.remove(), undo ? 10000 : 5000);
}

// --- Sound ------------------------------------------------------------------

// Frequency in Hz, start and length in seconds
const TONES = {
  ready: [
    [660, 0, 0.14],
    [880, 0.13, 0.3],
  ],
  failed: [
    [330, 0, 0.3],
    [220, 0.32, 0.5],
  ],
};
const audio = new AudioContext();

function playTone(name) {
  // Browsers allow no sound before the first click on the page.
  if (!server.settings?.sound || audio.state !== 'running') return;
  for (const [frequency, start, length] of TONES[name]) {
    const begin = audio.currentTime + start;
    const tone = new OscillatorNode(audio, { frequency });
    const volume = new GainNode(audio, { gain: 0 });
    volume.gain.setValueAtTime(0, begin);
    volume.gain.linearRampToValueAtTime(0.12, begin + 0.015);
    volume.gain.exponentialRampToValueAtTime(0.0005, begin + length);
    tone.connect(volume).connect(audio.destination);
    tone.start(begin);
    tone.stop(begin + length);
  }
}

for (const type of ['pointerup', 'keydown'])
  addEventListener(type, () => audio.state === 'suspended' && audio.resume());

function render() {
  if (!server.settings) return;
  renderTop();
  renderSide();
  renderMain();
  renderDialog();
  showLive();
  if (loaded) updateAddress();
}

// --- Address ----------------------------------------------------------------

/** Open what the address says, for example #foto-0001/foto-0001-2.tif. */
function followAddress() {
  const [name, file] = location.hash.slice(1).split('/').map(decodeURIComponent);
  open(name || null, file ?? null);
}

function updateAddress() {
  const { photo, file } = view;
  const address = photo ? `#${[photo, file].filter(Boolean).map(encodeURIComponent).join('/')}` : '';
  if (address === location.hash) return;
  // The back button leads from a photo to the overview, not through all photos seen before.
  const change = Boolean(address) === Boolean(location.hash) ? 'replaceState' : 'pushState';
  history[change](null, '', address || location.pathname);
}

addEventListener('popstate', () => {
  followAddress();
  render();
});

// --- Actions ----------------------------------------------------------------

function saveSettings(change) {
  const { label, estimates, capabilities, scanner_settings, ...settings } = structuredClone(
    server.settings,
  );
  change(settings);
  return api('PUT', 'settings', settings);
}

function saveScannerSettings(change) {
  const settings = structuredClone(server.settings.scanner_settings);
  change(settings);
  return api('PUT', 'scanner/settings', settings);
}

function saveSetup(streaks) {
  view.dialog = null;
  return api('PUT', 'setup', { streaks });
}

/** Choose where the next scan goes. Leaving the place of a note goes back to photos. */
function chooseSlot(slot) {
  if (view.slot === 'note' || slot) view.kind = slot === 'note' ? 'note' : 'photo';
  view.slot = slot;
}

function open(name, file = null) {
  chooseSlot(null);
  Object.assign(view, { photo: name, file, edit: null });
}

function step(offset) {
  const index = server.photos.findIndex((photo) => photo.name === view.photo);
  const { length } = server.photos;
  if (length) open(server.photos[(index + offset + length) % length].name);
}

const actions = {
  theme() {
    const dark = document.documentElement.dataset.theme !== 'dark';
    setTheme(dark ? 'dark' : 'light');
    localStorage.setItem('theme', dark ? 'dark' : 'light');
  },
  settings: () => (view.dialog = { kind: 'settings' }),
  'close-dialog'() {
    const { kind, step: current } = view.dialog;
    view.dialog = null;
    if (kind === 'setup' && current === 2) return actions.stop();
  },
  kind(kind) {
    chooseSlot(null);
    view.kind = kind;
  },
  toggle: (name) =>
    saveSettings((settings) => (settings[view.kind][name] = !settings[view.kind][name])),
  'toggle-sound': () => saveSettings((settings) => (settings.sound = !settings.sound)),
  setup: () => (view.dialog = { kind: 'setup', step: 1 }),
  async 'scan-sheet'() {
    view.dialog = { kind: 'setup', step: 2 };
    const accepted = await api('POST', 'scans', { kind: 'setup' });
    if (accepted === undefined) view.dialog = { kind: 'setup', step: 1 };
  },
  'save-setup': () => saveSetup(view.dialog.streaks),
  'save-no-streaks': () => saveSetup(null),
  scan() {
    const { photo } = view;
    if (view.kind === 'note')
      return api('POST', 'scans', { kind: 'note', photo: photo ?? server.last });
    if (photo) return api('POST', 'scans', { kind: 'scan', photo });
    return api('POST', 'scans', { kind: server.settings.scan_button });
  },
  stop: () => api('DELETE', 'scans'),
  slot(kind) {
    view.file = null;
    chooseSlot(kind);
  },

  open(name) {
    if (view.selection.size) actions.pick(name);
    else open(name);
  },
  pick(name) {
    if (!view.selection.delete(name)) view.selection.add(name);
  },
  'clear-selection': () => view.selection.clear(),
  'turn-selection': (degrees) =>
    Promise.all(
      [...view.selection].map((name) =>
        api('POST', `${photoPath(name)}/turn`, { degrees: Number(degrees) }),
      ),
    ),
  'ask-delete-selection'() {
    if (view.selection.size === 1) return askDeletePhoto([...view.selection][0]);
    view.dialog = {
      kind: 'confirm',
      title: t('delete_photos_title', { n: view.selection.size }),
      text: t('delete_photos_text'),
      action: 'delete-photos',
      names: [...view.selection],
    };
  },

  'ask-describe': () => (view.dialog = { kind: 'describe', names: [...view.selection] }),
  async describe() {
    const { names } = view.dialog;
    const [taken, note] = ['taken', 'note'].map((name) =>
      $(`#dialog [name=${name}]`).value.trim(),
    );
    if (taken || note) {
      const done = await api('POST', 'photos/describe', { names, taken, note });
      if (done === undefined) return; // the message says why
    }
    view.dialog = null;
    view.selection.clear();
  },

  'ask-merge'() {
    const names = [...view.selection].sort();
    const title = t('merge_title', { n: names.length, name: names[0] });
    view.dialog = { kind: 'confirm', title, action: 'merge', names };
  },
  merge() {
    const { names } = view.dialog;
    view.dialog = null;
    view.selection.clear();
    return api('POST', 'photos/merge', { names });
  },
  split: () => api('POST', `${photoPath(view.photo)}/split`, { file: view.file }),

  home: () => open(null),
  step: (offset) => step(Number(offset)),
  show(file) {
    chooseSlot(null);
    view.file = findFile(currentPhoto(), file) ? file : null;
  },
  details: () => (view.details = !view.details),
  turn: (degrees) =>
    api('POST', `${photoPath(view.photo)}/turn`, { degrees: Number(degrees), file: view.file }),
  async sidecar() {
    const { sidecar } = currentPhoto();
    const response = await fetch(`api/files/${encodeURIComponent(sidecar)}`);
    view.dialog = { kind: 'sidecar', title: sidecar, text: await response.text() };
  },
  'ask-delete-photo': () => askDeletePhoto(view.photo),
  'delete-photos'() {
    const { names } = view.dialog;
    view.dialog = null;
    view.selection.clear();
    return api('POST', 'photos/delete', { names });
  },
  undo(key) {
    $(`#snackbar [data-undo="${key}"]`)?.remove();
    return api('POST', `undo/${key}`);
  },
  'ask-delete-file'() {
    const photo = currentPhoto();
    const file = findFile(photo, view.file);
    const what = photo.notes.includes(file) ? 'note' : 'scan';
    if (what === 'scan' && photo.scans.length === 1) return askDeletePhoto(photo.name);
    view.dialog = {
      kind: 'confirm',
      title: t(`delete_${what}_title`, { n: file.number }),
      text: t(`delete_${what}_text`, { file: file.file }),
      action: 'delete-file',
    };
  },
  'delete-file'() {
    const { photo, file } = view;
    Object.assign(view, { dialog: null, file: null });
    return api('DELETE', `${photoPath(photo)}/files/${encodeURIComponent(file)}`);
  },

  edit() {
    const { master, scans } = currentPhoto();
    const { size_mm: size, turn: fileTurn = 0 } = scans[0];
    view.edit = {
      image: imageUrl(scans[0], 2000),
      size: fileTurn % 180 ? size.toReversed() : size,
      fileTurn,
      turn: master.turn,
      angle: master.angle,
      fine: 0,
      crop: [...master.crop_mm],
      automatic: master.automatic,
    };
  },
  'edit-cancel': () => (view.edit = null),
  'edit-turn'(degrees) {
    view.edit.turn = (view.edit.turn + Number(degrees) + 360) % 360;
    drawCanvas();
  },
  'edit-automatic'() {
    const { edit } = view;
    edit.crop = [...edit.automatic.crop_mm];
    edit.fine = Math.min(45, Math.max(-45, edit.automatic.angle - edit.angle));
    $('#main').source = null;
  },
  async 'edit-save'() {
    const { turn, angle, fine, crop } = view.edit;
    view.edit = null;
    await api('PUT', `${photoPath(view.photo)}/edit`, {
      turn,
      angle: Number((angle + fine).toFixed(3)),
      crop_mm: crop.map((value) => Number(value.toFixed(2))),
    });
  },
};

function askDeletePhoto(name) {
  const photo = server.photos.find((entry) => entry.name === name);
  const files = [photo.master, ...photo.scans, ...photo.notes]
    .filter(Boolean)
    .map((entry) => entry.file);
  if (photo.sidecar) files.push(photo.sidecar);
  view.dialog = {
    kind: 'confirm',
    title: t('delete_photo_title'),
    text: t('delete_photo_text', { name, files: files.join(', ') }),
    action: 'delete-photos',
    names: [name],
  };
}

function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
}

document.addEventListener('click', async (event) => {
  const target = event.target.closest('[data-action]');
  if (!target || target.disabled) return;
  await actions[target.dataset.action](target.dataset.value);
  render();
});

document.addEventListener('pointerdown', (event) => {
  const handle = event.target.closest('[role=slider][data-handle]');
  if (!handle) return;
  event.preventDefault();
  handle.focus();
  handle.setPointerCapture(event.pointerId);
  const { left, width } = handle.parentElement.getBoundingClientRect();
  handle.onpointermove = ({ clientX }) =>
    moveStreak(Number(handle.dataset.handle), ((clientX - left) / width) * glass().width);
  handle.onpointerup = () => (handle.onpointermove = null);
});

document.addEventListener('input', ({ target }) => {
  if (target.dataset.streak) {
    if (target.value) moveStreak(Number(target.dataset.streak), Number(target.value));
  } else if (target.id === 'zoom') {
    localStorage.setItem('zoom', target.value);
    document.documentElement.style.setProperty('--zoom', `${target.value}px`);
  } else if (target.id === 'fine') {
    view.edit.fine = Number(target.value);
    $('.edit output').textContent = `${number(view.edit.fine, 1)}°`;
    $('.canvas img').style = placeScan(view.edit);
  }
});

document.addEventListener('change', async ({ target }) => {
  const { name, value } = target;
  if (!name || view.dialog?.kind === 'describe') return;
  if ($('#side').contains(target)) {
    await saveScannerSettings((settings) => {
      const quality = settings[view.kind];
      quality[name] = name === 'color' ? value : Number(value);
      if (!server.settings.capabilities.dpi_y.length) quality.dpi_y = quality.dpi_x;
    });
  } else if ($('#dialog').contains(target)) {
    if (name.startsWith('button-'))
      await saveScannerSettings((settings) => (settings.buttons[name.slice(7)] = value));
    else
      await saveSettings((settings) => {
        settings[name] = ['digits', 'margin'].includes(name) ? Number(value) : value;
      });
    $('#dialog').source = null; // show the saved value again if it was refused
  } else {
    const result = await api('PATCH', photoPath(view.photo), { [name]: value.trim() });
    if (result) open(result.name, view.file?.replace(view.photo, result.name) ?? null);
    $('#main').source = null;
  }
  render();
});

document.addEventListener('focusout', () =>
  setTimeout(() => {
    renderMain();
    showStreaks();
  }),
);

document.addEventListener('keydown', (event) => {
  if (event.target.matches('input:not([type=range]),textarea,select')) return;
  if (event.ctrlKey || event.metaKey || event.altKey) return;
  const { handle } = event.target.dataset;
  const direction = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
  if (handle && direction) {
    event.preventDefault();
    return moveStreak(Number(handle), view.dialog.streaks[handle] + direction);
  }
  let keys = { Escape: 'clear-selection' };
  if (view.dialog) keys = { Escape: 'close-dialog' };
  else if (view.edit) keys = { Escape: 'edit-cancel', Enter: 'edit-save' };
  else if (view.photo) {
    keys = { Escape: 'home', ArrowLeft: ['step', -1], ArrowRight: ['step', 1], i: 'details' };
    if (!view.slot) keys.Delete = view.file ? 'ask-delete-file' : 'ask-delete-photo';
  }
  const [action, value] = [keys[event.key]].flat();
  if (!action || (event.key === 'Enter' && event.target.matches('button'))) return;
  event.preventDefault();
  Promise.resolve(actions[action](value)).then(render);
});

addEventListener('resize', () => {
  drawCanvas();
  placePicture();
});

// --- Start ------------------------------------------------------------------

document.documentElement.lang = language;
document.title = t('title');
document.documentElement.style.setProperty('--zoom', `${zoomLevel()}px`);
setTheme(
  localStorage.getItem('theme') ??
    (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'),
);
setInterval(animateScanner, 100);
connect();
