import { icon } from './icons.js';
import { createImports } from './imports.js';

const ACTIONS = ['auto', 'photo', 'scan', 'note', 'replace', 'none'];

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector) => document.querySelectorAll(selector);

// --- State ------------------------------------------------------------------

const server = {
  settings: null,
  scanner: { phase: 'idle', connected: false },
  folders: [], // that lie in the open one
  photos: [],
  pending: [], // scans that belong to no photo yet
  waiting: [], // photos for them, so that they can be opened as well
  last: [], // photos of the last scan
  noted: null, // the photo that gets the next note
  noted_scan: null, // or the capture of its scan if it has no name yet
  trash: 0, // number of deletions in the folder that can be undone
  tidying: null, // how far deleting raw scans is
};
// The names of folders and photos begin with the folder in which they lie: "Oma/Album 1/foto-0001".
const view = {
  folder: null, // the open one, '' is the first of all and null leaves the choice to the app
  photo: null, // name of the open photo, null shows the overview
  moved: null, // a note that will be opened at its new photo
  order: [], // the names that the arrows follow, as they were when the first photo was opened
  file: null, // open scan or note, null shows the master
  slot: null, // free place for a new scan ('scan') or note ('note') that is chosen
  details: false,
  glass: false, // the glass is shown in the main area
  menu: null, // the open one, that of the folder, 'sort' or 'filters'
  trash: null, // what was deleted in the folder, while it is shown
  edit: null,
  asked: null, // the photo and the scan in which the app looks for several photos
  selection: new Set(),
  anchor: null, // the photo that was chosen last, a range begins there
  review: null, // the raw scans of the selected photos will be deleted
  kind: 'photo',
  told: null, // what is open as the server knows it
  dialog: null,
  wrong: {}, // what was typed into fields and refused, with the reasons, by their names
  picker: null, // the open calendar for the date
  search: '',
  missing: new Set(), // only photos that lack all of this, see ``LACKS``
  check: false, // only photos that have something to check
  top: 0, // how far the overview is scrolled
  isByKey: false, // the photo was opened with the keyboard
  seen: null, // the photo that was open last, the overview goes on there
};
let loaded = false; // the photos of the folder have arrived
let isSlow = false; // the drive has not answered for some seconds, a NAS may be waking up
const SLOW = 3000; // ms

/** Say that the drive does not answer, unless the function that this returns is called in time. */
function waitForDrive() {
  const timer = setTimeout(() => {
    isSlow = true;
    render();
  }, SLOW);
  return () => {
    clearTimeout(timer);
    isSlow = false;
  };
}
let stopWaiting = () => {}; // for the photos of a folder

/** A name in a sentence, a new line must not begin after its hyphen. */
const whole = (name) => name.replaceAll('-', '\u2011');
const titleOf = (name) => name.split('/').at(-1);
const inside = (folder, title) => (folder ? `${folder}/${title}` : title);
/** New scans go to the open folder. With an old address or in several windows it may be another. */
const isDestination = () => server.scanner.destination === view.folder;
/** What tells the app which photos were meant, even if others have their names meanwhile. */
const asShown = (names) => {
  const photos = server.photos.filter(({ name }) => names.includes(name));
  return Object.fromEntries(photos.map(({ name, version }) => [name, version]));
};
const allPhotos = () => [...server.photos, ...server.waiting];
const findPhoto = (name) => server.photos.find((photo) => photo.name === name);
const currentPhoto = () => allPhotos().find((photo) => photo.name === view.photo);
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
  new Date(text.replace(' ', 'T')).toLocaleString(locale, {
    dateStyle: 'medium',
    timeStyle: 'short',
  });
const megabytes = (bytes) =>
  bytes < 1e5
    ? `${number(Math.ceil(bytes / 1e3))} kB`
    : bytes < 1e9
    ? `${number(bytes / 1e6, bytes < 1e7 ? 1 : 0)} MB`
    : `${number(bytes / 1e9, bytes < 1e10 ? 1 : 0)} GB`;
const duration = (seconds) =>
  seconds < 100
    ? t('seconds', { n: seconds })
    : t('minutes', { n: number(seconds / 60, seconds < 600 ? 1 : 0) });

// --- What is under way ------------------------------------------------------

const LATE = 300; // ms, what takes no longer is not shown, so nothing flashes up
const isLate = (begun) => performance.now() - begun >= LATE;

/** Everything that was begun here and is not over yet, the last one comes last. */
const tasks = new Set();
/** Counts the requests that change something, and up to which one the photos are shown. */
const count = { asked: 0, shown: 0 };

/**
 * What the actions do, for a while longer than the others. ``names`` are the photos that show it,
 * otherwise the button does. ``isLasting`` tells that it is only over once the masters are ready,
 * and nobody waits for it any more if its editor ``edit`` was closed. What was ``saved`` in an editor
 * only shows on the photos, as the editor is closed at once and another one can be opened.
 */
const shownPhotos = () => Object.keys(view.dialog.photos);
const WORK = {
  'edit-automatic': () => ({ text: 'detecting_crop', edit: view.edit }),
  'freshen-automatic': () => ({ edit: view.edit }),
  'edit-save': () => ({ names: [view.photo], text: 'master_busy', isLasting: true, saved: view.edit }),
  'freshen-save': () => ({ names: view.edit.names, text: 'master_busy', isLasting: true, saved: view.edit }),
  'detect-crops': () => ({ names: [...view.selection], text: 'detecting_crop', isLasting: true }),
  separate: () => ({ names: [view.photo], text: 'searching', isLasting: true }),
  'line-save': () => ({ names: [view.photo], text: 'separating', isLasting: true, saved: view.edit }),
  split: () => ({ names: [view.photo], text: 'saving' }),
  merge: () => ({ names: shownPhotos(), text: 'combining' }),
  move: () => ({ names: shownPhotos(), text: 'moving' }),
  'move-note': () => ({ names: [view.dialog.photo], text: 'moving' }),
  'delete-photos': () => ({ names: shownPhotos(), text: 'deleting' }),
  'delete-raws': () => ({ names: shownPhotos(), text: 'deleting_raws', isLasting: true }),
  'delete-folder': () => ({ text: 'deleting' }),
  erase: () => ({ text: 'deleting' }),
  restore: () => ({ text: 'restoring' }),
  undo: () => ({ text: 'undoing' }),
};
/** They show the new state at once, so another click counts. */
const REPEATED = ['toggle', 'toggle-sound', 'freshen-step'];
const downloads = new Map(); // how far they are, and what ends them, by their marks

let current = null; // what the requests that begin right now belong to
/** Begin something under the name that its button or field has. */
function named(name, begin) {
  current = name;
  try {
    return begin();
  } finally {
    current = null;
  }
}
/** That button only says "Save". The editors tell their names themselves, see ``saveEdit``. */
const nameOf = (action, button) =>
  action === 'describe'
    ? t('describe')
    : (button?.ariaLabel ?? button?.textContent.trim().replace(/\s+/g, ' '));

/** Actions that did not reach the app. They are told once the connection is there again. */
const lost = new Set();
/** It is seen anyway whether another place has opened. */
const PLACES = ['folder', 'browse', 'picker'];

function noteLost(name) {
  if (!name) return;
  lost.add(name);
  setTimeout(tellLost, 3000); // if only this request was lost, nothing connects again
}

function tellLost() {
  if (!lost.size || !connection.isOpen) return;
  const names = [...lost].map((name) => t('quoted', { name })).join(', ');
  lost.clear();
  showMessage(t('lost', { names }), { isError: true });
}

const isSame = (action, value) => (task) => task.action === action && task.value === value;
const taskOf = (name) => [...tasks].findLast(({ open }) => open.includes(name));

/** Do what a button says, and show it there or on the photos until it is over. */
async function run(action, value, event) {
  const isBegun = [...tasks].filter(isSame(action, value)).some((task) => buttonOf(task));
  if (!REPEATED.includes(action) && isBegun) return;
  const { photo, dialog } = view;
  const task = { action, value, photo, dialog, names: [], begun: performance.now(), seen: new Set() };
  Object.assign(task, WORK[action]?.());
  task.open = task.names; // those that are not ready yet
  const button = event?.target.closest('[data-action]') ?? buttonOf(task);
  const name = PLACES.includes(action) ? null : nameOf(action, button);
  const answer = named(name, () => actions[action](value, event));
  if (!(answer instanceof Promise)) return render();
  tasks.add(task);
  render();
  try {
    task.hasWorked = (await answer) !== undefined;
  } finally {
    task.isAnswered = true;
    task.asked = count.asked;
    endTasks();
    render();
  }
}

/** A task is over when the photos show what it has done, or as soon as it was refused. */
function endTasks() {
  const busy = new Set(server.photos.filter((photo) => photo.busy).map(({ name }) => name));
  for (const task of tasks) {
    for (const name of task.names) if (busy.has(name)) task.seen.add(name);
    const isAhead = count.shown < task.asked || (view.trash && view.isLoadingTrash);
    const isShown = task.isAnswered && !isAhead;
    const isReady = (name) => (isShown || task.seen.has(name)) && !busy.has(name);
    task.open = task.isLasting ? task.names.filter((name) => !isReady(name)) : task.names;
    const isOver = isShown && !(task.isLasting && task.open.length);
    if (!task.isAnswered || (task.hasWorked && !isOver)) continue;
    tasks.delete(task);
    if (task.saved && task.hasWorked) forgetSaved(task.saved);
    // For screen readers, why something was refused is in a message.
    if (isLate(task.begun)) fill($('#spoken'), task.hasWorked && task.text ? t('done') : '');
  }
}

/** The app may have started again and counts from the beginning. */
function startCounting() {
  Object.assign(count, { asked: 0, shown: 0 });
  for (const { end } of downloads.values()) {
    noteLost(t('download'));
    end();
  }
  for (const task of tasks) if (task.isAnswered) task.asked = 0;
}

let lateRender = null;
/** Many things may begin together, and they are shown together as well. */
function renderLate() {
  lateRender ??= setTimeout(() => {
    lateRender = null;
    render();
  }, LATE);
}

const since = new Map(); // when something began that is shown with ``lasts``
/** Whether something goes on for long enough to be shown. */
function lasts(key, isOn) {
  if (!isOn) return since.delete(key) && false;
  if (!since.has(key)) since.set(key, performance.now());
  const isShown = isLate(since.get(key));
  if (!isShown) renderLate();
  return isShown;
}

/** How far the work on several photos is, and everything that nothing else on the page shows. */
function progressTexts() {
  const texts = [];
  const { tidying } = server;
  if (tidying?.folder === view.folder) texts.push(t('tidying', tidying));
  const isOpen = ({ name }) => !view.photo || view.photo === name;
  const visible = view.glass || view.trash ? [] : server.photos.filter(isOpen);
  for (const task of tasks) {
    const { names, open, text, isLasting, isAnswered, begun } = task;
    if (!isLate(begun)) continue;
    const { length: total } = names;
    if (text === 'deleting_raws' && (tidying || isAnswered)) continue; // the app counts them
    if (isLasting && total > 1)
      texts.push(t('progress', { text: t(text), done: total - open.length, total }));
    else if (buttonOf(task) || visible.some(({ name }) => names.includes(name))) task.hidden = null;
    else if (!isAnswered) {
      task.hidden ??= text ? begun : performance.now(); // its dialog may close just before the end
      if (isLate(task.hidden)) texts.push(t(text ?? 'working'));
      else renderLate();
    }
  }
  const { progress } = imports;
  if (progress && isLate(progress.begun))
    texts.push(progress.total > 1 ? t('progress', { text: t('importing'), ...progress }) : t('importing'));
  else if (progress) renderLate();
  for (const { done, total, begun } of downloads.values())
    if (total > 1 && isLate(begun))
      texts.push(t('progress', { text: t('preparing_download'), done, total }));
  if (unsaved.length && !$('[data-saved]') && lasts('unsaved', true)) texts.push(t('saving'));
  if (!unsaved.length) since.delete('unsaved');
  return texts;
}

/** The button that shows it. The same one for another photo or in another dialog is free. */
const buttonOf = ({ action, value, photo, dialog, names, saved }) => {
  if (saved) return undefined;
  const which = value === undefined ? '' : `[data-value="${CSS.escape(value)}"]`;
  const isHere = (one) => {
    if ($('#dialog').contains(one)) return dialog === view.dialog;
    return $('#main').contains(one) ? photo === view.photo : !names.length;
  };
  const buttons = [...$$(`[data-action="${action}"]${which}`)];
  return buttons.find((one) => one.checkVisibility() && isHere(one));
};

/** Comes after everything that replaces parts of the page. */
function showTasks() {
  for (const task of tasks) if (task.edit && task.edit !== view.edit) tasks.delete(task);
  if ([...tasks].some(({ begun }) => !isLate(begun))) renderLate();
  const buttons = new Map([...tasks].map((task) => [buttonOf(task), task]));
  for (const button of $$('[data-task]')) {
    if (buttons.has(button)) continue;
    for (const name of ['data-task', 'aria-busy', 'aria-disabled']) button.removeAttribute(name);
  }
  for (const [button, { action, begun }] of buttons) {
    if (!button || REPEATED.includes(action)) continue;
    const state = isLate(begun) ? 'late' : 'begun';
    if (button.dataset.task === state) continue;
    button.dataset.task = state;
    button.ariaBusy = button.ariaDisabled = 'true';
  }
  const over = $('[data-over]'); // the picture in an editor
  if (over) {
    const { edit } = view;
    const isDetecting = [...tasks].some(({ action, begun }) => action === 'edit-automatic' && isLate(begun));
    const text = isDetecting ? 'detecting_crop' : edit?.waits && isLate(edit.waits) ? 'busy' : null;
    fill(over, text ? busyBox(t(text)) : '');
  }
  for (const button of $$('[data-action=edit-again]')) {
    button.disabled = Boolean(view.edit); // what is set there would be lost
    button.title = view.edit ? t('finish_first') : '';
  }
  showSaving();
  const texts = progressTexts();
  let place = $('#progress');
  if (texts.length && !place) {
    place = document.createElement('section');
    Object.assign(place, { id: 'progress', ariaLive: 'off' });
    $('#snackbar').prepend(place);
  }
  if (!texts.length) place?.remove();
  else fill(place, texts.map((text) => `<div>${circle}<span>${escape(text)}</span></div>`).join(''));
  const spoken = [...tasks].findLast(({ text, begun }) => text && isLate(begun));
  if (spoken) fill($('#spoken'), t(spoken.text));
  keepStep();
}

function fill(place, html) {
  if (place.filled === html) return;
  place.filled = place.innerHTML = html;
}

/** What moves without an end goes on in the same place when its element was replaced. */
function keepStep() {
  if (!$('.endless, .busy, .circle, [data-task=late]')) return;
  for (const animation of document.getAnimations())
    if (['busy', 'turning', 'pulse'].includes(animation.animationName)) animation.startTime = 0;
}

let savedAt = null; // when the last text was saved
const SAVED = 3000; // ms, how long this is shown

/** Beside the title of the details, for all of its fields. */
function showSaving() {
  const place = $('[data-saved]');
  if (!place) return;
  const isSaving = unsaved.length > 0;
  const isUnsure = unsaved.some(({ reason }) => reason);
  const isSaved = savedAt !== null && performance.now() - savedAt < SAVED;
  let html = '';
  if (lasts('unsaved', isSaving)) html = `${circle}${t(isUnsure ? 'not_yet' : 'saving')}`;
  else if (isSaved && !isSaving) html = `${icon('check')}${t('saved')}`;
  fill(place, html);
}

// --- Server -----------------------------------------------------------------

let key = ''; // shows the app that a request comes from its own page

/** The connection to the app. What waits for it goes on as soon as it is there again. */
const connection = { isOpen: false, waiting: [] };
const whenConnected = () =>
  connection.isOpen ? Promise.resolve() : new Promise((go) => connection.waiting.push(go));

function setConnected(isOpen) {
  connection.isOpen = isOpen;
  if (isOpen) {
    $('#offline')?.remove();
    for (const go of connection.waiting.splice(0)) go();
    tellLost();
  } else if (!$('#offline')) showOffline();
  render();
}

const UNREACHED = [403, 502, 503, 504]; // it has started again with another key, or a proxy answers

/** Returns nothing if the server refuses, ``onError`` gets the reason instead of a message. */
async function api(method, path, body, onError = (text) => showMessage(text, { isError: true })) {
  const name = current;
  const response = await fetch(`api/${path}`, {
    method,
    headers: { 'Scanner-Key': key, ...(body && { 'Content-Type': 'application/json' }) },
    body: body ? JSON.stringify(body) : undefined,
  }).catch(() => null);
  if (!response || UNREACHED.includes(response.status)) {
    noteLost(name); // until then a message tells that there is no connection
    return undefined;
  }
  if (response.ok) {
    count.asked = Math.max(count.asked, Number(response.headers.get('Photos-Asked')));
    return response.status === 200 ? response.json() : null;
  }
  const isFault = response.status >= 500;
  const error =
    response.status === 409 ? await response.json() : { key: isFault ? 'job_failed' : 'invalid' };
  onError(messageText(error), error.key);
  return undefined;
}

/** Names are shown as short as possible, only those from other folders have their folder. */
function messageText({ key, params = {} }) {
  const shown = Object.entries(params).map(([name, value]) => {
    if (name === 'date') return [name, value && dateText(value)];
    if (name === 'folder') return [name, folderName(value)];
    const isHere = (value) => view.folder && String(value).startsWith(`${view.folder}/`);
    const names = [value].flat().map((value) => (isHere(value) ? titleOf(value) : value));
    return [name, names.join(', ')];
  });
  return t(`message_${key}`, Object.fromEntries(shown));
}

const photoPath = (name) => `photos/${encodeURIComponent(name)}`;
/** One change after the other, so that an older one never wins. */
let saving = Promise.resolve();
const unsaved = []; // changes that the app does not have yet
const savePhoto = (name, change, onError, seen = isWaiting(name) ? '' : partsIn(name)) => {
  const entry = { name, change, seen };
  if (isWaiting(name)) {
    entry.was = firstTexts.get(name) ?? textsOf(server.waiting.find((photo) => photo.name === name));
    firstTexts.set(name, { ...entry.was, ...change });
  }
  unsaved.push(entry);
  const known = entered.get(nameNow(name)) ?? { open: 0 };
  Object.assign(known, { open: known.open + 1, seen });
  for (const key of ['note', 'tags']) if (key in change) known[key] = change[key];
  if (namedPhotos.has(name) && 'note' in change) {
    const photo = server.photos.find((other) => other.name === nameNow(name));
    known.note = joinNotes(photo?.note ?? '', change.note, entry.was.note);
  }
  entered.set(nameNow(name), known);
  showEntered();
  showTasks();
  saving = saving.catch(() => {}).then(() => sendChange(entry, onError));
  return saving
    .then((saved) => {
      if (saved !== undefined) {
        savedAt = performance.now();
        setTimeout(showSaving, SAVED + 50);
        return saved;
      }
      const texts = firstTexts.get(name);
      for (const key of Object.keys(change)) {
        if (known[key] === change[key]) delete known[key];
        if (entry.was && texts[key] === change[key]) texts[key] = entry.was[key]; // it was refused
      }
    })
    .finally(() => {
      known.open -= 1;
      unsaved.splice(unsaved.indexOf(entry), 1);
      showTasks();
      if (turns.size) sendTurns();
    });
};

/**
 * Which photo somebody means in its details, and the parts that it had when they were drawn. What
 * was typed before the photo had its name is not all that this photo has.
 */
function photoIn(details) {
  const { of: shown, seen } = details?.dataset ?? {};
  return { photo: isWaiting(shown) ? shown : view.photo, seen };
}

/**
 * Notes and tags by the names of their photos, as long as the app does not have all of them. What it
 * tells meanwhile may be older, and the next tag must not be added to that.
 */
const entered = new Map();
function showEntered() {
  for (const [name, { open, seen = '', ...change }] of entered) {
    const photo = allPhotos().find((other) => other.name === name);
    if (seen !== partsIn(name)) entered.delete(name); // only the app knows what becomes of both
    else if (photo) Object.assign(photo, change);
  }
}

/** The parts of separated scans whose texts a photo has got. Others may come while somebody types. */
const partsIn = (name) =>
  Object.keys(server.returned ?? {}).filter((part) => server.returned[part] === name).join(' ');

/**
 * Photos that get another name, by the one until now. Whatever is not sent yet belongs to the same
 * photo, so it waits for the answer. ``isOpen`` is false if nobody knows whether it has worked.
 */
const renames = new Map();
const RENAME_TRIES = 20; // until the photos tell whether it has worked

/** The new names are often there before the answer. */
function followRenames(photos) {
  for (const [from, { to, version, isOpen }] of renames) {
    const photo = photos.find(({ name }) => name === to);
    const isGone = !photos.some(({ name }) => name === from);
    if (photo && isGone && (isOpen || photo.version === version)) followRename(from, to);
  }
}

/** Everything here that has the old name of a photo gets the new one. */
function followRename(from, to) {
  renames.delete(from);
  if (from === to) return;
  imports.rename({ photo: (name) => (name === from ? to : name) });
  const followFile = (file) =>
    file && !file.startsWith('.') ? titleOf(to) + file.slice(titleOf(from).length) : file;
  for (const entry of unsaved) if (entry.name === from) entry.name = to;
  for (const [first, name] of namedPhotos) if (name === from) namedPhotos.set(first, to);
  if (entered.has(from)) entered.set(to, entered.get(from));
  entered.delete(from);
  for (const [key, entry] of [...turns]) {
    if (entry.name !== from) continue;
    turns.delete(key);
    Object.assign(entry, { name: to, file: followFile(entry.file) });
    turns.set(turnKey(to, entry.file), entry);
  }
  const photo = server.photos.find(({ name }) => name === from);
  if (photo) {
    Object.assign(photo, { name: to, sidecar: followFile(photo.sidecar) });
    for (const entry of [photo.master, ...photo.scans, ...photo.notes])
      if (entry) entry.file = followFile(entry.file);
  }
  if (view.photo === from) Object.assign(view, { photo: to, file: followFile(view.file) });
  if (view.seen === from) view.seen = to;
  view.order = view.order.map((name) => (name === from ? to : name));
  if (view.anchor === from) view.anchor = to;
  if (view.selection.delete(from)) view.selection.add(to);
  for (const entry of new Set([...saves.values(), ...offers.values()])) followSaved(entry, from, to);
  if (saves.has(from)) saves.set(to, saves.get(from));
  saves.delete(from);
  for (const task of tasks) {
    if (task.photo === from) task.photo = to;
    for (const key of ['names', 'open'])
      task[key] = task[key].map((name) => (name === from ? to : name));
    if (task.seen.has(from)) task.seen.add(to);
  }
  if (view.edit?.names) view.edit.names = view.edit.names.map((name) => (name === from ? to : name));
}

/**
 * Photos of scans that are still being processed. They are open under the capture of the scan, and
 * what is sent for them goes to that as well, because it may turn out to be another scan of a photo
 * that has texts already.
 */
const nameOfWaiting = ({ capture }) => inside(view.folder, `.${capture}`);
const isWaiting = (name) => titleOf(name ?? '').startsWith('.');
const captureOf = (name) => titleOf(name).slice(1);
const namedPhotos = new Map(); // those that have a name since, by the ones that they had here
const nameNow = (name) => namedPhotos.get(name) ?? name;
const firstTexts = new Map(); // what was entered for them, as the app has it
const textsOf = ({ note, taken, tags } = {}) => ({ note, taken, tags });

const sendWaiting = ({ name, change, was }, onError) => {
  const folder = name.split('/').slice(0, -1).join('/');
  return api('PATCH', `pending/${captureOf(name)}`, { ...change, was, folder }, onError);
};

/** The app does the same: the new note takes the place of the one that was entered here before. */
function joinNotes(known, note, was = '') {
  const endsWith = (text) => text && `\n${known}`.endsWith(`\n${text}`);
  if (endsWith(note)) return known;
  const kept = endsWith(was) ? known.slice(0, -was.length).replace(/\n$/, '') : known;
  return [kept, note].filter(Boolean).join('\n');
}

/** Scans that follow another one belong to the same photo. */
const isFirst = ({ after, photo }, _, pending) =>
  !photo && !pending.some(({ scan }) => scan === after);

const waitingFile = ({ scan, capture, size_mm: size, scanned }, n) => ({
  ...{ file: `.${capture}`, pending: scan, version: scan, capture, number: n + 1 },
  ...{ size_mm: size, scanned, saving: true },
});

/** Notes that were scanned before their photo had a name stay with it until they have a file. */
function addWaiting({ photos, pending }) {
  for (const entry of pending) {
    const photo = photos.find(({ name }) => name === entry.photo);
    const files = entry.kind === 'note' ? photo?.notes : photo?.scans;
    if (files && !files.some(({ capture }) => capture === entry.capture))
      files.push(waitingFile(entry, files.at(-1)?.number ?? 0));
  }
}

function waitingPhotos(pending) {
  return pending.filter(isFirst).map((first) => {
    const others = pending.filter(({ after }) => after === first.scan);
    const { note = '', taken = '', tags = [] } = first.texts;
    return {
      ...{ name: nameOfWaiting(first), isWaiting: true, busy: true, waits: first.waits },
      ...{ separating: first.separating, queued: first.queued },
      ...{ note, taken, tags, scanned: first.scanned, check: [], suggested: [], master: null },
      scans: [first, ...others.filter(({ kind }) => kind !== 'note')].map(waitingFile),
      notes: others.filter(({ kind }) => kind === 'note').map(waitingFile),
    };
  });
}

/**
 * Everything here that belongs to a scan goes to its photo as soon as this has a name. Or to the
 * photo that it was cut from, if that was not possible.
 */
function followWaiting({ photos, pending, returned }) {
  let isOpen = false;
  for (const { name: from, scans: [{ capture }] } of server.waiting) {
    if (pending.some((entry) => entry.capture === capture)) continue;
    const photo = photos.find(
      ({ name, scans }) =>
        name === returned[capture] || scans.some((scan) => scan.capture === capture),
    );
    if (!photo) continue;
    const { name: to } = photo;
    namedPhotos.set(from, to);
    const { open, ...change } = entered.get(from) ?? {};
    if (open) {
      const isFirstNote = (entry) => entry.name === from && 'note' in entry.change;
      if ('note' in change)
        change.note = joinNotes(photo.note, change.note, unsaved.find(isFirstNote)?.was.note);
      if (change.tags) change.tags = [...new Set([...photo.tags, ...change.tags])];
      entered.set(to, { open, ...change });
    }
    entered.delete(from);
    if (view.seen === from) view.seen = to;
    if (view.order.includes(from)) {
      const others = view.order.filter((name) => name !== to);
      view.order = others.map((name) => (name === from ? to : name));
    }
    if (view.photo !== from) continue;
    isOpen = true;
    const fileOf = (capture) =>
      [...photo.scans, ...photo.notes].find((entry) => entry.capture === capture)?.file ?? null;
    // Another scan of a known photo is shown itself, a new photo has nothing else yet.
    const isNew = !photo.master && photo.scans.length === 1;
    const file = view.file ? fileOf(view.file.slice(1)) : isNew || view.slot ? null : fileOf(capture);
    Object.assign(view, { photo: to, file });
    if (zoom.photo === from) zoom.photo = to;
  }
  return isOpen;
}

const DRIVE_TROUBLE = ['drive_full', 'not_changed', 'unsettled'];

/** Nothing that was typed gets lost while the app or the drive cannot be reached. */
async function sendChange(entry, onError) {
  const { change } = entry;
  if (change.name) {
    // A turn that is on its way must not come after the new name.
    while ([...turns.values()].some((one) => one.name === entry.name && one.isSending))
      await new Promise((go) => setTimeout(go, 50));
  }
  let tries = 0;
  for (;;) {
    await whenConnected();
    const { name } = entry; // it may have got another one
    if (change.name && !renames.get(name)?.isOpen) {
      const { version } = server.photos.find((photo) => photo.name === name) ?? {};
      const to = inside(name.split('/').slice(0, -1).join('/'), change.name);
      renames.set(name, { to, version, isOpen: true });
    }
    let isRefused = false;
    let pause = 500; // that the connection is lost is noticed a moment later
    const refused = (reason, key) => {
      // The photos tell soon whether it has got its new name, although no answer has come.
      const isUnsure = renames.has(name) && (!change.name || entry.isRepeated);
      if (key === 'unknown_photo' && isUnsure && (tries += 1) < RENAME_TRIES) return;
      if (DRIVE_TROUBLE.includes(key) && !change.name) {
        if (!entry.reason) showMessage(reason, { isError: true });
        entry.reason = `${t('not_yet')} ${reason}`;
        if (view.photo === nameNow(entry.name) && 'taken' in change)
          refuse('taken', change.taken)(entry.reason);
        pause = 5000;
        return render();
      }
      isRefused = true;
      if (key === 'unsettled' && renames.has(name)) renames.get(name).isOpen = false;
      else renames.delete(name); // it has its old name
      if (onError) onError(reason, nameNow(entry.name));
      else showMessage(reason, { isError: true });
    };
    const saved = isWaiting(name)
      ? await sendWaiting(entry, refused)
      : await api('PATCH', photoPath(name), { ...change, seen: entry.seen }, refused);
    if (saved && change.name) followRename(name, saved.name);
    else if (saved) renames.delete(name); // it still has this name
    if (saved !== undefined || isRefused) {
      if (entry.reason && view.photo === nameNow(entry.name) && !isRefused) delete view.wrong.taken;
      return saved;
    }
    entry.isRepeated = true;
    await new Promise((go) => setTimeout(go, pause));
  }
}
addEventListener('beforeunload', (event) => {
  if (unsaved.length || notSent.length || imports.isSending || imports.left.length) event.preventDefault();
});
const filePath = (file) => `files/${encodeURIComponent(inside(view.folder, file))}`;
/** The file of a camera is never turned, only its picture. */
const imageUrl = (entry, size) => {
  if (entry.pending) return `api/pending/${entry.pending}/preview.jpg?size=${size}`;
  if (entry.draft)
    return `api/drafts/${entry.draft.key}.jpg?${new URLSearchParams({ photo: entry.photo, size })}`;
  return `api/${filePath(entry.file)}/preview.jpg?size=${size}&v=${entry.version}${entry.imported && entry.turn ? `&turn=${entry.turn}` : ''}`;
};
/** A picture whose preview may have to be made first, until then the progress bar is shown. */
const previewImage = (entry, attributes = '') =>
  `<img alt="" data-preview="${escape(inside(view.folder, entry.file))}" src="${imageUrl(entry, 400)}" ${attributes} />
    ${busyBox('', 'waiting')}`;
const fullUrl = (entry) =>
  entry.pending || entry.draft
    ? imageUrl(entry, 2000)
    : `api/${filePath(entry.file)}/full.jpg?v=${entry.version}`;

function openSocket(path, values) {
  const protocol = location.protocol === 'https:' ? 'wss' : 'ws';
  const query = new URLSearchParams({ ...values, key });
  return new WebSocket(`${protocol}://${location.host}/api/${path}?${query}`);
}

let page; // tells which files this page was made from
let isOutdated = false; // the app was updated and has other ones

/** Load the new page, but nothing that somebody has begun gets lost. */
function followUpdate() {
  const isEntering = document.activeElement.matches('input:not([type=range]),textarea');
  const isWaiting =
    [unsaved, notSent, Object.keys(view.wrong)].some(({ length }) => length) ||
    turns.size ||
    offers.size ||
    imports.progress;
  const isReading = $('#snackbar [data-kind=error]');
  if (!isOutdated || isEntering || isWaiting || isReading) return;
  if (view.dialog || view.edit || view.picker) return;
  isOutdated = false;
  location.reload();
}

let socket;
async function connect() {
  const answer = await fetch('api/key').catch(() => null);
  if (answer?.ok) {
    const known = await answer.json();
    ({ key } = known); // a new one whenever the app starts
    startCounting();
    page ??= known.page;
    isOutdated = known.page !== page;
  }
  const { folder } = view;
  socket = openSocket('events', folder === null ? {} : { folder });
  socket.onopen = () => {
    view.told = null;
    setConnected(true);
    tellOpen();
  };
  socket.onmessage = ({ data }) => receive(JSON.parse(data));
  socket.onclose = () => {
    startCounting();
    setConnected(false);
    setTimeout(connect, 2000);
  };
}

/** What the scanner tells without the progress of a scan. */
const steady = ({ live, done, reading, outlines, ...others }) => JSON.stringify(others);

function receive({ type, ...data }) {
  if (type === 'message') {
    if (data.key === 'only_one_photo' && openLine(data.params)) return;
    if (data.photo) return masterFailed(data.photo, messageText(data));
    showMessage(messageText(data), { undo: data.undo });
  } else if (type === 'settings') {
    server.settings = { label: server.settings?.label, ...data };
    const ratio = `${Math.round(glass().width)} / ${Math.round(glass().height)}`;
    document.documentElement.style.setProperty('--glass', ratio);
    render();
  } else if (type === 'scanner') {
    const { phase } = server.scanner;
    const before = steady(server.scanner);
    if (isRunning() && data.phase === 'returning') {
      if (data.failed) playTone('failed');
      // The next print must not become a note of the photo before.
      const isSaved = data.kind === 'note' && !data.failed && !data.stopped;
      if (isSaved && view.slot !== 'note') view.kind = 'photo';
    }
    if (phase === 'returning' && data.phase === 'idle' && data.ready) playTone('ready');
    if (isRunning() && data.stuck && !server.scanner.stuck) playTone('failed');
    server.scanner = data;
    imports.follow();
    showProgress();
    showLive();
    if (before === steady(data)) return; // it comes several times a second
    if (data.phase === 'searching' && phase !== 'searching') arrival.isWanted = true;
    followSetup();
    renderSide();
    renderMain();
    renderDialog();
    showTasks();
  } else if (type === 'folder') {
    followFolder(data);
  } else if (type === 'tidying') {
    server.tidying = data.done < data.total ? data : null;
    render();
  } else if (type === 'download') {
    const download = downloads.get(data.mark);
    if (!download) return; // of another window
    download.done = data.done;
    if (data.has_failed) showMessage(t('download_failed'), { isError: true });
    if (data.has_ended) download.end();
    showTasks();
  } else if (type === 'preview') {
    const selector = `img[data-preview="${CSS.escape(data.file)}"]`;
    for (const image of new Set([...$$(selector), ...grid.querySelectorAll(selector)])) {
      if (image.classList.contains('missing')) image.src = image.src; // asks again
      else if (!image.naturalWidth) image.dataset.isReady = true; // the refusal is on the way
      delete image.dataset.isLoading;
    }
    sharpen();
    followPictures();
  } else if (type === 'photos') {
    view.folder ??= data.folder;
    if (data.folder !== view.folder) return; // it was left meanwhile
    if (data.nearest !== data.folder) return leaveGoneFolder(data.nearest);
    followRenames(data.photos);
    addWaiting(data);
    const isNamed = followWaiting(data);
    const before = currentPhoto();
    const known = new Set(allPhotos().map(({ name }) => name));
    const hadPending = server.pending.length > 0;
    sortFolders(data.folders);
    Object.assign(server, data, { waiting: waitingPhotos(data.pending) });
    server.photos = inOrder(server.photos);
    count.shown = data.asked ?? 0;
    showEntered();
    for (const [name, { open }] of entered) if (!open) entered.delete(name);
    if (loaded && server.photos.some((photo) => !known.has(photo.name) && !isFound(photo)))
      clearSearch();
    if (view.photo) addToOrder(known);
    followWaitingFile();
    if (before && !isNamed) showNewFile(before);
    searchChanged();
    followPictures();
    followTurns();
    for (const go of whenLoaded.splice(0)) setTimeout(go);
    if (!loaded) followAddress();
    else noteArrival(known, hadPending);
    loaded = true;
    stopWaiting();
    if (view.trash) loadTrash();
    openMovedNote();
    endTasks();
    render();
    if (view.edit?.hasFailed) {
      view.edit.wanted = null; // it was being calculated
      followSliders();
    }
  }
}

/** The open scan or note has got its file. */
function followWaitingFile() {
  const photo = currentPhoto();
  if (!photo || !view.file?.startsWith('.') || findFile(photo, view.file)) return;
  const files = [...photo.scans, ...photo.notes];
  view.file = files.find(({ capture }) => `.${capture}` === view.file)?.file ?? null;
}

/** Show a scan or note that was added to the open photo. */
function showNewFile(before) {
  const photo = currentPhoto();
  if (!photo || view.edit) return;
  const idOf = ({ capture, file }) => capture ?? file;
  const known = [...before.scans, ...before.notes].map(idOf);
  const added = [...photo.scans, ...photo.notes].find((entry) => !known.includes(idOf(entry)));
  if (!added) return;
  if (view.slot === 'note') view.kind = 'photo';
  Object.assign(view, { file: added.file, slot: null });
}

// --- Building blocks --------------------------------------------------------

/** For everything that cannot be used right now, it says why when you point at it. */
const lockedBy = (reason) => (reason ? `disabled title="${escape(reason)}"` : '');

const iconButton = (action, name, label, attributes = '', reason = '') =>
  `<button class="icon-button" data-action="${action}" ${lockedBy(reason) || `title="${label}"`}
    aria-label="${label}" ${attributes}>${icon(name)}</button>`;

const button = (action, label, style, { iconName, attributes = '', reason = '' } = {}) =>
  `<button class="button ${style}" data-action="${action}" ${lockedBy(reason)} ${attributes}>
    ${iconName ? icon(iconName) : ''}${label}</button>`;

const select = (name, label, options, value, disabled = '', title = '') =>
  `<label class="field" title="${title}"><span>${label}</span><select name="${name}" ${disabled}>${options
    .map(([key, text]) => `<option value="${key}" ${key == value ? 'selected' : ''}>${text}</option>`)
    .join('')}</select>${icon('dropDown')}</label>`;

/** Stays in its place when there is nothing to choose, and says why when you point at it. */
function scannerSelect(name, label, options, value, reason) {
  if (options.length > 1) return select(name, label, options, value);
  if (options.length) return select(name, label, options, value, 'disabled', reason);
  return select(name, label, [['', '–']], '', 'disabled', escape(notReady()));
}

/** What was typed stays in the field with the reason why it is refused. */
const refuse = (name, text) => (reason) => (view.wrong[name] = { text, reason });
const CHECKED = ['name', 'taken', 'title', 'address'];
/** Whether a name was entered, otherwise the field says so. */
function hasName(field, text) {
  if (text.trim()) return true;
  refuse(field, text)(t('message_name_missing'));
  return false;
}

/** Also while something is typed into the next field, when nothing else is replaced. */
function showWrong() {
  for (const field of $$(CHECKED.map((name) => `.field input[name=${name}]`).join())) {
    const { reason = '' } = view.wrong[field.name] ?? {};
    const place = field.closest('.field');
    const shown = $('.wrong', place);
    if (shown?.textContent === reason || (!shown && !reason)) continue;
    shown?.remove();
    field.setAttribute('aria-invalid', Boolean(reason));
    if (!reason) continue;
    const text = `<div class="wrong" id="wrong-${field.name}" role="alert">${escape(reason)}</div>`;
    $('label', place).insertAdjacentHTML('afterend', text);
    field.setAttribute('aria-describedby', `wrong-${field.name}`);
  }
}

const input = (name, label, value, reason = '') =>
  `<div class="field"><label><span>${label}</span>
    <input name="${name}" value="${escape(view.wrong[name]?.text ?? value)}"
      maxlength="120" autocomplete="off" ${lockedBy(reason)} /></label></div>`;

const toggle = (name, label, on, action = 'toggle') =>
  `<button class="switch" role="switch" aria-checked="${on}" data-action="${action}"
    data-value="${name}"><span>${label}</span><i></i></button>`;

const circle = '<i class="circle"></i>';
const progressBar = '<div class="progress"><i></i></div>';
const endlessBar = '<div class="progress endless"><i></i></div>';
const scanProgress = `<div class="caption" data-status></div>
  <div class="progress" data-progress hidden><i></i></div>`;

/** While the mouse button is down nothing is replaced, or the click would get lost. */
const press = { until: 0, postponed: false };
addEventListener('pointerdown', () => (press.until = performance.now() + 600), true);
addEventListener('pointerup', () =>
  setTimeout(() => {
    press.until = 0;
    if (press.postponed) render();
  }),
);

function isPressed() {
  if (performance.now() >= press.until) return false;
  if (!press.postponed) setTimeout(render, 650);
  press.postponed = true;
  return true;
}

// Chromium takes the removal of a field for leaving it, and nothing must be saved because of that.
let isReplacing = false;

/** Replace the content only if it changed, so images do not flicker. */
function update(element, html) {
  if (element.source === html || isPressed()) return false;
  press.postponed = false;
  element.source = html;
  const focused = rememberFocus(element);
  const scrolled = [...element.querySelectorAll('[data-scroll]')].map((e) => [
    e.dataset.scroll,
    e.scrollTop,
    e.scrollLeft,
  ]);
  isReplacing = true;
  element.innerHTML = html;
  isReplacing = false;
  $('[data-grid]', element)?.replaceWith(grid);
  for (const [name, top, left] of scrolled) {
    const area = $(`[data-scroll="${CSS.escape(name)}"]`, element);
    if (area) Object.assign(area, { scrollTop: top, scrollLeft: left });
  }
  focused?.(element);
  showTasks();
  return true;
}

/** Returns what brings the focus back after the content was replaced. */
function rememberFocus(element) {
  const active = document.activeElement;
  if (!element.contains(active)) return null;
  const { name, value, selectionStart, selectionEnd, dataset } = active;
  if (active.matches('input,textarea'))
    return (element) => {
      const input = $(`[name="${name}"]`, element);
      if (!input) return;
      const isSaved = input.value === value;
      input.value = value;
      input.focus();
      input.setSelectionRange(selectionStart, selectionEnd);
      // The browser does not know that this was typed, so it would not tell when the field is left.
      const change = new Event('change', { bubbles: true });
      const leave = () => input.value === value && input.dispatchEvent(change);
      if (!isSaved) input.addEventListener('blur', leave, { once: true });
    };
  if (active.matches('select')) return (element) => $(`select[name="${name}"]`, element)?.focus();
  if (!active.matches(':focus-visible')) return null; // the mouse was used
  return (element) =>
    [...element.querySelectorAll(`[data-action="${dataset.action}"]`)]
      .find((other) => other.dataset.value === dataset.value)
      ?.focus();
}

// --- App bar ----------------------------------------------------------------

/** Photos that still have scans which can be kept. */
const selectedWithScans = () =>
  server.photos.filter(({ name, scans }) => scans.length && view.selection.has(name));
const selectedPhotos = () => server.photos.filter(({ name }) => view.selection.has(name));
const pinButton = (action, isKept, reason = '') =>
  iconButton(action, isKept ? 'pinned' : 'pin', t('keep_scans'), `aria-pressed="${isKept}"`, reason);

const doneButton = (action, isDone, attributes = '', reason = '') =>
  iconButton(action, 'doneAll', t('is_done'), `aria-pressed="${isDone}" ${attributes}`, reason);

function renderTop() {
  const zoom = `<div class="zoom" title="${t('zoom')}">${icon('image')}
    <input type="range" id="zoom" min="80" max="400" value="${zoomLevel()}"
      aria-label="${t('zoom')}" />${icon('image')}</div>`;
  const isGone = ({ name, raws }) => raws === 'gone' && view.selection.has(name);
  const lacksRaws = server.photos.some(isGone) ? t('raws_needed') : '';
  // In the same order as for an open photo.
  const selection = `<div class="selection">
    ${iconButton('clear-selection', 'close', t('clear_selection'))}
    <span>${t('selected', { n: view.selection.size })}</span>
    ${view.selection.size < server.photos.filter(isFound).length ? button('select-all', t('select_all'), 'text') : ''}
    <span class="spacer"></span>
    ${iconButton('detect-crops', 'crop', t('detect_crops'), '', lacksRaws)}
    ${iconButton('freshen-selection', 'magic', t('freshen'), '', lacksRaws)}
    ${iconButton('turn-selection', 'turnLeft', t('turn_left'), 'data-value="-90"')}
    ${iconButton('turn-selection', 'turnRight', t('turn_right'), 'data-value="90"')}
    ${doneButton('done-selection', selectedPhotos().every(({ done }) => done), 'aria-keyshortcuts="e"')}
    ${
      selectedWithScans().length
        ? pinButton('keep-selection', selectedWithScans().every((photo) => photo.keep_scans))
        : ''
    }
    ${iconButton('download-selection', 'download', t('download'))}
    ${iconButton('ask-describe', 'editNote', t('describe'))}
    ${iconButton('ask-move', 'move', t('move'))}
    ${view.selection.size > 1 ? iconButton('ask-merge', 'layers', t('merge'), '', lacksRaws) : ''}
    ${iconButton('ask-delete-selection', 'delete', t('delete'))}</div>`;
  update(
    $('#top'),
    `<h1>${t('title')}</h1>
    <span class="spacer"></span>${view.photo || view.edit || view.trash ? '' : searchBar() + zoom}
    ${iconButton('theme', otherTheme(), t(`theme_${otherTheme()}`))}
    ${iconButton('settings', 'settings', t('settings'))}
    ${view.selection.size && !view.photo && !view.edit && !view.review ? selection : ''}`,
  );
  const field = $('#search');
  if (field && field !== document.activeElement) field.value = view.search;
}

const searchBar = () =>
  `<label class="search">${icon('search')}
    <input id="search" name="search" aria-label="${t('search')}"
      placeholder="${view.folder === null ? ' ' : escape(t('search_in', { folder: folderName(view.folder) }))}"
      autocomplete="off" />
    ${iconButton('clear-search', 'close', t('clear_search'))}</label>
  ${roomForFilters.matches ? `<div class="filters">${filters().map(filterChip).join('')}</div>` : filterMenu()}`;

/** With less room the filters are in a menu. */
const roomForFilters = matchMedia('(min-width: 1240px)');
roomForFilters.addEventListener('change', () => {
  view.menu = null;
  render();
});

function filters() {
  const lacking = Object.keys(LACKS).map((what) => ({
    attributes: `data-action="toggle-missing" data-value="${what}"`,
    isOn: view.missing.has(what),
    text: t(`without_${what}`),
  }));
  const n = server.photos.filter(hasToCheck).length;
  const toCheck = {
    attributes: `data-action="toggle-check" ${lockedBy(n || view.check ? '' : t('all_checked'))}`,
    isOn: view.check,
    text: n ? t('to_check', { n }) : t('nothing_to_check'),
    isHidden: view.review && !view.check, // the choice of raw scans has its own one
    style: 'to-check-filter',
  };
  return [...lacking, toCheck];
}

/** It keeps its place, or the search would move when there is something to check. */
const filterChip = ({ attributes, isOn, text, isHidden, style = '' }) =>
  `<button class="chip filter ${style}" ${isHidden ? 'style="visibility: hidden"' : ''}
    ${attributes} aria-pressed="${isOn}">${isOn ? icon('check') : ''}${text}</button>`;

function filterMenu() {
  const all = filters();
  const chosen = all.filter(({ isOn }) => isOn).map(({ text }) => text);
  const items = all
    .filter(({ isHidden }) => !isHidden)
    .map(
      ({ attributes, isOn, text }) => `<button role="menuitemcheckbox" aria-checked="${isOn}"
        ${attributes}>${isOn ? icon('check') : ''}${text}</button>`,
    );
  return `<div class="menu-place filter-menu">
    <button class="chip filter ${chosen.length ? 'on' : ''}" data-action="menu" data-value="filters"
      title="${chosen.join(', ')}" aria-haspopup="menu" aria-expanded="${view.menu === 'filters'}">
      ${icon('filter')}${chosen.length ? t('filters_n', { n: chosen.length }) : t('filters')}</button>
    ${view.menu === 'filters' ? `<div class="menu" role="menu">${items.join('')}</div>` : ''}</div>`;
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

const place = ({ location, host }) => location || host;
const scannerName = ({ label, network }) => label + (network ? ` (${place(network)})` : '');

/** Why the app cannot scan right now. */
function notReady() {
  const { scanners = [], target, connected, driver, stuck, searching } = server.scanner;
  if (!connection.isOpen) return t('connection_lost');
  if (connected) return '';
  if (stuck) return t('stuck');
  const scanner = scanners.find(({ id }) => id === target);
  if (scanner)
    return t(scanner.answers ? 'connecting' : 'not_answering', { name: scanner.label });
  if (searching) return t('searching_scanner');
  return t(driver === false ? 'no_driver' : 'disconnected');
}

/** The scanner in use, with a choice if there are several. */
function scannerChoice() {
  const { scanners = [], target, phase } = server.scanner;
  const label = t('add_network_scanner');
  const camera = iconButton('cameras', 'camera', t('setup_camera'));
  if (!scanners.length)
    return `<div class="choice"><div><button class="link" data-action="network">${label}</button></div>${camera}</div>`;
  const names = scanners.map((scanner) => [
    scanner.id,
    escape(scannerName(scanner) + (scanner.answers ? '' : ` – ${t('unreachable')}`)),
  ]);
  const [, name] = names.find(([id]) => id === target) ?? names[0];
  const { network, answers } = scanners.find(({ id }) => id === target) ?? {};
  const state = answers ? '' : ` · ${t('unreachable')}`;
  const locked = phase === 'idle' ? '' : t('message_scanner_busy');
  const choice = `${select('scanner', t('scanner'), names, target, locked && 'disabled', locked || name)}
    ${network ? `<div class="caption">${escape(place(network))}${state}</div>` : ''}`; // often cut off above
  return `<div class="choice"><div>${names.length > 1 ? choice : name}</div>
    ${camera}${iconButton('network', 'network', label, '', locked)}</div>`;
}

/** ``drop`` is the button for something that needs no answer. */
const troubleBox = (text, drop = '') =>
  `<div class="trouble" role="alert">${icon('warning')}<span>${text}</span>${drop}</div>`;

function renderSide() {
  if (!server.settings) return;
  const { scanner, settings } = server;
  const options = settings[view.kind];
  const running = isRunning();
  const saved = settings.scanner_settings?.streaks;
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
  const canScan = scanner.connected && connection.isOpen;
  const target = scanner.scanners?.find(({ id }) => id === scanner.target);
  const isConnecting =
    !canScan && !scanner.stuck && connection.isOpen && (target ? target.answers : scanner.searching);
  const isNoted = view.photo || server.noted || server.pending.length;
  let reason = canScan ? '' : notReady();
  if (canScan && scanner.wrong) reason = t(`message_folder_${scanner.wrong}`);
  else if (canScan && view.kind === 'photo') reason = whyNoScan(currentPhoto());
  else if (canScan && !isNoted) reason = t('message_no_photo_yet');
  const start = isDestination()
    ? button('scan', label, 'filled', {
        iconName: view.kind === 'note' ? 'note' : 'scanner',
        attributes: view.slot ? 'data-next' : '',
        reason,
      })
    : button('scan-here', t('scan_here'), 'filled', { iconName: 'folder' });
  const stop = button('stop', t('stop'), 'outlined', {
    iconName: 'stop',
    attributes: scanner.stopping
      ? `aria-busy="true" aria-disabled="true" ${lasts('stopping', true) ? 'data-stopping' : ''}`
      : lasts('stopping', false) || '',
  });

  update(
    $('#side'),
    `<div class="controls" data-scroll="controls">${scannerChoice()}
      <button class="glass ${running ? 'running' : ''}" data-action="glass" aria-pressed="${view.glass}"
        aria-label="${t('enlarge_glass')}"
        ${lockedBy(view.edit && t('finish_first')) || `title="${t(view.glass ? 'shrink_glass' : 'enlarge_glass')}"`}>
        <div data-live></div><div data-hatched></div>${icon(view.glass ? 'fullscreenExit' : 'fullscreen')}</button>
      ${(scanner.light && saved) || !scanner.current ? '' : `<button class="link" data-action="setup">${t('setup')}</button>`}
      <div class="segments" role="radiogroup" aria-label="${t('kind')}">${kinds}</div>
      ${view.kind === 'note' ? notedPhotos() : ''}
      <div class="columns">${qualitySelects()}</div>
      ${['cut_border', 'turn', 'remove_streaks', 'even_light']
        .map((name) => toggle(name, t(name), options[name]))
        .join('')}
    </div>
    <div class="start">
      ${canScan || isConnecting ? '' : troubleBox(escape(notReady()))}
      ${canScan && running && scanner.stuck ? troubleBox(t('stuck')) : ''}
      ${(scanner.troubles ?? []).map(scanTrouble).join('')}
      ${view.isAsking && isSlow ? troubleBox(t('drive_slow')) : ''}
      ${isConnecting ? `<div class="caption connecting">${escape(notReady())}</div>` : ''}
      ${importsLeft()}${importedAlready()}
      ${scanProgress}
      ${scanner.wrong ? wrongFolder() : destination()}
      <div class="sources">${running || scanner.queued ? stop : start}${importButton()}</div>
      <div class="caption estimate">${estimate()}</div>
      ${camerasInUse()}
    </div>`,
  );
  showHatched();
  showProgress();
}

/**
 * What the last scan has met with. If its folder is gone, it can go to the open one, and if it has
 * asked, it can go on.
 */
function scanTrouble(trouble) {
  const { question, wrong } = server.scanner;
  const { key, params } = trouble;
  const canMove = ['scan_waits', 'scan_elsewhere'].includes(key) && view.folder !== null;
  const gone = key === 'scan_waits' ? params.folder : undefined;
  const resolve = (action, label, value) =>
    button(action, t(label), 'outlined resolve', {
      attributes: value === undefined ? '' : `data-value="${escape(value)}"`,
    });
  const isAsking = key === question?.keys.at(-1); // for all of its reasons
  const drop = isAsking
    ? iconButton('drop-question', 'close', t('close'), `data-value="${escape(question.id)}"`)
    : '';
  return `${troubleBox(escape(messageText(trouble)), drop)}
    ${canMove && !wrong ? resolve('save-here', 'save_here', gone) : ''}
    ${isAsking ? resolve('scan-anyway', 'scan_anyway', question.id) : ''}`;
}

// --- Import -----------------------------------------------------------------

/**
 * What becomes of pictures that are chosen here, or dropped on this ``place`` of the page. Nothing
 * as long as a dialog or an editor is open.
 */
function importTarget(place) {
  if (view.dialog || view.edit || view.trash || view.review || view.folder === null) return null;
  const tile = place?.closest?.('.folder[data-value], .tile.add');
  const folder = tile?.matches('.folder') ? tile.dataset.value : view.folder;
  const photo = currentPhoto();
  let kind = photo ? 'scan' : 'photo';
  if (view.kind === 'note') kind = 'note';
  if (tile) kind = tile.matches('.folder') ? 'photo' : tile.dataset.value;
  const name = kind === 'photo' ? null : (photo?.name ?? (isDestination() ? server.noted : null));
  const { wrong } = server.scanner;
  let reason;
  if (!connection.isOpen) reason = t('connection_lost');
  else if (wrong) reason = t(`message_folder_${wrong}`);
  else if (kind !== 'photo' && !name) reason = t('message_no_photo_yet');
  else if (kind !== 'photo' && isWaiting(name)) reason = t('busy'); // it has no name yet
  else if (kind === 'scan') reason = whyNoScan(photo) || undefined;
  const text = t(`import_${kind}`, { name: titleOf(name ?? ''), folder: folderName(folder) });
  const request = { kind, folder, ...(name && { photo: name }) };
  return { request, text, reason, element: tile ?? $('#main') };
}

const imports = createImports({
  /** Which photo is meant, whatever it is called when the files arrive. */
  prepare: ({ folder, photo, kind }, onError) =>
    api('GET', `imports/target?${new URLSearchParams({ folder, photo, kind })}`, undefined, onError),
  async send(file, { others = [], ...values }) {
    const body = { method: 'POST', headers: { 'Scanner-Key': key }, body: file };
    const query = new URLSearchParams([...Object.entries(values), ...others.map((one) => ['others', one])]);
    const response = await fetch(`api/imports?${query}`, body).catch(() => null);
    if (!response || UNREACHED.includes(response.status)) return null;
    if (response.ok || response.status === 409) return response.json().catch(() => null);
    return { key: 'job_failed', params: {} };
  },
  waiting: () => server.scanner.imports?.waiting ?? [],
  failed: () => server.scanner.imports?.failed ?? {},
  made: () => server.scanner.imports?.made ?? {},
  /** There may be more photos in a picture than one, and some of them may be left out. */
  done({ n, photos, left }) {
    let text = photos === 1 ? 'imported_photo' : photos === n ? 'imported_photos' : 'imported_from';
    if (!photos) text = n === 1 ? 'imported_one' : 'imported'; // scans and notes, or after a restart
    const rest = left ? ` ${t(left === 1 ? 'left_in_picture_one' : 'left_in_picture', { n: left })}` : '';
    showMessage(t(text, { n, photos }) + rest);
  },
  whenConnected,
  isConnected: () => connection.isOpen,
  target: importTarget,
  tell: (text, params, isError = false) =>
    showMessage(text.startsWith('message_') ? messageText({ key: text.slice(8), params }) : t(text, params), { isError }),
  render,
});

const cameraName = ({ camera, focal, raw }) =>
  `${camera}, ${number(focal, focal % 1 ? 1 : 0)} mm, ${raw ? 'RAW' : 'JPG'}`;

/** Beside the button for a scan, which stays the more important one. */
function importButton() {
  const target = importTarget();
  return iconButton('import', 'import', t('import'), '', target ? target.reason : t('finish_first'));
}

/** Every file that did not become a photo, by the reasons. */
function importsLeft() {
  const { left } = imports;
  if (!left.length) return '';
  const groups = Map.groupBy(left, ({ reason }) => reason.key);
  const texts = [...groups.values()].map((entries) => {
    const names = entries.map(({ file }) => file.name);
    const { key, params } = entries[0].reason;
    const text = messageText({ key, params: { ...params, ...('name' in (params ?? {}) && { name: names }) } });
    return 'name' in (params ?? {}) ? text : `${t('not_imported', { names: names.join(', ') })} ${text}`;
  });
  return `<div class="left">${texts.map((text) => troubleBox(escape(text))).join('')}</div>
    <div class="again">${imports.canResend ? button('import-resend', t('send_again'), 'outlined') : ''}
      ${button('import-drop', t(imports.canResend ? 'cancel' : 'close'), 'text')}</div>`;
}

/** Somebody may want the same picture a second time. */
function importedAlready() {
  const { known } = imports;
  if (!known.length) return '';
  const names = [...new Set(known.map(({ photo }) => photo))];
  const params = { name: names };
  const key = `already_imported${names.length > 1 ? '_n' : ''}`;
  return `${troubleBox(escape(messageText({ key, params })), iconButton('import-forget', 'close', t('close')))}
    ${button('import-again', t('import_anyway'), 'outlined resolve')}`;
}

/** What the next pictures are measured with, nothing if no camera is set up. */
function camerasInUse() {
  const { cameras = [] } = server.scanner;
  return cameras
    .filter(({ on }) => on)
    .map((one) => {
      const text = `${escape(cameraName(one))} · <time>${date(one.measured)}</time>`;
      return `<div class="caption camera">${icon('camera')}<span>${text}</span></div>`;
    })
    .join('');
}

/** The cameras that are set up, and a white sheet for another one or for a new place. */
function camerasDialog({ sheet, isMeasuring, reason }) {
  const { cameras = [] } = server.scanner;
  const rows = cameras.map(
    (one) => `<li><div>${escape(cameraName(one))}<div class="caption">
        ${date(one.measured)} · ${one.dpi} dpi</div></div>
      <button class="switch" role="switch" aria-checked="${one.on}" data-action="toggle-camera"
        data-value="${one.id}" aria-label="${escape(cameraName(one))}"><i></i></button></li>`,
  );
  const steps = stepItems(['photograph_sheet', 'import', 'check_sheet'], sheet ? 3 : isMeasuring ? 2 : 1);
  const outline = (corners) => corners.map(([x, y]) => `${x * 100},${y * 100}`).join(' ');
  const content = sheet
    ? `<div class="sheet camera" style="aspect-ratio:${sheet.shape}">
        <img alt="" src="api/cameras/sheet.jpg?v=${encodeURIComponent(sheet.measured)}" />
        <svg viewBox="0 0 100 100" preserveAspectRatio="none"><polygon points="${outline(sheet.corners)}" /></svg></div>
      <p>${escape(cameraName(sheet))} · ${sheet.dpi} dpi</p>`
    : `<div class="place a4" role="img" aria-label="${t('photograph_sheet')}"><i>A4</i></div>`;
  const title = t('setup_camera');
  return `<div class="dialog steady" role="dialog" tabindex="-1" aria-label="${title}" data-scroll="cameras"><h2>${title}</h2>
    <ol class="steps">${steps}</ol>
    ${reason ? troubleBox(escape(reason)) : ''}${content}
    ${rows.length && !sheet ? `<ul class="scanners">${rows.join('')}</ul>` : ''}
    <div class="actions">${button('close-dialog', t(sheet || !rows.length ? 'cancel' : 'done'), 'text')}
      ${sheet ? button('save-camera', t('save'), 'filled') : button('import-sheet', t('import'), 'filled', { iconName: 'import' })}</div></div>`;
}

/** Ask for the picture of the sheet and show what the app has found in it. */
function chooseSheet() {
  const { dialog } = view;
  const input = Object.assign(document.createElement('input'), { type: 'file', accept: imports.accept });
  return new Promise((end) => {
    input.oncancel = () => end(null);
    input.onchange = async () => {
      const [file] = input.files;
      Object.assign(dialog, { isMeasuring: true, reason: null });
      render();
      const body = { method: 'POST', headers: { 'Scanner-Key': key }, body: file };
      const response = await fetch(`api/cameras/sheet?${new URLSearchParams({ name: file.name })}`, body).catch(() => null);
      const answer = await response?.json().catch(() => null);
      if (response?.ok) dialog.sheet = answer;
      else dialog.reason = answer?.key ? messageText(answer) : t('message_not_sent', { name: file.name });
      dialog.isMeasuring = false;
      end(null);
    };
    input.click();
  });
}

/** Why a photo cannot get another scan. The new master would show nothing of what it is now. */
function whyNoScan(photo) {
  if (photo?.raws === 'gone') return t('raws_needed');
  if (photo?.separating) return busyText(photo);
  const isPicture = photo?.master && !photo.scans.length;
  return isPicture ? t('message_no_scans', { name: titleOf(photo.name) }) : '';
}

/** The photo that gets the next note, or those of the last scan to choose from. */
function notedPhotos() {
  const chosen = view.photo ?? server.noted;
  const waiting = server.pending.filter(isFirst);
  const isOpen = (entry) =>
    view.photo ? nameOfWaiting(entry) === view.photo : entry.capture === server.noted_scan;
  const pending = waiting.find(isOpen) ?? (chosen ? null : waiting.at(-1));
  if (pending)
    return `<div class="noted" role="group" aria-label="${t('note_for')}" title="${t('note_for')}">
      <div><i>${pendingImage(pending)}</i><span>${busyText(pending)}</span></div></div>`;
  const names = view.photo || !server.last.includes(chosen) ? [chosen] : server.last;
  const photos = server.photos.filter(({ name }) => names.includes(name));
  const content = (photo) => {
    const shown = pictureOf(photo) ?? photo.scans[0];
    return `<i>${shown ? previewImage(shown) : ''}</i><span>${escape(titleOf(photo.name))}</span>`;
  };
  const items = photos.map((photo) =>
    photos.length < 2
      ? `<div>${content(photo)}</div>`
      : `<button role="radio" aria-checked="${photo.name === chosen}" data-action="note-for"
          data-value="${escape(photo.name)}">${content(photo)}
          ${photo.name === chosen ? icon('check') : ''}</button>`,
  );
  const role = photos.length < 2 ? 'group' : 'radiogroup';
  return `<div class="noted" role="${role}" aria-label="${t('note_for')}"
    title="${t('note_for')}">${items.join('')}</div>`;
}

/** The app shows this folder, and a note belongs to the open photo with the scanner's button too. */
function tellOpen() {
  const { folder, photo } = view;
  if (folder === null || socket?.readyState !== WebSocket.OPEN) return;
  const open = isWaiting(photo) ? { scan: captureOf(photo) } : { photo };
  const told = JSON.stringify({ folder, ...open });
  if (told === view.told) return;
  view.told = told;
  socket.send(JSON.stringify({ folder, ...open, is_used: document.hasFocus() }));
}
// Another window may have another photo open.
addEventListener('focus', () => {
  view.told = null;
  tellOpen();
});

/** The folder with the photos is another one than the last time. */
function wrongFolder() {
  const { wrong, needs_restart: needsRestart } = server.scanner;
  const text = t(`message_folder_${wrong}`) + (needsRestart ? ` ${t('restart_app')}` : '');
  return `${troubleBox(text)}
    ${wrong === 'away' ? '' : button('ask-library', t(wrong === 'new' ? 'start_here' : 'use_folder'), 'outlined resolve')}`;
}

/** The folder of the running scan or for new ones, if somebody could take it for another one. */
function destination() {
  const folder = server.scanner.folder ?? server.scanner.destination;
  if (!folder && (folder === view.folder || view.folder === null)) return '';
  const path = folderPath(folder).map(folderName).join(' › ');
  return `<div class="destination" title="${escape(t('destination', { folder: path }))}">
    ${icon('folder')}<span dir="auto">${escape(folderName(folder))}</span></div>`;
}

function showProgress() {
  const { phase, done = 0, kind, photos, queued, stopped, failed, stopping, stuck } = server.scanner;
  const isComparing = lasts('comparing', Boolean(server.scanner.comparing && !stopping));
  const percent = isRunning() ? Math.min(99, Math.floor(done * 100)) : 0;
  const isDone = phase === 'returning' && !stopped && !failed; // every photo is scanned
  const key =
    kind === 'note' ? 'scanning_note' : photos > 1 ? 'scanning_photos' : 'scanning_photo';
  const withPercent = (text) => `${text}, ${percent} %`;
  const phases = {
    idle: '',
    searching: isComparing
      ? t('comparing')
      : withPercent(t(kind === 'setup' ? 'scanning_sheet' : 'searching')),
    scanning: withPercent(t(key, { n: photos })),
    returning: queued ? t('queued') : isDone ? t('returning') : '',
  };
  const text = stopping ? t('stopping') : phases[phase];
  for (const element of $$('[data-status]')) // a dialog covers the box with the reason
    element.textContent = stuck && isRunning() && element.closest('#dialog') ? t('stuck') : text;
  for (const bar of $$('[data-progress]')) {
    bar.hidden = !text;
    bar.classList.toggle('endless', isComparing); // nobody knows how long it takes
    bar.firstChild.style.width = isComparing ? '' : `${isDone ? 100 : percent}%`;
  }
}

/** The areas with streaks on the glass, also while they are being marked. */
function showHatched() {
  const streaks = view.dialog?.streaks ?? server.settings.scanner_settings?.streaks ?? [];
  for (const place of $$('[data-hatched]'))
    place.innerHTML = streaks
      .map((area) => `<div class="hatched" style="${between(area)}" title="${t('keep_clear')}"></div>`)
      .join('');
}
const between = ([from, to]) =>
  `left:${(from / glass().width) * 100}%;width:${((to - from) / glass().width) * 100}%`;

/**
 * Show what the scanner reads, and as a line up to where. They stay for the whole scan and move to
 * the places where they are needed, there are two while the glass is enlarged.
 */
const lives = Array.from({ length: 2 }, () => {
  const live = document.createElement('div');
  live.className = 'live';
  live.innerHTML = '<canvas></canvas><div></div><i hidden></i>';
  return live;
});
const LIVE_DPI = 100;
const liveState = { version: null, rested: 0, isLoading: false };

function showLive() {
  const { live: version, reading } = server.scanner;
  if (!reading) liveState.rested = version ?? 0; // lines of older pictures do not count
  const inDialog = $('#dialog [data-live]');
  const marks = outlines(server.scanner.outlines ?? []);
  const places = inDialog ? [inDialog] : $$('[data-live]');
  lives.forEach((live, index) => {
    const [canvas, found, line] = live.children;
    const place = version && places[index];
    if (!reading) line.hidden = true;
    if (found.source !== marks) Object.assign(found, { innerHTML: marks, source: marks });
    if (!version) canvas.width = 0; // forgets the picture
    if (!place) live.remove();
    else if (live.parentElement !== place) place.replaceChildren(live);
  });
  if (!version) {
    liveState.version = null;
    return;
  }
  if (!liveState.isLoading && liveState.version !== version) loadLive();
}

/** Around every photo that was found, in another colour where it reaches the edge. */
function outlines(photos) {
  if (!photos.length) return '';
  const { width, height } = glass();
  const shapes = photos.map(({ corners, sides, left_out: isLeftOut }) => {
    const [x, y] = [0, 1].map((axis) => corners.map((corner) => corner[axis]));
    const [left, right] = [Math.max(0, Math.min(...x)), Math.min(width, Math.max(...x))];
    const [top, bottom] = [Math.max(0, Math.min(...y)), Math.min(height, Math.max(...y))];
    const lines = {
      left: `M0 ${top}V${bottom}`,
      right: `M${width} ${top}V${bottom}`,
      top: `M${left} 0H${right}`,
      bottom: `M${left} ${height}H${right}`,
    };
    return `<polygon points="${corners.join(' ')}" ${isLeftOut ? 'class="left-out"' : ''} />
      ${sides.map((side) => `<path d="${lines[side]}" />`).join('')}`;
  });
  return `<svg viewBox="0 0 ${width} ${height}" preserveAspectRatio="none">${shapes.join('')}</svg>`;
}

/** Picture and line change together once the next picture is ready. */
async function loadLive() {
  liveState.isLoading = true;
  const picture = await fetch('api/scanner/live.jpg', { cache: 'no-store' })
    .then(async (response) => {
      const read = (name) => response.headers.get(`Live-${name}`);
      const image = await createImageBitmap(await response.blob());
      return { image, version: Number(read('Version')), rows: Number(read('Rows')), edge: read('Edge') };
    })
    .catch(() => null);
  liveState.isLoading = false;
  if (!server.scanner.live) return;
  if (!picture) return setTimeout(showLive, 500); // the last lines have to be shown in any case
  const { image, version, rows, edge } = picture;
  for (const { children } of lives) {
    const [canvas, , line] = children;
    if (canvas.width !== image.width || canvas.height !== rows)
      Object.assign(canvas, { width: image.width, height: rows });
    canvas.getContext('2d').drawImage(image, 0, 0);
    line.hidden = !edge || version <= liveState.rested;
    line.style.top = `${(edge / rows) * 100}%`;
  }
  liveState.version = version;
  if (version < server.scanner.live) showLive();
}

/** The glass as large as possible, during a scan and after it. */
const largeGlass = () => `<div class="viewer">
    <div class="toolbar">${iconButton('glass', 'back', t(view.photo ? 'back_to_photo' : 'back'))}<b>${t('glass')}</b></div>
    <div class="stage">
      <div class="glass large ${isRunning() ? 'running' : ''}" data-full="glass"
        data-pixels="${Math.round((glass().width / 25.4) * LIVE_DPI)}"
        data-ratio="${glass().width / glass().height}">
        <div data-live></div><div data-hatched></div></div>
    </div>
    <div class="scan-progress">${scanProgress}</div>
  </div>`;

// --- Overview ---------------------------------------------------------------

const busyBox = (text = '', style = '') =>
  `<div class="busy ${style}">${progressBar}${text && `<span>${text}</span>`}</div>`;

/** A new scan is not upright until the master is ready. */
const isRaw = ({ busy, scans }, entry) =>
  busy && scans.includes(entry) && entry.used === undefined;

/** A new scan for this photo is on the way, or it is not clear yet whether it is for this one. */
const isExpecting = ({ name }) => server.scanner.expected?.includes(name);
/** Nothing can be changed. Without any scan it lasts until the new one is there. */
const isBusy = (photo) =>
  photo.busy ||
  Boolean(taskOf(photo.name)) ||
  (!photo.master && !photo.scans.length && isExpecting(photo));
/** Its crop and its look can be changed, also while its master waits or is made. */
const canEdit = (photo) =>
  photo.editable &&
  Boolean(photo.master) &&
  ![...tasks].some(({ open, saved }) => !saved && open.includes(photo.name));
/** It waits until those before it are ready. */
const isQueued = (photo) => {
  const { saved } = taskOf(photo.name) ?? {};
  return photo.queued || Boolean(saved && notSent.some(({ edit }) => edit === saved));
};
/** Shows the progress. */
const showsBusy = (photo) => lasts(photo.name, isBusy(photo));

const shapes = new Map(); // of pictures that did not come from a scan, their previews tell them

/** Width compared to the height. A new scan is turned upright by the browser until the master is
 * there, if a first look has shown how. */
function shapeOf({ size_mm, file, version, upright = 0 } = {}) {
  const size = size_mm ?? shapes.get(`${file} ${version}`);
  if (!size) return 1.4;
  const [width, height] = upright % 180 ? size.toReversed() : size;
  return Math.min(4, Math.max(0.3, width / height));
}
const uprightStyle = ({ upright } = {}) => (upright ? `class="upright turn-${upright}"` : '');

/** Why somebody should look at a photo, and a button if this can be answered here. */
const CONFIRMED = {
  ...{ turn: 'turn_is_right', crop: 'crop_is_fine', cut_off: 'edges_are_fine' },
  more: 'no_more_photos',
};
function checkStrip(photo) {
  const [reason] = isBusy(photo) ? [] : photo.check;
  if (!reason) return '';
  const confirm = CONFIRMED[reason]
    ? iconButton(`confirm-${reason}`, 'check', t(CONFIRMED[reason]), `data-value="${escape(photo.name)}"`)
    : '';
  return `<div class="to-check">${icon('warning')}<span>${t(`check_${reason}`)}</span>${confirm}</div>`;
}

function gridItem(photo) {
  const { name, master, scans, notes } = photo;
  const shown = pictureOf(photo) ?? scans[0];
  const turned = turnedBy(name);
  const place = master ? { ...shown, upright: turned } : shown;
  const selected = view.selection.has(name);
  const id = `data-value="${escape(name)}"`;
  // A click on it opens the photo, like everywhere else on the tile.
  const badge = (iconName, title, style = '', text = '') =>
    `<span class="${style}" title="${title}" data-action="open" ${id}>${text}${icon(iconName)}</span>`;
  const html = `<div class="thumb">
      <button class="open" data-action="open" ${id}
        aria-label="${escape(t('open', { name: titleOf(name) }))}"
        ${isBusy(photo) || !photo.check.length ? '' : `title="${t(`check_${photo.check[0]}`)}"`}>
        ${shown ? previewImage(shown, `loading="lazy" ${shown.size_mm ? '' : `data-shape="${escape(`${shown.file} ${shown.version}`)}"`} ${uprightStyle(place)}`) : ''}</button>
      <button class="icon-button pick" data-action="pick" ${id} title="${t('select')}"
        aria-label="${t('select')}">${icon('circle')}${icon('checkCircle')}</button>
      <div class="badges">${photo.keep_scans && scans.length ? badge('pinned', t('keep_scans')) : ''}
        ${photo.freshened ? badge('magic', t('freshened'), 'freshened') : ''}
        ${notes.length ? badge('note', t('has_note')) : ''}
        ${photo.done ? badge('doneAll', t('is_done'), 'done') : ''}
        ${scans.length > 1 ? badge('stack', t('scans', { n: scans.length }), '', scans.length) : ''}</div>
      ${showsBusy(photo) && !turned ? tileBox(photo, busyText(photo)) : ''}${checkStrip(photo)}
    </div>
    ${caption(escape(titleOf(name)), photo)}`;
  return { key: name, style: selected ? 'selected' : '', html, shape: shapeOf(place) };
}

const caption = (title, { note = '', taken = '' } = {}) =>
  `<div class="name caption"><span title="${[title, escape(note)].filter(Boolean).join('\n')}">${title}</span></div>
    <div class="caption" title="${dateText(taken)}">${dateText(taken)}</div>`;

// --- Masters that are not ready -----------------------------------------------

/**
 * The pictures that are shown for the masters, by the names of the photos. A new one takes the place
 * of the old one once it is there, so nothing flashes up. Until a master is ready, there is a draft.
 */
const pictures = new Map();
const loadingPictures = new Map(); // their addresses, by the names of the photos

const latestPicture = ({ name, master }) =>
  master?.draft
    ? { ...master, photo: name, size_mm: master.draft.size_mm, version: master.draft.key }
    : master;
const pictureOf = (photo) => photo.master && (pictures.get(photo.name) ?? latestPicture(photo));
const isSamePicture = (one, other) => imageUrl(one, 400) === imageUrl(other, 400);
/** The latest one is still on its way. */
const isPictureLate = (photo) =>
  Boolean(photo.master) && !isSamePicture(pictureOf(photo), latestPicture(photo));
const isDraftShown = (photo) => Boolean(photo.master?.draft) && !isPictureLate(photo);

function isOnScreen(name) {
  if (view.photo) return view.photo === name;
  const box = tiles.get(name)?.node.getBoundingClientRect();
  return Boolean(box?.width) && box.bottom > 0 && box.top < innerHeight;
}

/** Load the pictures that are seen and have changed. All others are loaded when they are seen. */
function followPictures() {
  const names = new Set(server.photos.map(({ name }) => name));
  for (const name of pictures.keys()) if (!names.has(name)) pictures.delete(name);
  for (const photo of server.photos) {
    const latest = latestPicture(photo);
    if (!latest) pictures.delete(photo.name);
    else if (!isPictureLate(photo) || !isOnScreen(photo.name)) pictures.set(photo.name, latest);
    else loadPicture(photo.name, latest);
  }
}

async function loadPicture(name, entry) {
  const url = imageUrl(entry, 400);
  if (loadingPictures.get(name) === url) return;
  loadingPictures.set(name, url);
  const load = async (size) => {
    const image = Object.assign(new Image(), { src: imageUrl(entry, size) });
    await image.decode();
    return image;
  };
  const isOpen = view.photo === name;
  const loaded = await Promise.all([load(400), isOpen && load(2000)]).catch(() => null);
  if (loadingPictures.get(name) !== url) return; // there is another one since
  loadingPictures.delete(name);
  const photo = findPhoto(name);
  if (!loaded || !photo?.master || !isSamePicture(latestPicture(photo), entry)) return; // an event tells more
  if (isOpen) keepSharp(imageUrl(entry, 2000), loaded[1]);
  pictures.set(name, entry);
  followTurns();
  render();
}

// --- Turning ----------------------------------------------------------------

/**
 * Photos and notes that were turned here, by their names. They are shown turned at once, and all
 * clicks until the server is ready count together.
 */
const turns = new Map();
const TURN_PAUSE = 400; // ms, in which another click may follow

const turnKey = (name, file) => (file ? `${name}/${file}` : name);
/** How far the picture on the screen is behind, clockwise in degrees. */
function turnedBy(name, file) {
  const { sent = 0, open = 0 } = turns.get(turnKey(name, file)) ?? {};
  return (((sent + open) % 360) + 360) % 360;
}

/** The scans turn with their photo, so only a note is turned alone. */
function turn(name, degrees, file) {
  const photo = server.photos.find((other) => other.name === name);
  const note = photo.notes.find((other) => other.file === file);
  const key = turnKey(name, note?.file);
  const known = turns.get(key) ?? { name, file: note?.file, sent: 0, open: 0 };
  known.version ??= (note ?? photo.master ?? photo.scans[0])?.version;
  known.open += degrees;
  clearTimeout(known.timer);
  known.timer = setTimeout(sendTurns, TURN_PAUSE);
  turns.set(key, known);
}

/** One request at a time for every photo, the next one when its picture is there. */
async function sendTurns() {
  for (const [key, entry] of turns) {
    const { name, file, open, sent, isSending } = entry;
    const photo = server.photos.find((other) => other.name === name);
    if (!photo) turns.delete(key);
    if (!photo || sent || isSending || isBusy(photo)) continue;
    // The name may change, and nothing can be entered while the picture is being turned.
    if (unsaved.some((change) => change.name === name)) continue;
    if (open % 360 === 0) {
      turns.delete(key);
      continue;
    }
    // Another master may have come since the click.
    const { version } = photo.notes.find((other) => other.file === file) ?? photo.master ?? {};
    const turn = ((photo.master?.turn ?? 0) + open + 720) % 360;
    Object.assign(entry, { isSending: true, sent: open, open: 0, version, turn, wasBusy: false });
    const label = t(`turn_${file ? 'note' : 'photo'}_${(open + 360) % 360 === 270 ? 'left' : 'right'}`);
    const done = await named(label, () =>
      api('POST', `${photoPath(name)}/turn`, { degrees: open, file }),
    );
    entry.isSending = false;
    if (done === undefined) turns.delete(turnKey(entry.name, entry.file));
  }
  render();
}

/** What was sent counts until the turned picture is there. */
function followTurns() {
  for (const [key, entry] of turns) {
    const photo = server.photos.find((other) => other.name === entry.name);
    const note = photo?.notes.find((other) => other.file === entry.file);
    const { version } = note ?? photo?.master ?? {};
    if (!photo || (entry.file && !note)) turns.delete(key);
    else if (!note && isPictureLate(photo)) entry.wasBusy ||= photo.busy;
    else if (!note && entry.sent && photo.master?.draft && photo.master.turn === entry.turn)
      Object.assign(entry, { sent: 0, wasBusy: false }); // the draft is turned already
    else if (photo.busy) entry.wasBusy = true;
    else if (entry.sent && !entry.isSending && (version !== entry.version || entry.wasBusy))
      Object.assign(entry, { sent: 0, version, wasBusy: false });
  }
  if (turns.size) sendTurns();
}

/** The photos in a scan are seen as soon as they were found, and before they have masters. */
const isPart = ({ master, separating, scans = [] }) =>
  !master && (separating || scans.some((scan) => scan.cut_from));

/** A scan that cannot be saved is safe on the computer until the folder is there again. */
const busyText = (photo, key = 'busy') => {
  if (photo.waits) return t('waits');
  if (isQueued(photo)) return t('queued_photo');
  if (photo.separating) return t('separating');
  return t(isPart(photo) ? key : (taskOf(photo.name)?.text ?? key)); // its master comes after that
};
/** Over a photo, without any movement as long as it waits. */
const photoBox = (photo, text) => busyBox(text, isQueued(photo) ? 'quiet' : '');
/** The same on a tile. What the master will look like is not darkened there. */
const tileBox = (photo, text) =>
  isDraftShown(photo) || isPart(photo) ? busyBox(text, `clear ${isQueued(photo) ? 'quiet' : ''}`) : photoBox(photo, text);

const pendingImage = (entry) =>
  `<img alt="" src="api/pending/${entry.scan}/preview.jpg" ${uprightStyle(entry)} />`;

/** Stands for a scan until it is clear which photo it is. */
const pendingItem = (entry) => ({
  key: nameOfWaiting(entry),
  style: '',
  html: `<div class="thumb"><button class="open" data-action="open" data-value="${escape(nameOfWaiting(entry))}"
      aria-label="${escape(t('open', { name: t('photo') }))}">${pendingImage(entry)}</button>
    ${tileBox(entry, busyText(entry))}</div>${caption('')}`,
  shape: shapeOf(entry),
});

// --- Order ------------------------------------------------------------------

/** What the photos can be sorted by, and where the arrow points at first: the newest is on top. */
const SORTS = { scanned: 'down', taken: 'down', name: 'up' };
const { compare: compareNames } = new Intl.Collator(language, { numeric: true });

function sorting() {
  const [key, direction] = (localStorage.getItem('sort') ?? '').split(' ');
  return SORTS[key] ? { key, direction } : { key: 'scanned', direction: SORTS.scanned };
}

function sortBy(key, direction) {
  localStorage.setItem('sort', `${key} ${direction}`);
  server.photos = inOrder(server.photos);
  scrollToTop();
}

/** Photos that do not have what they are sorted by are always the last ones. */
function inOrder(photos) {
  const { key, direction } = sorting();
  const sign = direction === 'up' ? 1 : -1;
  return photos.toSorted((a, b) => {
    if (key === 'name') return sign * compareNames(a.name, b.name);
    const [one, other] = [a[key], b[key]];
    // Those that were scanned together have their numbers in the order of the scan.
    if (one === other) return (key === 'scanned' ? sign : 1) * compareNames(a.name, b.name);
    if (!one || !other) return one ? -1 : 1;
    return one < other ? -sign : sign;
  });
}

/** New photos come after the one that they follow in the overview, all others stay in their places. */
function addToOrder(known) {
  const { order } = view;
  let last = null;
  for (const photo of inView()) {
    const { name } = photo;
    if (!known.has(name) && !order.includes(name))
      order.splice(order.indexOf(last) + 1, 0, name);
    if (order.includes(name)) last = name;
  }
}

/** Scans that belong to no photo yet are where a new one would be. */
function withPending(photos) {
  const { prefix, digits } = server.settings;
  const last = inside(view.folder, `${prefix}-${'9'.repeat(digits)}`);
  const pending = server.pending.filter(isFirst).map((entry, n) => ({
    ...{ taken: '', ...entry },
    name: last + String(n).padStart(4, '0'),
  }));
  return inOrder([...photos, ...pending]);
}

/** The photos that can be stepped through, as they are in the overview. */
const inView = () =>
  isFiltered()
    ? server.photos.filter(isFound)
    : withPending(server.photos).map((one) => (one.scan ? { name: nameOfWaiting(one) } : one));

const isNewOnTop = () => sorting().key !== 'taken' && sorting().direction === 'down';

function sortTools() {
  const { key, direction } = sorting();
  const item = (name) => `<button role="menuitemradio" aria-checked="${name === key}"
    data-action="sort" data-value="${name}">${name === key ? icon('check') : ''}${t(`sort_${name}`)}</button>`;
  const label = t(`sort_${key}`);
  const open = button('menu', `<span>${label}</span>`, 'text', {
    iconName: 'sort',
    attributes: `data-value="sort" title="${t('sort')}" aria-label="${t('sort')}: ${label}"
      aria-haspopup="menu" aria-expanded="${view.menu === 'sort'}"`,
  });
  const items = Object.keys(SORTS).map(item).join('');
  return `<div class="menu-place sort">${open}
    ${iconButton('reverse', direction === 'up' ? 'arrowUp' : 'arrowDown', t('reverse_order'))}
    ${view.menu === 'sort' ? `<div class="menu" role="menu">${items}</div>` : ''}</div>`;
}

// --- Tiles ------------------------------------------------------------------

/**
 * The tiles stay in the page as long as they show the same, so nothing flickers and a running scan
 * does not slow the browser down. They fill the rows from edge to edge.
 */
const grid = document.createElement('div');
grid.className = 'grid';
const tiles = new Map(); // by their keys, in the order in which they are shown
const GAP = 8;

function fillGrid(items) {
  const isSame = ({ key, style, html, shape }) => {
    const tile = tiles.get(key);
    return tile?.html === html && tile.style === style && tile.shape === shape;
  };
  const keys = [...tiles.keys()];
  const isUnchanged =
    items.length === keys.length && items.every((item, n) => item.key === keys[n] && isSame(item));
  if (isUnchanged || isPressed()) return;
  const before = new Map(tiles);
  tiles.clear();
  // Those that are gone leave first, or all that come after them would have to be moved.
  const wanted = new Set(items.map(({ key }) => key));
  for (const [key, { node }] of before) if (!wanted.has(key)) node.remove();
  items.forEach((item, index) => {
    const { key, style, html } = item;
    const { node = document.createElement('div'), html: old } = before.get(key) ?? {};
    before.delete(key);
    node.className = `item ${style}`; // also shows whether it is selected, as this is quick
    if (old !== html) {
      const focused = rememberFocus(node);
      node.innerHTML = html;
      focused?.(node);
    }
    $('.pick', node)?.setAttribute('aria-pressed', style.includes('selected'));
    if (grid.children[index] !== node) grid.insertBefore(node, grid.children[index] ?? null);
    tiles.set(key, { ...item, node });
  });
  layOut();
  showTasks();
}

/** Every row gets the height with which its photos fill it, as close as possible to the wanted. */
function layOut() {
  const { clientWidth: width } = grid;
  if (!width) return;
  const wanted = Number(zoomLevel());
  const heightOf = (row) =>
    (width - GAP * (row.length - 1)) / row.reduce((sum, { shape }) => sum + shape, 0);
  const place = (row, height) => {
    for (const { node, shape } of row) {
      node.style.width = `${Math.floor(shape * height * 100) / 100}px`;
      node.style.setProperty('--height', `${height}px`);
    }
  };
  let row = [];
  for (const tile of tiles.values()) {
    const longer = [...row, tile];
    if (heightOf(longer) > wanted) {
      row = longer;
      continue;
    }
    // It fits better with this one or without it.
    const isBetterWithout = row.length && heightOf(row) / wanted < wanted / heightOf(longer);
    if (!isBetterWithout) {
      place(longer, heightOf(longer));
      row = [];
    } else {
      place(row, heightOf(row));
      row = [tile];
    }
  }
  if (row.length) place(row, Math.min(wanted, heightOf(row))); // the last one is not filled
}
new ResizeObserver(layOut).observe(grid);

/** A new scan is scrolled into view, unless somebody looks at something else meanwhile. */
const arrival = { key: null, isWanted: true, movedUntil: 0 };

function noteArrival(known, hadPending) {
  // A photo that takes the place of a pending scan is where that was.
  const isNew = ({ name, busy }) => busy && !hadPending && !known.has(name);
  const last = server.pending.filter(isFirst).at(-1);
  const fresh = server.photos.filter(isNew);
  const key = last ? nameOfWaiting(last) : fresh.at(isNewOnTop() ? 0 : -1)?.name;
  if (key && !tiles.has(key)) arrival.key = key;
}

function scrollTo(area, tile, isSmooth = false) {
  const distance = Math.abs(tile.node.offsetTop - area.scrollTop - area.clientHeight / 2);
  const isFar = distance > 2 * area.clientHeight || matchMedia('(prefers-reduced-motion)').matches;
  arrival.movedUntil = performance.now() + 700;
  const behavior = isSmooth && !isFar ? 'smooth' : 'instant';
  tile.node.scrollIntoView({ block: 'nearest', behavior });
}

document.addEventListener(
  'scroll',
  ({ target }) => {
    if (target.dataset?.scroll !== 'grid') return;
    view.top = target.scrollTop;
    if (performance.now() < arrival.movedUntil) return;
    const { scrollTop, clientHeight, scrollHeight } = target;
    arrival.isWanted = isNewOnTop() ? scrollTop < 80 : scrollTop + clientHeight > scrollHeight - 80;
  },
  true,
);

function showOverview(main) {
  const before = $('[data-scroll=grid]', main);
  const { html, items } = overview();
  update(main, html);
  if (main.source !== html) return; // the mouse button is down
  fillGrid(items);
  const area = $('[data-scroll=grid]', main);
  if (!area) return;
  if (!before) {
    arrival.movedUntil = performance.now() + 100;
    area.scrollTop = view.top;
  }
  const seen = tiles.get(view.seen);
  if (seen) scrollTo(area, seen);
  view.seen = null;
  const fresh = tiles.get(arrival.key);
  if (!fresh) return;
  arrival.key = null;
  if (arrival.isWanted && !view.selection.size) scrollTo(area, fresh, true);
}

/** Another choice of photos begins at the top. */
function scrollToTop() {
  view.top = 0;
  const area = $('[data-scroll=grid]');
  if (area) area.scrollTop = 0;
}

function overview() {
  if (!loaded || view.isOpening) {
    const html = `<div class="overview">${openPath()}<div class="loading">${endlessBar}${isSlow ? t('drive_slow') : ''}</div></div>`;
    return { html, items: [] };
  }
  if (view.review) return reviewed();
  const folders = server.folders.filter(isFolderFound);
  const photos = isFiltered() ? server.photos.filter(isFound) : withPending(server.photos);
  const items = photos.map((one) => (one.scan ? pendingItem(one) : gridItem(one)));
  const isEmpty = !server.folders.length && !server.photos.length;
  // The first scan is on the way.
  const isWaiting = isEmpty && server.scanner.folder === view.folder;
  const { wrong } = server.scanner;
  const emptyText = wrong ? `message_folder_${wrong}` : 'empty';
  const html = `<div class="overview ${view.selection.size ? 'selecting' : ''}">${openPath()}
    <div class="contents" data-scroll="grid">
      ${folders.length ? `<div class="folders">${folders.map((folder) => folderTile(folder)).join('')}</div>` : ''}
      <div data-grid></div>
      ${items.length || folders.length || isWaiting ? '' : `<div class="empty">${t(isEmpty ? emptyText : 'not_found')}</div>`}
    </div></div>`;
  return { html, items };
}

// --- Folders ----------------------------------------------------------------

/** A folder with all above it, the first one comes first. */
const folderPath = (folder) =>
  folder ? [...folderPath(folder.split('/').slice(0, -1).join('/')), folder] : [''];

/** The first folder is called like the one on the computer. */
function folderName(folder) {
  if (folder) return titleOf(folder);
  const { label, folder: base } = server.settings;
  return [label, base].join('/').split('/').findLast(Boolean) ?? t('photos');
}

const sortFolders = (folders) =>
  folders.sort((a, b) => a.localeCompare(b, language, { numeric: true }));

const folderTile = (folder, action = 'folder') => {
  const name = escape(titleOf(folder));
  return `<button class="folder" data-action="${action}" data-value="${escape(folder)}"
    title="${name}">${icon('folder')}<span dir="auto">${name}</span></button>`;
};

/** Where a folder lies. Every part leads there, and the arrow one step up. */
function pathRow(folder, action, tools = '') {
  const path = folderPath(folder);
  const up = iconButton(action, 'back', t('up'), `data-value="${escape(path.at(-2) ?? '')}"`);
  const parts = path.map((folder, n) => {
    const name = escape(folderName(folder));
    return n === path.length - 1
      ? `<li><b aria-current="page" title="${name}" dir="auto">${name}</b></li>`
      : `<li><button data-action="${action}" data-value="${escape(folder)}" title="${name}"
          dir="auto">${name}</button>${icon('next')}</li>`;
  });
  return `<div class="path">${path.length > 1 ? up : `<span class="first">${icon('folder')}</span>`}
    <nav aria-label="${t('folder')}"><ol>${parts.join('')}</ol></nav>${tools}</div>`;
}

/** The path of the open folder, and what can be done in it. */
function openPath() {
  const add = button('ask-folder', `<span>${t('new_folder')}</span>`, 'text', {
    iconName: 'newFolder',
    attributes: `title="${t('new_folder')}"`,
  });
  const trash = server.trash ? iconButton('trash', 'delete', t('trash')) : '';
  const tools = `${add}${trash}${folderMenu()}`;
  const { length: total } = server.photos;
  const n = isFiltered() ? server.photos.filter(isFound).length : total;
  const text = n < total ? 'count_found' : total === 1 ? 'count_one' : 'count';
  const count = total ? `<span class="count caption">${t(text, { n, total })}</span>` : '';
  const sort = total ? sortTools() : '';
  return pathRow(view.folder ?? '', 'folder', count + sort + tools);
}

function folderMenu() {
  const item = (action, text, reason) => `<button role="menuitem" data-action="${action}"
    ${lockedBy(reason)}>${text}</button>`;
  const notEmpty = t('message_folder_not_empty', { folder: folderName(view.folder ?? '') });
  // The first folder keeps its name.
  const items = [
    view.folder && item('ask-rename-folder', t('rename_folder')),
    server.photos.some(({ scans }) => scans.length) &&
      item('review', t('delete_raws'), server.tidying && t('message_still_working')),
    view.folder && item('delete-folder', t('delete_folder'), !server.empty && notEmpty),
  ].filter(Boolean);
  if (!items.length) return '';
  return `<div class="menu-place">
    ${iconButton('menu', 'more', t('more'), `data-value="folder" aria-haspopup="menu" aria-expanded="${view.menu === 'folder'}"`)}
    ${view.menu === 'folder' ? `<div class="menu" role="menu">${items.join('')}</div>` : ''}</div>`;
}

/** The open folder, or one above it, is called differently now or was deleted here. */
function followFolder({ old, new: name }) {
  const follow = (folder) =>
    folder === old || folder?.startsWith(`${old}/`) ? name + folder.slice(old.length) : folder;
  imports.rename({ folder: follow });
  const folder = follow(view.folder);
  if (folder === view.folder) return;
  const photo = follow(view.photo);
  show(folder.replace(/^\//, ''));
  Object.assign(view, { photo, order: view.order.map(follow) });
  updateAddress(true);
  render();
}

/** Browse to the folder that gets the selected photos. */
function moveDialog({ names, folder, folders }) {
  const [name] = names.map(titleOf).map(whole).map(escape);
  const title = names.length > 1 ? t('move_photos', { n: names.length }) : t('move_photo', { name });
  const add = iconButton('ask-folder', 'newFolder', t('new_folder'));
  return `<div class="dialog small move" role="dialog" tabindex="-1" aria-label="${title}"><h2>${title}</h2>
    ${pathRow(folder, 'browse', add)}
    <div class="folders" data-scroll="${escape(folder)}">
      ${folders.map((one) => folderTile(one, 'browse')).join('')}</div>
    <p class="caption">${t('immich_moves')}</p>
    <div class="actions">${button('close-dialog', t('cancel'), 'text')}
      ${button('move', t('move_here'), 'filled', {
        reason: folder === view.folder ? t('already_here') : '',
      })}</div></div>`;
}

const MANY = 12; // photos, with more of them there is a search

/** The photos that may get a note. Those that were scanned together with its own one come first. */
function noteTargets({ photo: name, search }) {
  // Without its raw scans a photo still knows the first one.
  const runsOf = (photo) => [photo, ...photo.scans].map(({ scanned }) => scanned).filter(Boolean);
  const own = findPhoto(name);
  const runs = new Set(own && runsOf(own));
  const isNear = (photo) => runsOf(photo).some((run) => runs.has(run));
  const words = search.toLowerCase().split(/\s+/);
  const hasWords = (photo) => words.every((word) => titleOf(photo.name).toLowerCase().includes(word));
  const others = server.photos.filter((photo) => photo.name !== name);
  const found = others.filter(hasWords);
  const photos = [...found.filter(isNear), ...found.filter((photo) => !isNear(photo))];
  return { photos, isMany: others.length > MANY };
}

/** Choose the photo that gets a note. */
function moveNoteDialog(dialog) {
  const { photos, isMany } = noteTargets(dialog);
  const search = `<label class="search">${icon('search')}
    <input name="search" value="${escape(dialog.search)}" aria-label="${t('search')}"
      placeholder="${t('search')}" autocomplete="off" /></label>`;
  const choice = (photo) => {
    const { name, scans } = photo;
    const shown = pictureOf(photo) ?? scans[0];
    const title = escape(titleOf(name));
    return `<button class="candidate" data-action="choose-photo" data-value="${escape(name)}"
      title="${title}" aria-pressed="${name === dialog.to}">
      <div>${shown ? previewImage(shown, 'loading="lazy"') : ''}</div>
      <span class="caption">${title}</span></button>`;
  };
  return `<div class="dialog move" role="dialog" tabindex="-1" aria-label="${t('move_note')}">
    <h2>${t('move_note')}</h2>${isMany ? search : ''}
    <div class="candidates" data-scroll="candidates">${photos.map(choice).join('')}</div>
    ${photos.length ? '' : `<p class="caption">${t('not_found')}</p>`}
    <div class="actions">${button('close-dialog', t('cancel'), 'text')}
      ${button('move-note', t('move'), 'filled', {
        reason: photos.some(({ name }) => name === dialog.to) ? '' : t('choose_photo'),
      })}</div></div>`;
}

/** The answer and the photos may come in any order. */
function openMovedNote() {
  if (!view.moved) return;
  const { from, to, file } = view.moved;
  const photo = findPhoto(to);
  const isWanted = view.photo === from && !view.edit && !view.dialog;
  if (isWanted && !(photo && findFile(photo, file))) return;
  view.moved = null;
  if (isWanted) open(to, file);
}

/** Show the folders in a folder, to choose one of them. */
async function browse(dialog, folder) {
  const found = await api('GET', `folders?${new URLSearchParams({ folder })}`);
  if (found) Object.assign(dialog, { folder, folders: sortFolders(found.folders) });
}

const tops = new Map(); // how far the folders were scrolled when they were left

/** Show a folder. New scans keep going where they went. Going back leads to the same place. */
function show(folder, isBack = false) {
  tops.set(view.folder, view.top);
  for (const known of [pictures, loadingPictures]) known.clear();
  loaded = false;
  stopWaiting();
  stopWaiting = waitForDrive();
  const nothing = { photo: null, file: null, slot: null, edit: null, dialog: null, picker: null };
  Object.assign(view, { folder, ...nothing, glass: false, trash: null, review: null });
  Object.assign(server, { folders: [], photos: [], pending: [], waiting: [], last: [], noted: null, noted_scan: null, trash: 0 });
  startCounting();
  view.selection.clear();
  Object.assign(view, { top: (isBack && tops.get(folder)) || 0, seen: null });
  tellOpen();
}

/** Go to a folder. New scans go there from now on, one that is running keeps its folder. */
async function goTo(folder) {
  if (folder !== server.scanner.destination) {
    const stop = waitForDrive();
    const timer = setTimeout(() => {
      view.isOpening = true;
      render();
    }, LATE); // mostly the answer is there before
    const isThere = await scanTo(folder);
    stop();
    clearTimeout(timer);
    view.isOpening = false;
    if (!isThere) return;
  }
  if (folder === view.folder) return;
  const path = folderPath(view.folder);
  const isBack = path.includes(folder);
  // The keyboard goes on in the new folder, or at the one that was left.
  if (document.activeElement.matches(':focus-visible')) {
    const left = path[path.indexOf(folder) + 1];
    view.returnFocus = isBack ? `.folder[data-value="${CSS.escape(left)}"]` : '#main';
  }
  show(folder, isBack);
  clearSearch();
  updateAddress();
}

const scanTo = async (folder) => (await api('PUT', 'folder', { folder })) !== undefined;

/** Another program has renamed or deleted the open folder. */
async function leaveGoneFolder(nearest) {
  const { folder } = view;
  showMessage(messageText({ key: 'folder_gone', params: { folder } }));
  const isLost = isDestination();
  show(nearest);
  updateAddress(true);
  render();
  if (isLost) await scanTo(nearest);
}

/** For a new folder, or for another name of the open one. */
function folderDialog({ title, isOld }) {
  const heading = t(isOld ? 'rename_folder' : 'new_folder');
  const act = isOld ? ['rename-folder', t('rename')] : ['make-folder', t('create')];
  return `<form class="dialog small" role="dialog" tabindex="-1" aria-label="${heading}">
    <h2>${heading}</h2>${input('title', t('name'), title)}
    ${isOld && !server.empty ? `<p class="caption">${t('immich_renames')}</p>` : ''}
    <div class="actions">${button('close-dialog', t('cancel'), 'text', { attributes: 'type="button"' })}
      ${button(...act, 'filled')}</div></form>`;
}

/** A name that is not there yet. */
function freeTitle(folders) {
  const titles = folders.map((folder) => titleOf(folder).toLowerCase());
  const title = t('new_folder');
  let n = 1;
  const next = () => (n === 1 ? title : `${title} (${n})`);
  while (titles.includes(next().toLowerCase())) n += 1;
  return next();
}

// --- Raw scans --------------------------------------------------------------

/** Photos whose raw scans can only be deleted after a look at them. */
const NOT_READY = [
  ...['busy', 'no_master', 'unused', 'unclear', 'changed', 'unproven'],
  ...['cut_off', 'check_crop', 'check_turn', 'more'],
];
const canLoseRaws = (photo) => photo.raws === 'ready' && isFound(photo);
/** The file of a camera may show a whole page, so it is never chosen together with others. */
const hasOriginal = ({ scans }) => scans.some(({ imported }) => imported);
const isRawByScanner = (photo) => canLoseRaws(photo) && !hasOriginal(photo);
/** Nothing as long as only the other photos are shown. */
const chosenForReview = () =>
  view.review.only
    ? []
    : server.photos.filter((photo) => canLoseRaws(photo) && view.selection.has(photo.name));

/** The overview while choosing the photos whose raw scans will be deleted. */
function reviewed() {
  const { only } = view.review;
  const photos = server.photos.filter((photo) => photo.scans.length && isFound(photo));
  const groups = {
    kept: photos.filter(({ raws }) => raws === 'kept'),
    check: photos.filter(({ raws }) => NOT_READY.includes(raws)),
  };
  const chosen = chosenForReview();
  const bytes = chosen.flatMap(({ scans }) => scans).reduce((sum, scan) => sum + scan.bytes, 0);
  const chips = Object.entries(groups)
    .filter(([name, { length }]) => length || only === name)
    .map(
      ([name, { length }]) => `<button class="chip filter" data-action="review-only"
        data-value="${name}" aria-pressed="${only === name}">${only === name ? icon('check') : ''}
        ${t(`review_${name}`, { n: length })}</button>`,
    );
  const label = t(chosen.length === 1 ? 'delete_raws_one' : 'delete_raws_n', {
    n: chosen.length,
    size: megabytes(bytes),
  });
  const html = `<div class="overview selecting"><div class="path review">
      ${iconButton('review', 'close', t('cancel'))}
      <b dir="auto">${escape(folderName(view.folder))}</b>
      <span>${t('selected', { n: chosen.length })}</span>${chips.join('')}<span class="spacer"></span>
      ${button('ask-delete-raws', label, 'filled danger', { reason: chosen.length ? '' : t('nothing_selected') })}
    </div>
    <div class="contents" data-scroll="grid"><div data-grid></div></div></div>`;
  return { html, items: (groups[only] ?? photos).map(reviewItem) };
}

function reviewItem(photo) {
  const { name, master, scans, raws, keep_scans: isKept } = photo;
  const isReady = raws === 'ready';
  const isChosen = isReady && view.selection.has(name);
  const id = `data-value="${escape(name)}"`;
  const locked = lockedBy(isReady ? '' : t(isKept ? 'keep_scans' : `raws_${raws}`));
  const title = escape(titleOf(name));
  const html = `<div class="thumb">
      <button class="open" data-action="pick" ${id} aria-label="${title}" ${locked}>
        ${previewImage(master ?? scans[0], 'loading="lazy"')}</button>
      ${
        isReady
          ? `<button class="icon-button pick" data-action="pick" ${id} title="${t('select')}"
              aria-label="${t('select')}">${icon('circle')}${icon('checkCircle')}</button>`
          : ''
      }
      ${isReady || isKept ? '' : `<div class="to-check">${icon('warning')}<span>${t(`raws_${raws}`)}</span></div>`}
      ${isReady && hasOriginal(photo) ? `<div class="to-check">${icon('camera')}<span>${t('camera_original')}</span></div>` : ''}
    </div>
    <div class="name caption"><span title="${title}">${title}</span><span class="spacer"></span>
      ${iconButton('keep-photo', isKept ? 'pinned' : 'pin', t('keep_scans'), `${id} aria-pressed="${isKept}"`)}
    </div>`;
  const style = `${isChosen ? 'selected' : ''} ${isReady ? '' : 'locked'}`;
  return { key: name, style, html, shape: shapeOf(master ?? scans[0]) };
}

// --- Trash ------------------------------------------------------------------

let trashLoads = 0;
async function loadTrash() {
  const { folder } = view;
  const load = (trashLoads += 1);
  Object.assign(view, { isLoadingTrash: true, noTrash: null });
  const fail = (reason) => (view.noTrash = reason);
  const found = await api('GET', `trash?${new URLSearchParams({ folder })}`, undefined, fail);
  if (load !== trashLoads) return; // it is being loaded again
  view.isLoadingTrash = false;
  if (view.trash && view.folder === folder) view.trash = found ?? view.trash;
  endTasks();
  render();
}

/** What was deleted, for example "Scan 2 von foto-0012". */
const deletedName = ({ kind, photo, n, number: part }) =>
  t(n === 1 ? `deleted_${kind}_one` : `deleted_${kind}`, {
    name: photo,
    n: n ?? part,
  });

function dayName(day) {
  const today = new Date();
  const daysAgo = [0, 1].find((n) => {
    const other = new Date(today.getFullYear(), today.getMonth(), today.getDate() - n);
    return dateOf(other) === day;
  });
  return daysAgo === undefined ? dateText(day) : t(['today', 'yesterday'][daysAgo]);
}
const dateOf = (day) =>
  [day.getFullYear(), day.getMonth() + 1, day.getDate()]
    .map((part) => String(part).padStart(2, '0'))
    .join('-');

function trashView() {
  const { trash } = view;
  const row = (entry) => {
    const id = `data-value="${escape(entry.key)}"`;
    const left = t(entry.days_left === 1 ? 'one_day_left' : 'days_left', { n: entry.days_left });
    return `<li><i>${
      entry.picture
        ? `<img alt="" loading="lazy" src="api/trash/${entry.picture}.jpg" />`
        : icon('image')
    }</i><div><span>${escape(deletedName(entry))}</span>
      <div class="caption">${megabytes(entry.bytes)} · ${left}</div></div>
      ${iconButton('restore', 'restore', t('restore'), id)}
      ${iconButton('ask-erase', 'deleteForever', t('erase'), id)}</li>`;
  };
  const days = Map.groupBy(trash, ({ deleted }) => deleted.slice(0, 10));
  const groups = [...days].map(
    ([day, entries]) => `<h2>${dayName(day)}</h2><ul>${entries.map(row).join('')}</ul>`,
  );
  const empty = button('ask-empty-trash', t('empty_trash'), 'text', {
    reason: trash.length ? '' : t('trash_is_empty'),
  });
  const title = `${t('trash')} – ${escape(folderName(view.folder))}`;
  const loading = `<div class="loading">${endlessBar}${t('busy_trash')}</div>`;
  const nothing = `<div class="empty">${escape(view.noTrash ?? t('trash_is_empty'))}</div>`;
  return `<div class="overview"><div class="path">${iconButton('trash', 'back', t('back'))}
      <h1 dir="auto">${title}</h1>${empty}</div>
    <div class="contents trash" data-scroll="trash">
      ${groups.join('') || (view.isLoadingTrash ? loading : nothing)}
    </div></div>`;
}

function askErase(shown, title, label) {
  const bytes = shown.reduce((sum, entry) => sum + entry.bytes, 0);
  view.dialog = {
    kind: 'confirm',
    title,
    text: t('erase_text', { size: megabytes(bytes) }),
    action: 'erase',
    label,
    entries: Object.assign({}, ...shown.map(({ entries }) => entries)),
  };
}

// --- Search -----------------------------------------------------------------

const hasToCheck = ({ check }) => check.length > 0;
const isFiltered = () => view.missing.size > 0 || view.check || view.search.trim() !== '';

/** The filters for what a photo does not have. Some can never be freshened up, they do not count. */
const LACKS = {
  taken: ({ taken }) => !taken,
  tags: ({ tags }) => !tags.length,
  freshened: ({ freshened }) => freshened === false,
  done: ({ done }) => !done,
};

/** A photo is found if it has all words of the search and lacks what is missing. */
function isFound(photo) {
  if (![...view.missing].every((what) => LACKS[what](photo))) return false;
  if (view.check && !hasToCheck(photo)) return false;
  if (!view.search.trim()) return true;
  const { name, note, tags, taken } = photo;
  const text = [titleOf(name), note, ...tags, dateText(taken), dateText(taken, 'long'), dateDigits(taken)]
    .join('\n')
    .toLowerCase();
  const [first, last = first] = taken.split('/').map((day) => day.slice(0, 4));
  return view.search
    .toLowerCase()
    .split(/\s+/)
    .every(
      (word) =>
        text.includes(word) || (/^\d{4}$/.test(word) && taken && first <= word && word <= last),
    );
}

/** A folder has only its name, so it lacks nothing and there is nothing to check. */
const isFolderFound = (folder) =>
  !view.missing.size &&
  !view.check &&
  view.search
    .toLowerCase()
    .split(/\s+/)
    .every((word) => titleOf(folder).toLowerCase().includes(word));

function clearSearch() {
  view.search = '';
  view.missing.clear();
  view.check = false;
  if ($('#search')) $('#search').value = '';
}

/** Photos that are not shown any more must not be changed or deleted with the others. */
function searchChanged() {
  const found = new Set(server.photos.filter(isFound).map(({ name }) => name));
  for (const name of view.selection) if (!found.has(name)) view.selection.delete(name);
}

// --- One photo --------------------------------------------------------------

/** Only where there is another photo. */
const stepButtons = (action, isThere) =>
  [
    ['previous', -1],
    ['next', 1],
  ]
    .filter(([, offset]) => isThere(offset))
    .map(
      ([name, offset]) => `<button class="icon-button step ${name}" data-action="${action}"
        data-value="${offset}" title="${t(name)}" aria-label="${t(name)}">${icon(name)}</button>`,
    )
    .join('');

function viewer(photo) {
  const { master, scans, notes } = photo;
  const busy = isBusy(photo);
  const file = view.file && findFile(photo, view.file);
  const isShown = showsBusy(photo) && (!file || taskOf(photo.name));
  const shown = file ?? master ?? scans[0];
  const isNote = notes.includes(file);
  const locked = busy || file?.pending ? busyText(photo) : '';
  const turned = turnedBy(photo.name, isNote ? file.file : undefined);
  const lockedTurn = turned || canEdit(photo) ? '' : locked;
  const isGone = photo.raws === 'gone';
  const lockedRaws = isGone ? t('raws_needed') : canEdit(photo) ? '' : locked;
  // Possible as soon as it has a name and files of its own.
  const lockedName = shown?.pending || photo.separating ? locked : '';
  const remove = file
    ? iconButton('ask-delete-file', 'delete', t(isNote ? 'delete_note' : 'delete_scan'), '', lockedName)
    : iconButton('ask-delete-photo', 'delete', t('delete_photo'), '', locked);
  const what = isNote ? 'note' : 'photo';
  const canSplit = file && (isNote || scans.length > 1);
  const canSeparate = file && !isNote;
  const [reason] = file ? [] : photo.check.filter((name) => CONFIRMED[name]);
  const confirm = reason
    ? button(`confirm-${reason}`, t(CONFIRMED[reason]), 'text', {
        iconName: 'check',
        attributes: `data-value="${escape(photo.name)}" ${locked ? '' : `title="${t(`check_${reason}_why`)}"`}`,
        reason: locked,
      })
    : '';
  const checkDate =
    photo.check.includes('date') && !file && !view.details
      ? button('details', t('check_date'), 'text', {
          iconName: 'stamp',
          attributes: `title="${t('check_date')}"`,
        })
      : '';
  // What is there for every picture is on the right, so that it always keeps its place.
  const tools = `${confirm}${checkDate}${canSeparate ? iconButton('separate', 'separate', t('separate'), '', locked) : ''}
    ${isNote && server.photos.length > 1 ? iconButton('ask-move-note', 'moveNote', t('move_note'), '', locked || (file.saving ? t('saving') : '')) : ''}
    ${canSplit ? iconButton('split', 'split', t('split'), '', locked) : ''}
    ${master?.crop_mm && !file ? iconButton('edit', 'crop', t('crop'), '', lockedRaws) : ''}
    ${master?.crop_mm && !file ? iconButton('freshen', 'magic', t('freshen'), `aria-pressed="${Boolean(photo.freshened)}"`, lockedRaws) : ''}
    ${iconButton('turn', 'turnLeft', t(`turn_${what}_left`), 'data-value="-90"', lockedTurn)}
    ${iconButton('turn', 'turnRight', t(`turn_${what}_right`), 'data-value="90"', lockedTurn)}`;

  const masterPicture = pictureOf(photo);
  const tile = (entry, label, caption = '', title = '', style = '', overlay = '') =>
    `<button class="tile ${style}" data-action="show" data-value="${escape(entry?.file ?? '')}"
      aria-current="${!view.slot && (file ?? null) === (entry === master ? null : entry)}"
      title="${title}">
      <div>${entry ? previewImage(entry === master ? masterPicture : entry) : ''}
        ${entry?.saving || isReading(entry) || isRaw(photo, entry) ? busyBox() : overlay}</div>
      <span class="caption">${label}${caption ? `<br />${caption}` : ''}</span></button>`;
  const scanTiles = scans.map((scan) => {
    if (scan.used === false)
      return tile(scan, t('scan_n', { n: scan.number }), t('unused'), t('unused_tooltip'), 'unused');
    return tile(scan, t('scan_n', { n: scan.number }), '', isRaw(photo, scan) ? t('busy') : '');
  });
  const addTile = (kind, name, label) =>
    `<button class="tile add" data-action="slot" data-value="${kind}"
      ${lockedBy(kind === 'scan' && whyNoScan(photo))}
      aria-current="${view.slot === kind}">
      <div>${icon(name)}</div><span class="caption">${label}</span></button>`;

  const image = `${shown ? largeImage(shown === master ? masterPicture : shown, { isNote, turned }) : ''}
    ${isShown && !turned ? photoBox(photo, busyText(photo, photo.isWaiting ? 'busy' : 'master_busy')) : isReading(file) ? busyBox(t('reading_back')) : ''}`;
  let title = photo.isWaiting ? t('photo') : escape(shown?.file ?? titleOf(photo.name));
  if (view.slot) title = t(view.slot === 'note' ? 'scan_note' : 'add_scan');

  return `<div class="viewer">
    <div class="toolbar">${iconButton('home', 'back', t('back'))}
      <b>${title}</b><span class="spacer"></span>${view.slot || !shown ? '' : tools}
      ${view.slot ? '' : doneButton('done', Boolean(photo.done), 'aria-keyshortcuts="e"', lockedName)}
      ${view.slot || !scans.length ? '' : pinButton('keep', Boolean(photo.keep_scans), lockedName)}
      ${view.slot || !shown ? '' : iconButton('download', 'download', t('download'), '', lockedName)}
      ${iconButton('details', 'info', t('details_tooltip'), `aria-pressed="${view.details}"`)}
      ${view.slot ? '' : remove}</div>
    <div class="stage">
      ${view.slot ? freePlace(view.slot, masterPicture ?? scans[0]) : image}
      ${stepButtons('step', nextPhoto)}
    </div>
    <div class="strip" data-scroll="strip">
      ${tile(master, t('master'), '', busy ? busyText(photo, 'master_busy') : '', '', showsBusy(photo) ? tileBox(photo, '') : '')}<hr />
      ${scanTiles.join('')}
      ${addTile('scan', isGone ? 'layersClear' : 'add', t(isGone ? 'raws_gone' : 'add_scan'))}<hr />
      ${notes.map((note) => tile(note, t('note_n', { n: note.number }), '', isReading(note) ? t('reading_back') : '')).join('')}
      ${addTile('note', 'note', t('scan_note'))}
    </div>
  </div>`;
}

/** Fills the stage and can be zoomed. */
const largeImage = (shown, { isNote = false, turned = 0 } = {}) =>
  previewImage(
    shown,
    `draggable="false" decoding="sync" data-sharp="${imageUrl(shown, 2000)}"
      data-full="${fullUrl(shown)}" data-file="${escape(shown.file)}"
      data-size="${isNote ? '' : (shown.size_mm ?? '')}" data-saving="${shown.saving || ''}"
      ${uprightStyle({ upright: turned })}`,
  );

// The addresses of the sharper pictures that were shown last. They are there without a delay.
const sharpened = new Map();
function keepSharp(url, image) {
  sharpened.set(url, image);
  if (sharpened.size > 6) sharpened.delete(sharpened.keys().next().value);
}

/** Put the sharper picture into the place of the small one as soon as it is ready. */
async function sharpen() {
  const image = $('#main .stage img[data-sharp]');
  if (!image || image.dataset.isLoading) return;
  const { sharp: url } = image.dataset;
  let next = sharpened.get(url);
  if (!next) {
    image.dataset.isLoading = true;
    next = new Image();
    next.src = url;
    const isLoaded = await next.decode().then(
      () => true,
      () => false,
    );
    if (!isLoaded) return; // an event tells when it is there
    keepSharp(url, next);
  }
  delete image.dataset.sharp;
  image.classList.remove('missing');
  if (!zoom.full || image.src !== zoom.full.src) image.src = url;
}

/** The tile of a picture without a known size gets the right shape. All that come together count as one. */
function learnShape({ dataset, naturalWidth, naturalHeight }) {
  if (!dataset.shape || shapes.has(dataset.shape)) return;
  if (!shapes.isNew) requestAnimationFrame(() => ((shapes.isNew = false), renderMain()));
  shapes.isNew = true;
  shapes.set(dataset.shape, [naturalWidth, naturalHeight]);
}

/** Until its preview is made, a picture is missing. The tiles may not be in the page meanwhile. */
for (const type of ['error', 'load'])
  for (const place of [document, grid])
    place.addEventListener(
      type,
      ({ target }) => {
        if (!target.dataset?.preview) return;
        target.classList.toggle('missing', type === 'error');
        if (type === 'load') learnShape(target);
        if (type !== 'error' || !target.dataset.isReady) return;
        delete target.dataset.isReady;
        target.src = target.src;
      },
      true,
    );

/** Shows how to place the photo again, turned, or the note, and that the scan comes after it. */
const freePlace = (kind, photo) => `<div class="bed"><div class="lay ${kind}">${
  kind === 'note' ? icon('note') : photo ? previewImage(photo) : ''
}</div></div>
  <ol class="steps">${stepItems([kind === 'note' ? 'place_note' : 'place_photo', 'scan'], isRunning() ? 2 : 1)}</ol>`;

const stepItems = (keys, current) =>
  keys
    .map((key, index) => {
      const done = index + 1 < current;
      return `<li class="${done ? 'done' : ''}" ${index + 1 === current ? 'aria-current="step"' : ''}>
        <b>${done ? icon('check') : index + 1}</b>${t(key)}</li>`;
    })
    .join('');

function details(photo) {
  const { master, scans, notes } = photo;
  const file = view.file && findFile(photo, view.file);
  const shown = file ?? master;
  const rows = [];
  const add = (label, value) => rows.push(`<dt>${t(label)}</dt><dd>${value}</dd>`);
  const millimetres = (size) => `${size.map((side) => number(side)).join(' × ')} mm`;
  if (shown) {
    if (shown.scanned) add(shown.imported ? 'imported_on' : 'scanned', date(shown.scanned));
    if (shown.imported && shown.scanner) add('camera', escape(shown.scanner));
    if (shown.camera_setup) add('set_up_on', date(shown.camera_setup));
    if (shown.combined_from) {
      const n = shown.combined_from.length;
      add('combined_from', n === 1 ? t('scan_1') : t('scans', { n }));
    }
    if (!file && shown.crop_mm) add('freshened', t(photo.freshened ? 'yes' : 'no'));
    if (shown.dpi && !shown.no_size) add('resolution', `${[...new Set([shown.dpi].flat())].join(' × ')} dpi`);
    if (shown.color) {
      const gray = shown.color === 'gray' ? [t('color_gray')] : [];
      add('color', [...gray, t('bits', { n: shown.depth })].join(', '));
    }
    if (shown.angle_on_glass !== undefined && !shown.imported) add('on_glass', `${number(shown.angle_on_glass, 1)}°`);
    if (shown.size_mm && !shown.no_size) add('size', millimetres(shown.size_mm));
    if (shown.bytes !== undefined) add('file', megabytes(shown.bytes));
  }
  const unsent = unsaved.find((entry) => nameNow(entry.name) === photo.name && entry.reason)?.reason;
  let title = t('master');
  if (file) title = t(notes.includes(file) ? 'note_n' : 'scan_n', { n: file.number });
  const row = (entry, name) =>
    `<button class="file" data-action="show" data-value="${escape(entry.file)}">
      ${icon(name)}<span>${escape(entry.file)}</span></button>`;
  const name = photo.isWaiting ? '' : titleOf(photo.name);
  const files = `<div class="heading">${t('files')}</div>
    ${master ? row(master, 'image') : ''}${scans.map((scan) => row(scan, 'image')).join('')}
    ${notes.map((note) => row(note, 'note')).join('')}`;
  return `<div class="details" data-scroll="details" data-of="${escape(photo.name)}"
      data-seen="${partsIn(photo.name)}">
    <header>${t('details')}<span class="spacer"></span><span class="saved" role="status" data-saved></span>
      ${iconButton('details', 'close', t('close'))}</header>
    ${unsent ? troubleBox(escape(unsent)) : ''}
    ${input('name', t('name'), name, photo.isWaiting || photo.separating ? busyText(photo) : '')}
    ${dateField('details', dateText(photo.taken), photo)}
    ${tagField(photo.tags)}
    <div><label class="field"><span>${t('note_text')}</span>
      <textarea name="note" placeholder="${t('note_placeholder')}">${escape(photo.note)}</textarea></label>${readTexts(photo)}</div>
    <div class="heading">${title}</div><dl>${rows.join('')}</dl>
    ${photo.isWaiting ? '' : files}
    ${
      photo.sidecar
        ? `<button class="file" data-action="sidecar">${icon('document')}
          <span>${escape(photo.sidecar)}</span>
          ${photo.unreadable ? `<span class="warning" title="${t('unreadable')}">${icon('warning')}</span>` : ''}</button>`
        : ''
    }</div>`;
}

const editor = () => `<div class="viewer">
  <div class="toolbar">${iconButton('edit-cancel', 'close', t('cancel'))}<b>${t('crop')}</b></div>
  <div class="stage" style="margin:14px 20px;overflow:visible"></div>
  <div class="over" data-over></div>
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

const SAME_ANGLE = 0.1; // degrees, what differs less looks the same, as for the app
const SAME_CROP = 0.3; // mm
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
  if (!edit?.size || !stage) return;
  const [width, height] = edit.size;
  const sideways = edit.turn % 180 !== 0;
  const scale = Math.min(
    stage.clientWidth / (sideways ? height : width),
    stage.clientHeight / (sideways ? width : height),
  );
  stage.innerHTML = `<div class="canvas ${sideways ? 'sideways' : ''}" style="width:${width * scale}px;height:${height * scale}px;
      transform:translate(-50%,-50%) rotate(${edit.turn}deg)">
    ${previewImage(edit.image, `data-sharp="${imageUrl(edit.image, 2000)}" style="${placeScan(edit)}"`)}
    <div class="crop">${Object.entries(HANDLES)
      .map(([name, [x, y]]) => `<i data-handle="${name}" style="left:${x}%;top:${y}%"></i>`)
      .join('')}</div></div>`;
  sharpen();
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

// --- A line between two photos ----------------------------------------------

/** If the app finds only one photo in a scan, whoever has asked it draws the line between them. */
function openLine({ name, file, version, line }) {
  const { asked } = view;
  if (asked?.name !== name || asked.file !== file) return false;
  view.asked = null;
  const isElsewhere = view.photo !== name || view.file !== file || view.slot || view.glass;
  if (isElsewhere || view.edit || view.dialog || view.trash) return false;
  // The line ends at the sides of the picture, they are at 0 and 1.
  const points = partInside([line.slice(0, 2), line.slice(2)], { left: 0, top: 0, right: 1, bottom: 1 });
  view.edit = { kind: 'line', file, version, points };
  render();
  return true;
}

const lineEditor = (scan) => `<div class="viewer">
  <div class="toolbar">${iconButton('edit-cancel', 'close', t('cancel'))}<b>${t('separate')}</b></div>
  <div class="stage">${largeImage(scan)}
    <div class="line" role="group" tabindex="0" aria-label="${t('line')}" hidden>
      ${[0, 1].map((end) => `<i role="button" tabindex="0" data-end="${end}" aria-label="${t('line_end')}"></i>`).join('')}
    </div></div>
  <div class="edit">
    <div>${iconButton('line-turn', 'turnRight', t('quarter_right'))}<span class="spacer"></span>
      ${button('edit-cancel', t('cancel'), 'text')}
      ${button('line-save', t('separate_now'), 'filled')}</div>
  </div></div>`;

function showLine(main, photo) {
  if (update(main, `<div class="photo">${lineEditor(findFile(photo, view.edit.file))}</div>`)) {
    const line = $('.line', main);
    line.onpointerdown = dragLine;
    line.onkeydown = lineKey;
    picture().addEventListener('load', placeLine);
  }
  sharpen();
  placePicture();
}

/** Where the whole picture is on the stage, as long as it loads this is not known. */
function sidesOfPicture() {
  const image = picture();
  const { clientWidth, clientHeight } = image.parentElement;
  const isZoomed = zoom.url === image.dataset.full;
  const ratio = isZoomed ? zoom.ratio : ratioOf(image);
  if (!ratio) return null;
  const fit = Math.min(clientWidth, clientHeight * ratio);
  const width = (isZoomed && zoom.width) || fit;
  const height = width / ratio;
  const left = isZoomed ? zoom.x : (clientWidth - width) / 2;
  const top = isZoomed ? zoom.y : (clientHeight - height) / 2;
  return { left, top, width, height, right: left + width, bottom: top + height };
}

/** The part of a line through two points that lies in a rectangle. */
function partInside([[x, y], [otherX, otherY]], { left, top, right, bottom }) {
  const [dx, dy] = [otherX - x, otherY - y];
  let [from, to] = [-Infinity, Infinity];
  for (const [at, step, low, high] of [[x, dx, left, right], [y, dy, top, bottom]]) {
    if (Math.abs(step) < 1e-6) {
      if (at < low || at > high) return null;
      continue;
    }
    const limits = [(low - at) / step, (high - at) / step].sort((a, b) => a - b);
    [from, to] = [Math.max(from, limits[0]), Math.min(to, limits[1])];
  }
  return from < to ? [from, to].map((share) => [x + share * dx, y + share * dy]) : null;
}

/** What is seen of the line, so its ends can be moved also while the picture is larger. */
function seenLine() {
  const sides = sidesOfPicture();
  if (!sides) return null;
  const { clientWidth, clientHeight } = picture().parentElement;
  const { left, top, right, bottom, width, height } = sides;
  const points = view.edit.points.map(([x, y]) => [left + x * width, top + y * height]);
  return partInside(points, {
    left: Math.max(0, left),
    top: Math.max(0, top),
    right: Math.min(clientWidth, right),
    bottom: Math.min(clientHeight, bottom),
  });
}

function placeLine() {
  const line = $('#main .stage > .line');
  if (view.edit?.kind !== 'line' || !line) return;
  const ends = seenLine();
  line.hidden = !ends;
  if (!ends) return;
  const [[x, y], [otherX, otherY]] = ends;
  Object.assign(line.style, {
    left: `${x}px`,
    top: `${y}px`,
    width: `${Math.hypot(otherX - x, otherY - y)}px`,
    transform: `rotate(${Math.atan2(otherY - y, otherX - x)}rad)`,
  });
}

/** Lay the line through two points on the stage, unless one side would be too small for a photo. */
function setLine(points) {
  const sides = sidesOfPicture();
  const ends = partInside(points, sides);
  if (!ends) return false;
  const { left, top, right, bottom, width, height } = sides;
  const [[x, y], [otherX, otherY]] = ends;
  const length = Math.hypot(otherX - x, otherY - y);
  const corners = [[left, top], [right, top], [right, bottom], [left, bottom]];
  const away = corners.map(([a, b]) => ((a - x) * (otherY - y) - (b - y) * (otherX - x)) / length);
  const least = 0.03 * Math.max(width, height);
  if (!(Math.max(...away) > least && Math.min(...away) < -least)) return false;
  const share = (value) => Math.min(1, Math.max(0, value));
  view.edit.points = ends.map(([a, b]) => [share((a - left) / width), share((b - top) / height)]);
  placeLine();
  return true;
}

/** Move the whole line, or only the end with this number. */
const moveLine = (ends, end, dx, dy) =>
  setLine(ends.map(([x, y], n) => (end === undefined || n === Number(end) ? [x + dx, y + dy] : [x, y])));

function dragLine(down) {
  if (down.button) return;
  down.preventDefault();
  down.stopPropagation(); // the picture stays where it is
  const line = down.currentTarget;
  const ends = seenLine();
  if (!ends) return;
  line.setPointerCapture(down.pointerId);
  down.target.focus({ preventScroll: true });
  line.onpointermove = (move) =>
    moveLine(ends, down.target.dataset.end, move.clientX - down.clientX, move.clientY - down.clientY);
  line.onpointerup = line.onpointercancel = () => (line.onpointermove = null);
}

function lineKey(event) {
  const arrows = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
  const step = arrows[event.key];
  if (!step || event.ctrlKey || event.metaKey || event.altKey) return;
  event.preventDefault();
  const [dx, dy] = step.map((value) => value * (event.shiftKey ? 10 : 1));
  const ends = seenLine();
  if (ends) moveLine(ends, event.target.dataset.end, dx, dy);
}

/** Turn the line around its middle, or around that of the picture if it is close to the edge. */
function turnLine() {
  const sides = sidesOfPicture();
  if (!sides) return;
  const { left, top, right, bottom, width, height } = sides;
  const points = view.edit.points.map(([x, y]) => [left + x * width, top + y * height]);
  const [[x, y], [otherX, otherY]] = points;
  const around = ([a, b]) => {
    const [dx, dy] = [(otherX - x) / 2, (otherY - y) / 2];
    return setLine([[a - dy, b + dx], [a + dy, b - dx]]);
  };
  if (!around([(x + otherX) / 2, (y + otherY) / 2])) around([(left + right) / 2, (top + bottom) / 2]);
}

// --- Freshening up ----------------------------------------------------------

const SLIDERS = { brightness: -100, contrast: 0, cast: 0 }; // and where they begin, all end at 100
const UNCHANGED = { brightness: 0, contrast: 0, cast: 0, spot: null };
const HELP = ['cast', 'contrast', 'brightness', 'light'];

const freshenedName = () => view.edit.names[view.edit.index];
const freshenedPhoto = () => server.photos.find(({ name }) => name === freshenedName());
const isGray = () => freshenedPhoto().master?.color === 'gray';

/** Open the editor for photos that get the same settings, or automatically their own ones. */
function startFreshening(names) {
  const chosen = server.photos.filter(({ name }) => names.includes(name));
  const waiting = chosen.filter((photo) => (photo.busy || photo.scans.length) && !canEdit(photo));
  const finished = chosen.filter((photo) => !waiting.includes(photo) && !photo.master?.crop_mm);
  const list = (photos) => photos.map(({ name }) => titleOf(name)).join(', ');
  if (waiting.length) showMessage(t('not_downloaded', { names: list(waiting) }));
  if (finished.length) showMessage(t('message_no_scans', { name: list(finished) }));
  const photos = chosen.filter((photo) => ![...waiting, ...finished].includes(photo));
  if (!photos.length) return;

  const look = { ...UNCHANGED, ...photos.find(({ master }) => master.freshen)?.master.freshen };
  view.edit = {
    kind: 'freshen',
    names: photos.map(({ name }) => name),
    index: 0, // of the photo that is shown
    ...look,
    strength: 100, // of the automatic adjustment in percent, is not stored
    isAutomatic: false, // every photo gets the brightness that suits it
    steps: [{ ...chosenLook(look), strength: 100, isAutomatic: false }], // to undo and redo
    step: 0,
    isComparing: false,
  };
  render();
  followSliders();
}

/** What depends on the values is not in here, or moving a slider would replace them all. */
function freshener() {
  const { names, index, shown, help, picking } = view.edit;
  const n = names.length;
  const slider = (name) => {
    const isPossible = name !== 'cast' || !isGray();
    const reason = isPossible ? (shown ? '' : t('busy')) : t('only_colour');
    const pipette = iconButton('freshen-pick', 'pipette', t('freshen_pick'), `aria-pressed="${picking}"`, reason);
    return `<div class="slider" title="${isPossible ? '' : t('only_colour')}"><label>
      <span>${t(`freshen_${name}`)}</span><output data-of="${name}"></output>
      <input type="range" data-freshen="${name}" min="${SLIDERS[name]}" max="100"
        ${isPossible ? '' : 'disabled'} /></label>${name === 'cast' ? pipette : ''}</div>`;
  };
  const texts = HELP.map(
    (name) => `<p><b>${t(`freshen_help_${name}_title`)}</b> ${t(`freshen_help_${name}`)}</p>`,
  );
  return `<div class="viewer">
    <div class="toolbar">${iconButton('edit-cancel', 'close', t('cancel'))}
      <b>${n > 1 ? t('freshen_photos', { n }) : t('freshen')}</b>
      ${n > 1 ? `<span class="caption">${index + 1}/${n} · ${escape(titleOf(names[index]))}</span>` : ''}
      <span class="spacer"></span>
      ${iconButton('freshen-undo', 'undo', t('undo'))}
      ${iconButton('freshen-redo', 'redo', t('redo'))}
      ${iconButton('freshen-compare', 'eye', t('freshen_compare'))}
      ${iconButton('freshen-help', 'help', t('help'), `aria-expanded="${help}" aria-pressed="${help}"`)}
    </div>
    <div class="freshen ${help ? 'with-help' : ''}">
      <div class="stage ${picking ? 'picking' : ''}">
        ${stepButtons('freshen-step', (offset) => names[index + offset])}
        <div class="over" data-over></div></div>
      ${
        help
          ? `<aside aria-label="${t('help')}" data-scroll="help">${texts.join('')}
            <p><b>${t('freshen_help_doubt_title')}</b> ${t('freshen_help_doubt')}</p></aside>`
          : ''
      }</div>
    <div class="edit">
      <div class="sliders">${Object.keys(SLIDERS).map(slider).join('')}
        <div>
          <div class="automatic">
            ${button('freshen-automatic', t('freshen_automatic'), 'text', {
              iconName: 'magic',
              attributes: `aria-pressed="${view.edit.isAutomatic && n > 1}"`,
            })}
            <label><span>${t('freshen_strength')}</span>
              <input type="range" data-freshen="strength" min="0" max="100" />
              <output data-of="strength"></output></label></div>
          ${button('freshen-original', t('freshen_original'), 'text', { iconName: 'reset' })}</div>
      </div>
      <div><span class="spacer"></span>
        ${button('edit-cancel', t('cancel'), 'text')}
        ${button('freshen-save', n > 1 ? t('save_for', { n }) : t('save'), 'filled')}</div>
    </div></div>`;
}

const chosenLook = ({ brightness, contrast, cast, spot }) => ({
  brightness,
  contrast,
  cast,
  ...(spot && { spot }), // the picked colour
});
const changesPicture = (look) => Object.keys(SLIDERS).some((name) => look[name]);

/** Put the values and the last picture into the editor. */
function showFreshened() {
  const { edit } = view;
  if (edit?.kind !== 'freshen') return;
  for (const slider of $$('[data-freshen]')) {
    const { freshen: name } = slider.dataset;
    const value = name === 'cast' && isGray() ? 0 : edit[name];
    slider.value = value;
    $(`[data-of=${name}]`).textContent = `${number(value)}${name === 'brightness' ? '' : ' %'}`;
  }
  $('[data-action=freshen-automatic]')?.setAttribute('aria-pressed', edit.isAutomatic && edit.names.length > 1);
  const isPossible = {
    undo: edit.step || edit.timer,
    redo: edit.step < edit.steps.length - 1 && !edit.timer,
    compare: changesPicture(edit),
    original: changesPicture(edit) || edit.spot,
  };
  const labels = { undo: t('undo'), redo: t('redo'), compare: t('freshen_compare'), original: '' };
  for (const [name, isEnabled] of Object.entries(isPossible)) {
    const reason = t(name === 'redo' ? 'nothing_to_redo' : 'nothing_changed');
    for (const element of $$(`[data-action=freshen-${name}]`))
      Object.assign(element, { disabled: !isEnabled, title: isEnabled ? labels[name] : reason });
  }
  const stage = $('.freshen .stage');
  const image = edit.isComparing ? edit.original : edit.shown;
  if (stage && image && image.parentElement !== stage) {
    $('img', stage)?.remove();
    stage.prepend(image);
  }
  placePicture();
}

/** The small picture of a photo with these settings, null while the photo is calculated. */
async function loadFreshened(name, look) {
  const values = Object.entries(chosenLook(look));
  const query = new URLSearchParams(
    values.flatMap(([key, value]) => [value].flat().map((one) => [key, one])),
  );
  const image = Object.assign(new Image(), { alt: '', draggable: false, decoding: 'sync' });
  image.src = `api/${photoPath(name)}/freshen.jpg?${query}`;
  try {
    await image.decode();
  } catch {
    return null;
  }
  // For the zoom it is always the same picture, and there is none with more pixels.
  Object.assign(image.dataset, { full: `freshen ${name}`, pixels: image.naturalWidth });
  return image;
}

/** One picture is calculated at a time, then the one for the latest values. */
async function followSliders() {
  const { edit } = view;
  const name = freshenedName();
  const wanted = JSON.stringify([name, chosenLook(edit)]);
  if (edit.isLoading) return;
  if (edit.wanted === wanted) {
    if (!edit.hasFailed) edit.waits = null; // the picture is up to date
    return showTasks();
  }
  edit.waits ??= performance.now();
  setTimeout(showTasks, LATE);
  Object.assign(edit, { isLoading: true, wanted });
  const isChanged = changesPicture(edit);
  const [original, changed] = await Promise.all([
    edit.original ?? loadFreshened(name, UNCHANGED),
    isChanged && loadFreshened(name, edit),
  ]);
  const shown = isChanged ? changed : original;
  edit.isLoading = false;
  if (view.edit !== edit) return;
  edit.hasFailed = !original || !shown;
  if (name === freshenedName()) {
    edit.original = original;
    edit.shown = shown ?? edit.shown;
  }
  render();
  showFreshened(); // also while a slider has the focus, then nothing else is replaced
  followSliders();
}

/**
 * Put in the suggested values of the photo that is shown, as strong as chosen. Returns whether it
 * worked.
 */
async function adjustAutomatically({ onlyBrightness = false } = {}) {
  const { edit } = view;
  const loading = (edit.suggested ??= api('GET', `${photoPath(freshenedName())}/freshen`));
  const suggested = await loading;
  if (view.edit !== edit || edit.suggested !== loading) return false; // another photo is shown
  if (!suggested) {
    edit.suggested = null; // the next try loads it again
    return false;
  }
  if (!onlyBrightness) Object.assign(edit, UNCHANGED, { isAutomatic: true });
  for (const name of onlyBrightness ? ['brightness'] : Object.keys(SLIDERS))
    edit[name] = Math.round((suggested[name] * edit.strength) / 100) || 0; // never -0
  render();
  showFreshened();
  followSliders();
  return true;
}

/** Every finished change of the values is a step. A new one drops what could be redone. */
function remember() {
  const { edit } = view;
  clearTimeout(edit.timer);
  edit.timer = null;
  const { strength, isAutomatic } = edit;
  const step = { ...chosenLook(edit), strength, isAutomatic };
  if (JSON.stringify(step) !== JSON.stringify(edit.steps[edit.step])) {
    edit.step += 1;
    edit.steps = [...edit.steps.slice(0, edit.step), step];
  }
  showFreshened();
}

/** Go back or forward in the steps. */
function goToStep(offset) {
  const { edit } = view;
  remember();
  const step = edit.steps[edit.step + offset];
  if (!step) return;
  edit.step += offset;
  Object.assign(edit, UNCHANGED, step);
  if (edit.isAutomatic) adjustAutomatically({ onlyBrightness: true }); // another photo is shown
  render();
  showFreshened();
  followSliders();
}

const KEYS_PAUSE = 800; // ms, key presses on a slider that follow each other faster are one step

/** A slider was let go, or moved with a key. */
function finishSlider() {
  const { edit } = view;
  if (!edit.isKey) return remember();
  clearTimeout(edit.timer);
  edit.timer = setTimeout(() => view.edit === edit && remember(), KEYS_PAUSE);
  showFreshened();
}

/** Show the original while a button is held down. */
function compare(isComparing) {
  if (view.edit?.kind !== 'freshen' || view.edit.isComparing === isComparing) return;
  view.edit.isComparing = isComparing;
  showFreshened();
}
const canCompare = ({ target }) => target.closest('[data-action=freshen-compare]:enabled');

document.addEventListener('pointerdown', (event) => {
  if (view.edit?.kind !== 'freshen') return;
  view.edit.isKey = false;
  if (view.edit.timer) remember();
  if (canCompare(event) && !event.button) compare(true);
});
for (const type of ['pointerup', 'pointercancel', 'blur'])
  addEventListener(type, () => compare(false));
addEventListener('keyup', ({ key }) => [' ', 'Enter'].includes(key) && compare(false));
// A long touch would open a menu.
document.addEventListener('contextmenu', (event) => canCompare(event) && event.preventDefault());

/** Returns whether the key was used. */
function freshenerKey(event) {
  const key = event.key.toLowerCase();
  view.edit.isKey = true;
  if (event.ctrlKey || event.metaKey) {
    const offset = { z: event.shiftKey ? 1 : -1, y: 1 }[key];
    if (!offset || event.altKey) return false;
    goToStep(offset);
  } else if ([' ', 'enter'].includes(key) && canCompare(event)) compare(true);
  else return false;
  event.preventDefault();
  return true;
}

const TIP = 8; // size of the tip of the pipette on the screen in CSS pixels

/** Take the colour of the place in the picture that was tapped. */
async function pickColour({ clientX, clientY }) {
  const { edit } = view;
  const image = picture();
  if (!edit?.picking || !image) return;
  const { left, top, width, height } = image.getBoundingClientRect();
  const { naturalWidth, naturalHeight } = image;
  const scale = Math.min(width / naturalWidth, height / naturalHeight);
  // The picture lies in the middle of its element.
  const x = (clientX - left - width / 2) / (naturalWidth * scale) + 0.5;
  const y = (clientY - top - height / 2) / (naturalHeight * scale) + 0.5;
  if (Math.min(x, y) < 0 || Math.max(x, y) > 1) return;
  edit.picking = false;
  render();
  const query = new URLSearchParams({ x, y, size: Math.min(1, TIP / (naturalWidth * scale)) });
  const picked = await api('GET', `${photoPath(freshenedName())}/spot?${query}`);
  if (!picked || view.edit !== edit) return;
  Object.assign(edit, picked, { cast: 100 });
  remember();
  followSliders();
}

// --- Zoom -------------------------------------------------------------------

const MAX_ZOOM = 4; // screen pixels per pixel of the file

/**
 * Belongs to the picture with this url. The lengths are in CSS pixels, without a width the whole
 * picture is shown. The size is that of the paper in mm.
 */
const zoom = { url: null, width: null, x: 0, y: 0 };

/** Not while cropping, and not while the browser turns the picture. */
const picture = () =>
  view.edit?.size ? null : $('#main .stage > :is(img:not(.upright), .glass)');
const ratioOf = ({ dataset, naturalWidth, naturalHeight }) =>
  Number(dataset.ratio) || naturalWidth / naturalHeight; // not a number as long as it loads

/** Load the picture with all its pixels. This happens once zooming starts. */
function loadFull() {
  const { dataset } = picture();
  if (zoom.url === dataset.full) return zoom.loading;
  return startZoom(dataset, ratioOf(picture()));
}

function startZoom({ full: url, file, size, saving, pixels }, ratio) {
  if (pixels) {
    const loading = Promise.resolve(); // nothing is missing
    Object.assign(zoom, { url, file, size, saving, ratio, loading, full: null, pixels: Number(pixels) });
    zoom.isLoading = false;
    placePicture();
    return loading;
  }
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
  Object.assign(zoom, { url, file, size, saving, ratio, loading, full: null, pixels: null, isLoading: true });
  loading.then(() => {
    if (zoom.url !== url) return;
    zoom.isLoading = false;
    placePicture();
  });
  zoom.photo = view.photo;
  placePicture();
  return loading;
}

/** The master and the scans of a photo show the same, so one can switch between them. */
const isSameSize = (one, other) => {
  const [sizes, others] = [one, other].map((size) => String(size).split(',').map(Number));
  return sizes.every((side, n) => Math.abs(side - others[n]) < 1); // mm
};
const canKeepZoom = (image) =>
  image?.dataset.size &&
  // It has its file now, or a new master shows the same part of the photo.
  (image.dataset.file !== zoom.file || zoom.saving || isSameSize(image.dataset.size, zoom.size)) &&
  zoom.url &&
  zoom.width &&
  zoom.size &&
  zoom.photo === view.photo;

/** The photo lies in the middle of every scan. It keeps its place and its size on the screen. */
function keepZoom({ dataset }) {
  const [paperWidth, paperHeight] = dataset.size.split(',').map(Number);
  const width = (zoom.width * paperWidth) / parseFloat(zoom.size);
  const ratio = paperWidth / paperHeight;
  zoom.x += (zoom.width - width) / 2;
  zoom.y += (zoom.width / zoom.ratio - width / ratio) / 2;
  zoom.width = width;
  startZoom(dataset, ratio);
}

/** The width with which the whole picture fits, and with one screen pixel per pixel of the file. */
function fitWidth({ clientWidth, clientHeight }) {
  const outline = zoom.url === 'glass' ? 4 : 0;
  return Math.min(clientWidth - outline, (clientHeight - outline) * zoom.ratio);
}
const realWidth = () => zoom.pixels && zoom.pixels / devicePixelRatio;

/** Put the picture where the zoom says. */
function placePicture() {
  const image = picture();
  if (image?.dataset.full !== zoom.url) {
    if (canKeepZoom(image)) return keepZoom(image);
    Object.assign(zoom, { url: null, width: null, full: null });
  }
  if (!image || !zoom.url) return placeLine();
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
  stage.classList.toggle('loading', zoom.isLoading);
  placeLine();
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
  if (!ratioOf(picture())) return;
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
  clearTimeout(tap.timer);
  if (!isOnPicture(event) || !ratioOf(picture())) return;
  if (zoom.width) return zoomTo(null, event);
  const { full: url } = picture().dataset;
  await loadFull();
  if (zoom.pixels && picture()?.dataset.full === url) zoomTo(realWidth(), event);
});

/** One finger or the mouse moves the picture, two fingers zoom it. */
const pointers = new Map();
/** A short touch without moving. It counts once it is clear that it is not a double click. */
const tap = { start: null, timer: null };
$('#main').addEventListener('pointerdown', (event) => {
  if (!isOnPicture(event) || event.button) return;
  event.target.closest('.stage').setPointerCapture(event.pointerId);
  clearTimeout(tap.timer);
  tap.start = pointers.size ? null : event;
  pointers.set(event.pointerId, event);
});
$('#main').addEventListener('pointermove', (event) => {
  const before = pointers.get(event.pointerId);
  if (!before || !picture()) return;
  const other = [...pointers.values()].find(({ pointerId }) => pointerId !== event.pointerId);
  const { start } = tap;
  if (start) {
    if (Math.hypot(event.clientX - start.clientX, event.clientY - start.clientY) < 6) return;
    tap.start = null;
  }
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
  $('#main').addEventListener(type, (event) => {
    pointers.delete(event.pointerId);
    if (tap.start && type === 'pointerup') tap.timer = setTimeout(pickColour, 300, event);
    tap.start = null;
  });

// --- Dates ------------------------------------------------------------------

// A date is "1965", "1965-07" or "1965-07-14", a period has two of them: "1960/1965".

const locale = language === 'de' ? 'de-DE' : 'en-GB';
const monthName = (month, style = 'long') =>
  new Date(2000, month - 1, 1).toLocaleDateString(locale, { month: style });

/** A date the way people write it. The server understands it as well. */
function dateText(date, wanted) {
  const days = date.split('/').filter(Boolean);
  const style = wanted ?? (days.length > 1 ? 'short' : 'long'); // a period has to fit into its field
  const texts = days.map((day) => {
      const [year, month, number] = day.split('-').map(Number);
      if (!month) return String(year);
      const start = number ? (language === 'de' ? `${number}. ` : `${number} `) : '';
      return `${start}${monthName(month, style)} ${year}`;
    });
  return texts.join(texts.every((text) => text.length === 4) ? '–' : ' – ');
}
const dateDigits = (date) =>
  date.replace(/(\d{4})-(\d\d)(?:-(\d\d))?/g, (_, year, month, day) =>
    [day, month, year].filter(Boolean).join('.'),
  );

const FIRST_YEAR = 1800;
const LAST_YEAR = 2099;
const PRECISIONS = ['day', 'month', 'year'];
/** What the calendar shows, from coarse to fine, and how many of them are in a row. */
const LEVELS = { decades: 4, years: 5, months: 3, days: 7 };
const FINEST = { day: 'days', month: 'months', year: 'years' };
const YEARS = 20; // on one page
const lastPicked = { mode: 'year', year: 1960 }; // the next photo is probably similar

const pad = (value) => String(value).padStart(2, '0');
const precisionOf = (date) => ['year', 'month', 'day'][date.split('-').length - 1];
const lastDay = (date) => date + '-12-31'.slice(3 * (date.split('-').length - 1));

/** ``isStamped`` marks a date that comes from the back of the photo, ``suggested`` may be one. */
const dateField = (place, value, { stamped: isStamped, suggested = [] } = {}) => `<div class="field date">
    <label><span>${t('taken')}${isStamped ? `<i title="${t('stamped')}" aria-label="${t('stamped')}">${icon('stamp')}</i>` : ''}</span>
      <input name="taken" value="${escape(view.wrong.taken?.text ?? value)}" title="${escape(value)}" placeholder=" "
        autocomplete="off" /></label>
    ${iconButton('clear-date', 'close', t('clear_date'), `data-value="${place}" tabindex="-1"`)}
    ${iconButton('picker', 'calendar', t('choose_date'), `data-value="${place}"
      aria-expanded="${view.picker?.place === place}"`)}
    ${view.picker?.place === place ? picker() : ''}${
      suggested.length
        ? `<div class="suggested" role="group" aria-label="${t('suggested')}">${suggested
            .map(
              (day) => `<span class="chip"><button data-action="take-date" data-value="${escape(day)}"
                title="${t('suggested')}">${icon('stamp')}${dateText(day)}</button>
                <button data-action="dismiss-date" data-value="${escape(day)}" title="${t('dismiss')}"
                  aria-label="${t('dismiss')}">${icon('close')}</button></span>`,
            )
            .join('')}</div>`
        : ''
    }</div>`;

/** Whether the app looks for a date and a text on a note. */
const isReading = (note) => lasts(`reading ${note?.file}`, Boolean(note?.reading));

/** What was read on the back of a photo and may be wanted as its note. */
function readTexts(photo) {
  const read = photo.notes.filter(({ text }) => text && !photo.note.includes(text));
  if (!read.length) return '';
  const chips = read.map(({ file, text }) => {
    const id = `data-value="${escape(file)}"`;
    return `<span class="chip text"><button data-action="take-text" ${id} title="${t('suggested_text')}">
        ${icon('note')}<span>${escape(text)}</span></button>
      <button data-action="dismiss-text" ${id} title="${t('dismiss')}"
        aria-label="${t('dismiss')}">${icon('close')}</button></span>`;
  });
  return `<div class="suggested" role="group" aria-label="${t('suggested_text')}">${chips.join('')}</div>`;
}

const dismissText = (name, file) =>
  api('DELETE', `${photoPath(name)}/files/${encodeURIComponent(file)}/text`);

const pickerPrecision = ({ mode, side, precision }) => (mode === 'period' ? precision[side] : mode);

/** Show the page of the calendar that belongs to a date, or one to start with. */
function turnTo(date) {
  const { picker: open } = view;
  const [year, month] = date.split('-').map(Number);
  open.year = year || open.year;
  open.month = month || open.month || 1;
  open.level = date ? FINEST[pickerPrecision(open)] : 'years';
  open.focus = null;
}

function openPicker(place, date) {
  const [start = '', end = ''] = date.split('/');
  const mode = end ? 'period' : start ? precisionOf(start) : lastPicked.mode;
  const precision = { start: precisionOf(start || '1'), end: precisionOf(end || start || '1') };
  view.picker = { place, mode, side: 'start', precision, start, end, year: lastPicked.year };
  turnTo(start);
}

/** The cells of the page: value, text and what the screen reader says. */
function pickerCells({ level, year, month }) {
  const range = (length, cell) => Array.from({ length }, (_, n) => cell(n));
  if (level === 'decades') {
    const first = year - ((year - FIRST_YEAR) % 120);
    return range(12, (n) => [String(first + 10 * n), t('decade', { year: first + 10 * n })]);
  }
  if (level === 'years') return range(YEARS, (n) => [year - (year % YEARS) + n].map(String));
  if (level === 'months')
    return range(12, (n) => [`${year}-${pad(n + 1)}`, monthName(n + 1, 'short'), monthName(n + 1)]);
  return range(new Date(year, month, 0).getDate(), (n) => {
    const day = `${year}-${pad(month)}-${pad(n + 1)}`;
    return [day, String(n + 1), dateText(day)];
  });
}

/** An end before the start cannot be chosen. */
const isPossible = (value, level) => {
  const { mode, side, start } = view.picker;
  if (value.slice(0, 4) > LAST_YEAR || value.slice(0, 4) < FIRST_YEAR) return false;
  const last = level === 'decades' ? `${Number(value) + 9}-12-31` : lastDay(value);
  return mode !== 'period' || side === 'start' || !start || last >= start;
};

const whyNot = (value) =>
  value.slice(0, 4) > LAST_YEAR || value.slice(0, 4) < FIRST_YEAR
    ? t('years_only', { first: FIRST_YEAR, last: LAST_YEAR })
    : t('before_start');

function picker() {
  const { mode, side, level, year, month, focus, precision, ...dates } = view.picker;
  const segments = (action, names, chosen, label = (name) => t(`precision_${name}`)) =>
    `<div class="segments" role="radiogroup" style="--n:${names.length}">${names
      .map(
        (name) => `<button role="radio" data-action="${action}" data-value="${name}"
          aria-checked="${name === chosen}">${label(name)}</button>`,
      )
      .join('')}</div>`;
  const sides = ['start', 'end']
    .map(
      (name) => `<button role="tab" class="side" data-action="picker-side" data-value="${name}"
        aria-selected="${name === side}"><span>${t(`period_${name}`)}</span>
        ${dateText(dates[name]) || '–'}</button>`,
    )
    .join('');
  const value = dates[mode === 'period' ? side : 'start'];
  const cells = pickerCells(view.picker);
  const possible = cells.filter(([cell]) => isPossible(cell, level));
  const isChosen = (cell) =>
    level === 'decades' ? value.slice(0, 3) === cell.slice(0, 3) : value.startsWith(cell);
  // One cell can be reached with the tab key, the arrow keys lead to the others.
  const [reachable] =
    possible.find(([cell]) => cell === focus) ??
    possible.find(([cell]) => value && isChosen(cell)) ??
    possible[0] ??
    [];
  const title = {
    decades: () => `${cells[0][0]}–${Number(cells.at(-1)[0]) + 9}`,
    years: () => `${cells[0][0]}–${cells.at(-1)[0]}`,
    months: () => year,
    days: () => `${monthName(month)} ${year}`,
  }[level]();
  const weekdays = Array.from({ length: 7 }, (_, n) =>
    new Date(2001, 0, n + 1).toLocaleDateString(locale, { weekday: 'short' }).slice(0, 2),
  );
  const blank = level === 'days' ? (new Date(year, month - 1, 1).getDay() + 6) % 7 : 0;
  return `<div class="picker" role="group" aria-label="${t('choose_date')}">
    ${segments('picker-mode', [...PRECISIONS, 'period'], mode)}
    ${
      mode === 'period'
        ? `<div class="sides" role="tablist">${sides}</div>
          ${segments('picker-precision', PRECISIONS, precision[side])}`
        : ''
    }
    <div class="page">
      ${iconButton('picker-page', 'previous', t('page_back'), 'data-value="-1"')}
      <button class="button text" data-action="picker-up" ${level === 'decades' ? 'disabled' : ''}>
        ${title}${level === 'decades' ? '' : icon('dropDown')}</button>
      ${iconButton('picker-page', 'next', t('page_next'), 'data-value="1"')}</div>
    <div class="cells ${level}" style="--columns:${LEVELS[level]}">
      ${level === 'days' ? weekdays.map((name) => `<span>${name}</span>`).join('') : ''}
      ${'<i></i>'.repeat(blank)}
      ${cells
        .map(
          ([cell, text = cell, spoken = text]) => `<button class="cell" data-action="picker-choose"
            data-value="${cell}" aria-label="${spoken}" aria-pressed="${Boolean(value) && isChosen(cell)}"
            tabindex="${cell === reachable ? 0 : -1}" ${lockedBy(isPossible(cell, level) ? '' : whyNot(cell))}
            >${text}</button>`,
        )
        .join('')}</div></div>`;
}

/** The date that is a number of cells further. */
function movedDate(level, value, count) {
  const [year, month = 1, day = 1] = value.split('-').map(Number);
  if (level === 'decades') return String(year + 10 * count);
  if (level === 'years') return String(year + count);
  const moved = level === 'months' ? new Date(year, month - 1 + count, 1) : new Date(year, month - 1, day + count);
  const text = `${moved.getFullYear()}-${pad(moved.getMonth() + 1)}`;
  return level === 'months' ? text : `${text}-${pad(moved.getDate())}`;
}

function turnPage(direction) {
  const { picker: open } = view;
  const [year, month] = {
    decades: [open.year + 120 * direction, open.month],
    years: [open.year + YEARS * direction, open.month],
    months: [open.year + direction, open.month],
    days: movedDate('months', `${open.year}-${open.month}`, direction).split('-').map(Number),
  }[open.level];
  if (year >= FIRST_YEAR && year <= LAST_YEAR) Object.assign(open, { year, month, focus: null });
}

function chooseCell(value) {
  const { picker: open } = view;
  const levels = Object.keys(LEVELS);
  [open.year, open.month = 1] = value.split('-').map(Number);
  open.focus = null;
  if (open.level !== FINEST[pickerPrecision(open)]) {
    open.level = levels[levels.indexOf(open.level) + 1];
    return;
  }
  Object.assign(lastPicked, { mode: open.mode, year: open.year });
  if (open.mode !== 'period') {
    open.grab = false;
    return setDate(open.place, value, true);
  }
  open[open.side] = value;
  if (open.side === 'start' && open.end && lastDay(open.end) < value) open.end = '';
  const { place, start, end, side } = open;
  const isDone = Boolean(start && end);
  if (side === 'start' || !start) {
    open.side = side === 'start' ? 'end' : 'start';
    turnTo(open[open.side]);
    if (!open[open.side]) open.level = 'years';
  }
  if (isDone) return setDate(place, `${start}/${end}`, side === 'end');
}

async function setDate(place, date, close, { photo, seen } = { photo: view.photo }) {
  if (close) closePicker();
  delete view.wrong.taken;
  if (place === 'dialog') {
    view.dialog.taken = dateText(date);
    return;
  }
  await savePhoto(photo, { taken: date }, undefined, seen);
}

function closePicker() {
  const { place } = view.picker;
  view.picker = null;
  // The keyboard goes on where the picker was opened.
  if (document.activeElement.matches(':focus-visible') && document.activeElement.closest('.picker'))
    view.returnFocus = `[data-action=picker][data-value=${place}]`;
}

/** Move the keyboard into the picker, or back to its button. */
function focusPicker() {
  const place = view.returnFocus && $(view.returnFocus);
  place?.focus();
  if (place || loaded) view.returnFocus = null; // the folder may still be on its way
  if (!view.picker?.grab) return;
  view.picker.grab = false;
  $('.picker .cell[tabindex="0"]')?.focus();
}

function pickerKey(event) {
  const { picker: open } = view;
  const { key, target } = event;
  if (key === 'Escape') {
    event.preventDefault();
    closePicker();
    return render();
  }
  if (!target.matches('.cell')) return;
  const row = LEVELS[open.level];
  const page = { decades: 12, years: YEARS, months: 12, days: 28 }[open.level];
  const steps = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -row, ArrowDown: row };
  Object.assign(steps, { PageUp: -page, PageDown: page });
  if (!steps[key]) return;
  event.preventDefault();
  const moved = movedDate(open.level, target.dataset.value, steps[key]);
  if (!isPossible(moved, open.level)) return;
  [open.year, open.month = 1] = moved.split('-').map(Number);
  open.focus = moved;
  open.grab = true;
  render();
}

// --- Tags -------------------------------------------------------------------

const tagField = (tags) => `<div class="field tags"><span id="tags-label">${t('tags')}</span>
  <div class="chips">${tags
    .map(
      (tag) => `<span class="chip"><span title="${escape(tag)}">${escape(tag)}</span><button data-action="remove-tag"
        data-value="${escape(tag)}" title="${escape(t('remove_tag', { tag }))}"
        aria-label="${escape(t('remove_tag', { tag }))}">${icon('close')}</button></span>`,
    )
    .join('')}<input name="tag" aria-labelledby="tags-label" autocomplete="off" /></div>
  <div class="suggestions" role="listbox" hidden></div></div>`;

const chosenTags = () => (view.dialog ?? currentPhoto()).tags;
const sameTag = (a) => (b) => a.toLowerCase() === b.toLowerCase();

function setTags(tags) {
  if (view.dialog) {
    view.dialog.tags = tags;
    return render();
  }
  const { name, tags: before } = currentPhoto();
  const saved = savePhoto(name, { tags }); // shown at once, saved one after the other
  render();
  saved.then((result) => {
    const photo = allPhotos().find((other) => other.tags === tags); // it may have another name
    if (result === undefined && photo) photo.tags = before;
    render();
  });
}

/** The tags in all folders, and which one was open when they were asked for. */
const everywhere = { tags: [], folder: null };

/** The first time that tags are typed in a folder. */
async function askForTags() {
  if (everywhere.folder === view.folder) return;
  everywhere.folder = view.folder;
  const found = await api('GET', 'tags', undefined, () => {}); // those of the open folder will do
  if (!found) {
    everywhere.folder = null;
    return;
  }
  everywhere.tags = found.tags;
  const { activeElement: field } = document;
  if (field.name === 'tag' && field.value) suggestTags(field);
}

/** Those of the open folder come first. */
function knownTags() {
  const here = [...new Set(server.photos.flatMap((photo) => photo.tags))];
  return { here, all: [...here, ...everywhere.tags.filter((tag) => !here.some(sameTag(tag)))] };
}

/** Turn what was typed into tags, up to the last comma or everything. */
function finishTags(input, everything = false) {
  const typed = input.value.split(',');
  const rest = everything ? '' : typed.pop();
  if (!typed.length) return;
  const { all } = knownTags();
  const tags = [...chosenTags()];
  for (const text of typed.map((part) => part.trim().replace(/\s+/g, ' ')).filter(Boolean))
    if (!tags.some(sameTag(text))) tags.push(all.find(sameTag(text)) ?? text);
  input.value = rest.trimStart();
  suggestTags(input);
  if (tags.length > chosenTags().length) setTags(tags);
}

/** Offer the tags of other photos, those of the open folder and those that begin with the typed text
 * come first. */
function suggestTags(input) {
  const list = $('.suggestions', input.closest('.tags'));
  const typed = input.value.trim().toLowerCase();
  const { here, all } = knownTags();
  const others = all
    .filter((tag) => typed && tag.toLowerCase().includes(typed) && !chosenTags().includes(tag))
    .sort((a, b) => a.localeCompare(b, language))
    .sort((a, b) => b.toLowerCase().startsWith(typed) - a.toLowerCase().startsWith(typed))
    .sort((a, b) => here.includes(b) - here.includes(a))
    .slice(0, 6);
  list.hidden = !others.length;
  list.innerHTML = others
    .map((tag) => `<button role="option" tabindex="-1" data-tag="${escape(tag)}">${escape(tag)}</button>`)
    .join('');
}

function tagKey(event) {
  const { target: input, key } = event;
  const options = [...$$('.suggestions:not([hidden]) button')];
  const current = options.findIndex((option) => option.ariaSelected === 'true');
  if (key === 'Enter') {
    if (current >= 0) input.value = options[current].dataset.tag;
    finishTags(input, true);
  } else if (key === 'ArrowDown' || key === 'ArrowUp') {
    if (!options.length) return;
    const step = key === 'ArrowDown' ? 1 : -1;
    const next = current < 0 && step < 0 ? options.length - 1 : current + step;
    options.forEach((option, n) => (option.ariaSelected = String(n === next)));
  } else if (key === 'Escape') {
    if (!options.length) return;
    input.value = '';
    suggestTags(input);
  } else if (key === 'Backspace' && !input.value && chosenTags().length) {
    setTags(chosenTags().slice(0, -1));
  } else return;
  event.preventDefault();
}

// The field keeps the focus, so that the next tag can be typed.
document.addEventListener('mousedown', (event) => {
  const option = event.target.closest('.suggestions button');
  if (!option) return;
  event.preventDefault();
  const input = $('[name=tag]', option.closest('.tags'));
  input.value = option.dataset.tag;
  finishTags(input, true);
});

/** Typing is not disturbed, focusout renders again. New tags show at once. */
const isTyping = (element) =>
  element.contains(document.activeElement) &&
  document.activeElement.matches('input:not([name=tag]),textarea');

function renderMain() {
  const main = $('#main');
  if (!isTyping(main)) showMain(main);
  showWrong();
}

function showMain(main) {
  const photo = currentPhoto();
  if (view.edit?.kind === 'freshen' && freshenedPhoto()) {
    document.body.classList.remove('details-open');
    update(main, `<div class="photo">${freshener()}</div>`);
    return showFreshened();
  }
  if (!photo && loaded) Object.assign(view, { photo: null, file: null, edit: null });
  if (view.glass && !view.edit) {
    document.body.classList.remove('details-open');
    update(main, largeGlass());
    showHatched();
    showProgress();
    if (!picture()) return; // it comes as soon as the mouse button is up
    loadFull(); // it has a size only with the zoom
    return placePicture();
  }
  if (view.trash) {
    document.body.classList.remove('details-open');
    return update(main, trashView());
  }
  if (photo && view.file && !findFile(photo, view.file)) view.file = null;
  if (photo && view.edit?.kind === 'line' && !findFile(photo, view.edit.file)) view.edit = null;
  const showDetails = Boolean(photo && view.details && !view.edit);
  document.body.classList.toggle('details-open', showDetails);
  if (!photo) {
    showOverview(main);
  } else if (view.edit?.kind === 'line') {
    showLine(main, photo);
  } else if (view.edit) {
    if (update(main, `<div class="photo">${editor()}</div>`)) drawCanvas();
  } else {
    update(
      main,
      `<div class="photo ${showDetails ? 'with-details' : ''}">${viewer(photo)}
        ${showDetails ? details(photo) : ''}</div>`,
    );
    sharpen();
    placePicture();
  }
}

// --- Dialogs and messages ---------------------------------------------------

function settingsDialog() {
  const { settings, scanner } = server;
  const { buttons, streaks } = settings.scanner_settings ?? {};
  const options = (keys, label) => keys.map((key) => [key, label(key)]);
  const buttonSelects = (settings.capabilities?.buttons ?? []).map((name) =>
    select(
      `button-${name}`,
      t('button_n', { n: name }),
      options(ACTIONS, (key) => t(`action_${key}`)),
      buttons[name],
    ),
  );
  const noButtons = scanner.current ? [['none', t('action_none')]] : [];
  const areas = streaks?.map((area) => area.join('–')).join(', ');
  const setup = scanner.light
    ? `${t('setup_last', { date: date(scanner.light) })}
      ${areas ? t('streaks_at', { areas }) : t(streaks ? 'no_streaks' : 'not_marked')}.`
    : scanner.current
      ? t('setup_never')
      : escape(notReady());
  return `<div class="dialog wide" role="dialog" tabindex="-1" aria-label="${t('settings')}" data-scroll="settings"><h2>${t('settings')}</h2>
    <div class="heading" style="margin-top:0">${t('scan_files')}</div>
    <div class="columns">${input('prefix', t('prefix'), settings.prefix)}
      ${select('digits', t('digits'), options([3, 4, 5], String), settings.digits)}</div>
    <div class="columns">${select(
      'file_format',
      t('file_format'),
      options(['tiff', 'tiff-zlib', 'png'], (key) => t(`file_format_${key}`)),
      settings.file_format,
    )}
    ${select('margin', t('margin'), options([3, 5, 10], (n) => t('mm', { n })), settings.margin)}</div>
    <div class="heading">${t('scanning')}</div>
    ${select(
      'scan_button',
      t('scan_button'),
      options(['auto', 'photo'], (key) => t(`action_${key}`)),
      settings.scan_button,
    )}
    ${
      buttonSelects.length
        ? `<div class="columns">${buttonSelects.join('')}</div>`
        : scannerSelect('button', t('buttons'), noButtons, 'none', t('no_buttons'))
    }
    ${toggle('sound', t('sound'), settings.sound, 'toggle-sound')}
    <div class="heading">${t('light_and_streaks')}</div>
    <div class="light"><div class="caption">${setup}</div>
      ${button('setup', t('setup'), 'outlined')}</div>
    <div class="actions">${button('close-dialog', t('done'), 'text')}</div></div>`;
}

/** Three steps with a white sheet: place it, scan it, mark the streaks. */
function setupDialog({ step: current, measured, streaks = [] }) {
  const steps = stepItems(['place_sheet', 'scan', 'mark_streaks'], current);
  const sides = ['streaks_from', 'streaks_to'];
  const place = (index, side) => `data-area="${index}" data-side="${side}"`;
  const handles = streaks.map(
    (_, index) => `<div class="marked" data-marked="${index}"></div>
      ${sides
        .map(
          (key, side) => `<button class="handle" role="slider" ${place(index, side)}
            aria-label="${t(key)}" aria-valuemin="0" aria-valuemax="${edge()}"></button>`,
        )
        .join('')}`,
  );
  const rows = streaks.map(
    (_, index) => `<div class="area">
      ${sides
        .map(
          (key, side) => `<label class="field"><span>${t(key)}</span>
            <input type="number" min="0" max="${edge()}" ${place(index, side)} /></label>`,
        )
        .join('')}
      ${iconButton('remove-area', 'delete', t('remove_area'), `data-value="${index}"`)}</div>`,
  );
  const content = {
    1: () => `<div class="place" role="img" aria-label="${t('place_sheet_text')}"><i></i></div>`,
    2: () => `<div class="sheet"><div data-live></div></div>
      ${scanProgress}`,
    3: () => `<div class="sheet"><img alt="${t('high_contrast')}"
        src="api/setup/sheet.png?v=${encodeURIComponent(measured)}" />
        ${handles.join('')}<div class="marked" data-marked="new" hidden></div></div>
      <div class="ruler">${Array.from({ length: Math.ceil(glass().width / 50) }, (_, n) => n * 50)
        .map((mm) => `<span style="left:${(mm / glass().width) * 100}%">${mm}</span>`)
        .join('')}</div>
      <div class="areas">${rows.join('')}</div>
      ${button('add-area', t('add_area'), 'text', {
        iconName: 'add',
        reason: freePlaceForArea() ? '' : t('no_free_place'),
      })}`,
  }[current]();
  const next = {
    1: button('scan-sheet', t('scan_sheet'), 'filled', { iconName: 'scanner' }),
    2: '',
    3: button('save-setup', t('save'), 'filled'),
  }[current];
  return `<div class="dialog steady" role="dialog" tabindex="-1" aria-label="${t('setup')}"><h2>${t('setup')}</h2>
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
    Object.assign(view.dialog, { step: 3, measured, streaks });
  }
}

/** Show the marked areas in the dialog and on the glass. */
function showStreaks() {
  const { step: current, streaks } = view.dialog ?? {};
  if (current !== 3 || !$('.sheet')) return;
  streaks.forEach((area, index) => {
    const marked = $(`[data-marked="${index}"]`);
    if (marked) marked.style = between(area);
  });
  for (const element of $$('[data-area]')) {
    const { area, side } = element.dataset;
    const value = streaks[area]?.[side];
    if (value === undefined) continue; // is about to be removed
    if (element.matches('input')) {
      if (element !== document.activeElement) element.value = value;
    } else {
      element.style.left = `${(value / glass().width) * 100}%`;
      element.setAttribute('aria-valuenow', value);
    }
  }
  showHatched();
}

/** Move one end of an area. It may lie over others until ``joinAreas``. */
function moveStreak(index, side, value) {
  const area = view.dialog.streaks[index];
  const mm = Math.round(value);
  if (side === 0) area[0] = Math.max(0, Math.min(area[1] - 1, mm));
  else area[1] = Math.min(edge(), Math.max(area[0] + 1, mm));
  showStreaks();
}

/** Areas that touch or overlap become one. The focus stays on the handle that was used. */
function joinAreas() {
  const { dialog } = view;
  const handle = document.activeElement.closest('.handle');
  const { area: used, side } = handle?.dataset ?? {};
  const [from] = dialog.streaks[used] ?? [];
  const joined = [];
  for (const [start, end] of dialog.streaks.toSorted((a, b) => a[0] - b[0])) {
    const last = joined.at(-1);
    if (last && start <= last[1]) last[1] = Math.max(last[1], end);
    else joined.push([start, end]);
  }
  dialog.streaks = joined;
  render();
  if (used === undefined) return;
  const now = joined.findIndex(([start, end]) => start <= from && from < end);
  $(`button[data-area="${now}"][data-side="${side}"]`)?.focus();
}

/** The middle of the widest place without an area, for a new one. */
function freePlaceForArea() {
  const { streaks = [] } = view.dialog;
  const starts = [0, ...streaks.map(([, to]) => to)];
  const ends = [...streaks.map(([from]) => from), edge()];
  const gaps = starts.map((start, index) => [start, ends[index]]);
  const [from, to] = gaps.reduce((a, b) => (b[1] - b[0] > a[1] - a[0] ? b : a));
  if (to - from < 3) return null; // it would touch the others
  const width = Math.min(10, to - from - 2);
  const start = Math.round((from + to - width) / 2);
  return [start, start + width];
}

/** Draw a new area over a free place in the picture. */
function drawArea(event) {
  const sheet = event.target.closest('.sheet');
  const { left, width } = sheet.getBoundingClientRect();
  const { dialog } = view;
  const at = ({ clientX }) =>
    Math.min(edge(), Math.max(0, Math.round(((clientX - left) / width) * glass().width)));
  const begin = at(event);
  if (dialog.streaks.some(([from, to]) => from <= begin && begin <= to)) return;
  event.preventDefault();
  sheet.setPointerCapture(event.pointerId);
  const drawn = $('[data-marked=new]');
  let area = null;
  sheet.onpointermove = (move) => {
    area = [begin, at(move)].sort((a, b) => a - b);
    drawn.hidden = area[0] === area[1];
    drawn.style = between(area);
  };
  sheet.onpointerup = sheet.onpointercancel = ({ type }) => {
    sheet.onpointermove = sheet.onpointerup = sheet.onpointercancel = null;
    const isDrawn = type === 'pointerup' && area && area[0] < area[1];
    drawn.hidden = true;
    if (isDrawn) dialog.streaks.push(area);
    if (isDrawn) setTimeout(joinAreas); // after the click, before that nothing is replaced
  };
}

const confirmDialog = ({ title, text, warning, action, label = t('delete') }) =>
  `<div class="dialog small" role="alertdialog" tabindex="-1" aria-label="${escape(title)}">
    <h2>${escape(title)}</h2>${text ? `<p>${escape(text)}</p>` : ''}
    ${warning ? troubleBox(escape(warning)) : ''}
    <div class="actions">${button('close-dialog', t('cancel'), 'text')}
      ${action === 'merge' ? button(action, t('combine'), 'text') : button(action, label, 'text danger')}
    </div></div>`;

const describeDialog = () =>
  `<div class="dialog small steady" role="dialog" tabindex="-1" aria-label="${t('describe')}">
    <h2>${view.dialog.names.length > 1 ? t('describe_photos', { n: view.dialog.names.length }) : t('describe_photo')}</h2>
    ${dateField('dialog', '')}
    <div class="caption replaces" data-replaces hidden></div>
    ${tagField(view.dialog.tags)}
    <label class="field"><span>${t('note_text')}</span><textarea name="note"></textarea></label>
    <div class="actions">${button('close-dialog', t('cancel'), 'text')}
      ${button('describe', t('save'), 'filled')}</div></div>`;

/** The network is searched as long as this is open. */
function networkDialog({ found, address, isAdding }) {
  const added = (server.scanner.scanners ?? []).filter(({ network }) => network);
  const row = ({ label, location, host }, tools, note = '') =>
    `<li><div>${escape(label)}<div class="caption">
      ${[escape(location), host, note].filter(Boolean).join(' · ')}</div></div>${tools}</li>`;
  const waitsFor = (one) => ([null, one].includes(isAdding) ? '' : t('connecting_to_address'));
  const others = found
    .filter(({ url }) => !added.some(({ network }) => network.url === url))
    .map((scanner) => {
      const attributes = `data-value="${escape(scanner.url)}"`;
      const note = scanner.has_flatbed ? '' : t('no_flatbed');
      const reason = note || waitsFor(scanner.url);
      return row(scanner, button('add-scanner', t('add'), 'outlined', { attributes, reason }), note);
    });
  const known = added.map(({ id, network, answers }) => {
    const attributes = `data-value="${id}"`;
    const note = answers ? '' : t('unreachable');
    return row(network, button('remove-scanner', t('remove'), 'text danger', { attributes }), note);
  });
  const title = t('add_network_scanner');
  return `<div class="dialog steady" role="dialog" tabindex="-1" aria-label="${title}" data-scroll="network"><h2>${title}</h2>
    <div class="address">
      <div class="field"><label><span>${t('address')}</span>
        <input name="address" autocomplete="off" autocapitalize="off" spellcheck="false" /></label></div>
      ${button('add-address', t('add'), 'filled', {
        reason: waitsFor(address),
      })}</div>
    <div class="caption searching">${t('searching_network')}</div>
    ${endlessBar}
    <ul class="scanners">${others.join('')}</ul>
    ${known.length ? `<div class="heading">${t('added')}</div>` : ''}
    <ul class="scanners">${known.join('')}</ul>
    <div class="actions">${button('close-dialog', t('done'), 'text')}</div></div>`;
}

function searchNetwork() {
  const { dialog } = view;
  dialog.socket = openSocket('network');
  dialog.socket.onmessage = ({ data }) => {
    dialog.found = JSON.parse(data);
    renderDialog();
  };
  dialog.socket.onclose = () => setTimeout(() => view.dialog === dialog && searchNetwork(), 2000);
}

async function addScanner(address, onError) {
  const { dialog } = view;
  dialog.isAdding = address; // the others have to wait
  render();
  const isAdded = (await api('POST', 'network', { address }, onError)) !== undefined;
  dialog.isAdding = null;
  return isAdded;
}

const sidecarDialog = ({ title, text }) =>
  `<div class="dialog" role="dialog" tabindex="-1" aria-label="${escape(title)}"><h2>${escape(title)}</h2>
    <pre>${escape(text)}</pre>
    <div class="actions">${button('close-dialog', t('close'), 'text')}</div></div>`;

function renderDialog() {
  const { dialog } = view;
  if (dialog?.kind === 'describe' && isTyping($('#dialog'))) return;
  const kinds = {
    settings: settingsDialog,
    setup: setupDialog,
    confirm: confirmDialog,
    describe: describeDialog,
    network: networkDialog,
    cameras: camerasDialog,
    sidecar: sidecarDialog,
    folder: folderDialog,
    move: moveDialog,
    note: moveNoteDialog,
  };
  update($('#dialog'), dialog ? `<div class="scrim">${kinds[dialog.kind](dialog)}</div>` : '');
  showProgress();
  showLive();
  for (const name of { describe: ['taken', 'note'], network: ['address'] }[dialog?.kind] ?? []) {
    const field = $(`#dialog [name=${name}]`);
    if (field && field !== document.activeElement) field.value = dialog[name];
  }
  showReplaced();
  const first = $('#dialog :is([name=title], [name=taken])');
  if (first && !dialog.isReady) {
    dialog.isReady = true;
    first.focus();
    first.select(); // typing replaces the suggestion
  }
  showWrong();
  showStreaks();
  showMore();
  keepFocusIn($('#dialog .dialog'));
}

/** A line above the buttons tells that there is more to see below. */
function showMore() {
  const dialog = $('#dialog .dialog');
  const below = dialog && dialog.scrollHeight - dialog.clientHeight - dialog.scrollTop;
  dialog?.classList.toggle('has-more', below > 1);
}
addEventListener('resize', showMore);
document.addEventListener('scroll', ({ target }) => target.matches?.('.dialog') && showMore(), true);

let leaveTo; // brings the focus back to where it was before the dialog

/** What lies behind a dialog cannot be reached as long as it is open. */
function keepFocusIn(dialog) {
  if (dialog && leaveTo === undefined) leaveTo = rememberFocus(document.body);
  for (const area of ['#top', '#side', '#main']) $(area).inert = Boolean(dialog);
  if (!dialog) {
    leaveTo?.(document.body);
    leaveTo = undefined;
  } else if (!$('#dialog').contains(document.activeElement)) {
    const cancel = $('[data-action=close-dialog]', dialog);
    const isQuestion = dialog.matches('[role=alertdialog]');
    (isQuestion ? cancel : dialog).focus({ preventScroll: true });
  }
}

/** Tell how many photos lose the date that they have. */
function showReplaced() {
  const place = $('#dialog [data-replaces]');
  if (!place) return;
  const { names, taken } = view.dialog;
  const n = server.photos.filter((photo) => names.includes(photo.name) && photo.taken).length;
  place.hidden = !n || !taken.trim();
  place.textContent = t(n === 1 ? 'replaces_date' : 'replaces_dates', { n });
}

const READING = 80; // ms for every letter

/**
 * A new message takes the place of the last one of its kind, only those with an undo button stay.
 * They stay for as long as it takes to read them, and while the mouse or the keyboard is there.
 */
function showMessage(text, { undo, again = '', isError = false } = {}) {
  const message = document.createElement('div');
  message.innerHTML = `<span>${escape(text)}</span>
    ${undo ? button('undo', t('undo'), 'text', { attributes: `data-value="${escape(undo)}"` }) : ''}
    ${
      again
        ? button('edit-again', t('open_again'), 'text', { attributes: `data-value="${again}"` }) +
          iconButton('drop-offer', 'close', t('close'), `data-value="${again}"`)
        : ''
    }`;
  const kind = isError ? 'error' : 'text';
  Object.assign(message.dataset, { undo: undo ?? '', kind, again });
  if (!undo && !again) $(`#snackbar [data-undo=""][data-again=""][data-kind=${kind}]`)?.remove();
  $('#snackbar').append(message);
  if (again) return; // or what was set would be lost
  const leave = () => {
    if (message.matches(':hover, :focus-within')) return setTimeout(leave, 1000);
    message.remove();
    followUpdate();
  };
  setTimeout(leave, Math.max(undo || isError ? 10000 : 5000, text.length * READING));
}

/** Stays until there is a connection again. */
function showOffline() {
  const message = document.createElement('div');
  message.id = 'offline';
  message.textContent = t('connection_lost');
  $('#snackbar').append(message);
}

/** What was deleted is back or gone forever. */
const removeUndo = (key) => $(`#snackbar [data-undo="${CSS.escape(key)}"]`)?.remove();

/** Close the dialog at once, the answer of the server may take a while. */
function leaveDialog() {
  view.dialog = null;
  renderDialog();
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
  document.title = view.folder ? `${titleOf(view.folder)} – ${t('title')}` : t('title');
  renderTop();
  renderSide();
  renderMain();
  renderDialog();
  showLive();
  focusPicker();
  if (loaded) updateAddress();
  tellOpen();
  followUpdate();
  showTasks();
}

// --- Address ----------------------------------------------------------------

/**
 * Every place has an address, for example
 * ?folder=Oma/Album+1&search=rome&without=tags#foto-0001/foto-0001-2.tif.
 */
function addressFolder() {
  const folder = new URLSearchParams(location.search).get('folder');
  return folder ?? (location.hash ? '' : null);
}

/** Open what the address says about the folder that is shown. */
function followAddress() {
  const query = new URLSearchParams(location.search);
  view.search = query.get('search') ?? '';
  const missing = (query.get('without') ?? '').split(',');
  view.missing = new Set(missing.filter((what) => what in LACKS));
  view.check = query.has('check');
  if ($('#search')) $('#search').value = view.search;
  const [name, file] = location.hash.slice(1).split('/').map(decodeURIComponent);
  open(name ? inside(view.folder, name) : null, file ?? null);
  view.glass = query.has('glass');
  if (!query.has('trash')) view.trash = null;
  else if (!view.trash) openTrash();
}

function updateAddress(isCorrection = false) {
  const { folder } = view;
  const [photo, file] = isWaiting(view.photo) ? [] : [view.photo, view.file]; // it has no name yet
  const names = [photo && titleOf(photo), file].filter(Boolean);
  const hash = photo ? `#${names.map(encodeURIComponent).join('/')}` : '';
  const query = new URLSearchParams({ folder });
  if (view.search.trim()) query.set('search', view.search.trim());
  if (view.missing.size) query.set('without', [...view.missing].join());
  if (view.check) query.set('check', '');
  if (view.glass) query.set('glass', '');
  if (view.trash) query.set('trash', '');
  const search = `?${query}`;
  if (hash === location.hash && search === location.search) return;
  // The back button leads from a photo to the overview, not through all photos seen before.
  const before = addressFolder();
  const isNew =
    Boolean(hash) !== Boolean(location.hash) ||
    view.glass !== new URLSearchParams(location.search).has('glass') ||
    Boolean(view.trash) !== new URLSearchParams(location.search).has('trash') ||
    (before !== null && before !== folder);
  history[isNew && !isCorrection ? 'pushState' : 'replaceState'](
    null,
    '',
    location.pathname + search + hash,
  );
}

addEventListener('popstate', () => {
  const folder = addressFolder() ?? '';
  if (folder === view.folder) followAddress();
  else {
    show(folder, true);
    if (!isDestination()) scanTo(folder);
  }
  render();
});

// --- Actions ----------------------------------------------------------------

function saveSettings(change) {
  const { label, estimates, capabilities, scanner_settings, ...settings } = structuredClone(
    server.settings,
  );
  change(settings);
  return showSettings(settings, api('PUT', 'settings', settings));
}

function saveScannerSettings(change) {
  const settings = structuredClone(server.settings.scanner_settings);
  change(settings);
  return showSettings({ scanner_settings: settings }, api('PUT', 'scanner/settings', settings));
}

/** A switch moves at once, and back if this is refused. */
async function showSettings(settings, saving) {
  const before = server.settings;
  const shown = (server.settings = { ...before, ...settings });
  render();
  const answer = await saving;
  if (answer === undefined && server.settings === shown) server.settings = before;
  return answer;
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
  // Whoever has opened a photo with the keyboard goes on with it, also after going back.
  if (name && !view.photo) view.isByKey = document.activeElement.matches(':focus-visible');
  const left = !name && view.photo;
  if (view.isByKey && (name || left))
    view.returnFocus = name ? '#main' : `.open[data-value="${CSS.escape(left)}"]`;
  if (view.photo) view.seen = view.photo;
  if (name && !(view.photo && view.order.includes(name))) {
    view.order = inView().map((photo) => photo.name);
    if (!view.order.includes(name)) {
      const photos = server.photos.filter((photo) => photo.name === name || isFound(photo));
      view.order = isWaiting(name) ? [name] : photos.map((photo) => photo.name);
    }
  }
  Object.assign(view, { photo: name, file, glass: false, trash: null });
  Object.assign(view, { edit: null, picker: null, wrong: {} });
  leaveReview();
}

function leaveReview() {
  if (view.review) view.selection.clear();
  view.review = null;
}

function openTrash() {
  open(null);
  view.selection.clear();
  view.trash = [];
  loadTrash();
}

/** The next photo that is still there. Dates may be entered for one after the other this way. */
function nextPhoto(offset) {
  const { order, photo } = view;
  const from = order.indexOf(photo);
  const others = offset > 0 ? order.slice(from + 1) : order.slice(0, from).reverse();
  // Going on leads to what is still to be done, going back to all that were there.
  const isLeft = ({ done }) => !(offset > 0 && view.missing.has('done') && done);
  const there = new Set(allPhotos().filter(isLeft).map(({ name }) => name));
  return others.find((name) => there.has(name));
}

/**
 * Download the photos as JPG files, the browser asks where to save them if it is set so. It lasts
 * until the app has made all of them.
 */
async function download(names) {
  const photos = server.photos.filter(({ name }) => names.includes(name));
  const isReady = ({ master, busy }) => master || !busy;
  const missing = photos.filter((photo) => !isReady(photo)).map(({ name }) => name);
  if (missing.length)
    showMessage(t('not_downloaded', { names: missing.map(titleOf).join(', ') }));
  const ready = photos.filter(isReady).map(({ name }) => ['name', name]);
  if (!ready.length) return;
  const link = document.createElement('a');
  const mark = `${Date.now()}-${Math.random()}`;
  const query = new URLSearchParams([...ready, ['mark', mark]]);
  Object.assign(link, { href: `api/download?${query}`, download: '' });
  link.click();
  const state = { done: 0, total: ready.length, begun: performance.now() };
  await new Promise((end) => downloads.set(mark, { ...state, end }));
  downloads.delete(mark);
}

const actions = {
  theme() {
    setTheme(otherTheme());
    localStorage.setItem('theme', document.documentElement.dataset.theme);
  },
  settings: () => (view.dialog = { kind: 'settings' }),
  'close-dialog'() {
    const { kind, step: current, socket, isOld, back = null } = view.dialog;
    Object.assign(view, { dialog: back, picker: null, wrong: {} });
    socket?.close();
    if (kind === 'folder' && !back)
      view.returnFocus = isOld ? '[data-action=menu][data-value=folder]' : '[data-action=ask-folder]';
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
  network() {
    view.dialog = { kind: 'network', found: [], address: '', isAdding: null };
    searchNetwork();
  },
  'add-scanner': (address) => addScanner(address),
  async 'add-address'() {
    const { dialog } = view;
    if (dialog.isAdding || !dialog.address.trim()) return;
    delete view.wrong.address;
    if (await addScanner(dialog.address, refuse('address', dialog.address))) {
      dialog.address = '';
      const field = $('[name=address]');
      if (field) field.value = '';
    }
  },
  'remove-scanner': (id) => api('DELETE', `network/${id}`),
  import() {
    const target = importTarget();
    if (target && !target.reason) imports.choose(target.request);
  },
  'import-again': () => imports.again(),
  'import-forget': () => imports.forget(),
  'import-resend': () => imports.resend(),
  'import-drop': () => imports.drop(),
  cameras: () => (view.dialog = { kind: 'cameras' }),
  'import-sheet': chooseSheet,
  async 'save-camera'() {
    if ((await api('PUT', 'cameras/sheet')) !== undefined) view.dialog = null;
  },
  'toggle-camera'(id) {
    const { on } = server.scanner.cameras.find((one) => one.id === id);
    return api('PUT', `cameras/${id}`, { on: !on });
  },
  async 'scan-sheet'() {
    view.dialog = { kind: 'setup', step: 2 };
    const accepted = await api('POST', 'scans', { kind: 'setup' });
    if (accepted === undefined) view.dialog = { kind: 'setup', step: 1 };
  },
  'save-setup': () => saveSetup(view.dialog.streaks),
  'save-no-streaks': () => saveSetup([]),
  'add-area'() {
    const area = freePlaceForArea();
    if (area) view.dialog.streaks = [...view.dialog.streaks, area].sort((a, b) => a[0] - b[0]);
  },
  'remove-area'(index) {
    view.dialog.streaks = view.dialog.streaks.filter((_, other) => other !== Number(index));
  },
  'note-for': (photo) => api('PUT', 'scans/note', { photo }),
  async scan() {
    const { photo, folder } = view;
    const request = { kind: server.settings.scan_button, folder };
    if (photo) Object.assign(request, { kind: 'scan', photo });
    if (view.kind === 'note') Object.assign(request, { kind: 'note', photo: photo ?? server.noted });
    if (isWaiting(photo)) Object.assign(request, { photo: null, scan: captureOf(photo) });
    else if (request.kind === 'note' && !request.photo) request.scan = server.noted_scan;
    view.isAsking = true;
    render();
    const stop = waitForDrive();
    await api('POST', 'scans', request);
    stop();
    view.isAsking = false;
    render();
  },
  stop: () => api('DELETE', 'scans'),
  slot(kind) {
    view.file = null;
    chooseSlot(kind);
  },

  folder: (folder) => goTo(folder),
  'scan-anyway': (question) => api('POST', 'scans/anyway', { question }),
  'drop-question': (question) => api('DELETE', `scans/question?${new URLSearchParams({ question })}`),
  'ask-library'() {
    const { waiting: n } = server.scanner;
    if (!n) return actions['use-library']();
    const text = t(n === 1 ? 'photos_wait_one' : 'photos_wait', { n });
    view.dialog = { kind: 'confirm', title: `${t('use_folder')}?`, text, action: 'use-library', label: t('use_folder') };
  },
  'use-library'() {
    view.dialog = null;
    return api('PUT', 'folder/usual');
  },
  'save-here': (gone) => api('PUT', 'scans/waiting', { gone, folder: view.folder }),
  'scan-here': () => scanTo(view.folder),
  menu: (name) => (view.menu = name === view.menu ? null : name),
  sort(key) {
    if (document.activeElement.matches(':focus-visible'))
      view.returnFocus = '[data-action=menu][data-value=sort]';
    if (key !== sorting().key) sortBy(key, SORTS[key]);
  },
  reverse() {
    const { key, direction } = sorting();
    sortBy(key, direction === 'up' ? 'down' : 'up');
  },
  'ask-rename-folder'() {
    view.dialog = { kind: 'folder', title: titleOf(view.folder), isOld: true };
  },
  async 'rename-folder'() {
    const { title } = view.dialog;
    view.wrong = {};
    const body = { folder: view.folder, title };
    const done =
      hasName('title', title) && (await api('PATCH', 'folders', body, refuse('title', title)));
    if (!done) return (view.dialog.isReady = false);
    view.dialog = null;
  },
  'delete-folder': () =>
    api('DELETE', `folders?${new URLSearchParams({ folder: view.folder })}`),
  'ask-folder'() {
    const back = view.dialog; // it is asked for while photos are moved
    const { folder, folders } = back ?? { folder: view.folder, folders: server.folders };
    view.dialog = { kind: 'folder', folder, title: freeTitle(folders), back };
  },
  async 'make-folder'() {
    const { folder, title, back } = view.dialog;
    view.wrong = {};
    const body = { folder, name: title };
    const made =
      hasName('title', title) && (await api('POST', 'folders', body, refuse('title', title)));
    if (!made) return (view.dialog.isReady = false); // the name is selected again
    view.dialog = back;
    await (back ? browse(back, made.folder) : goTo(made.folder));
  },

  open(name, event) {
    if (view.selection.size) actions.pick(name, event);
    else open(name);
  },
  pick(name, { shiftKey } = {}) {
    const photos = server.photos.filter(view.review ? canLoseRaws : isFound);
    const [from, to] = [view.anchor, name].map((one) => photos.findIndex((photo) => photo.name === one));
    if (shiftKey && view.selection.size && from >= 0) {
      const range = photos.slice(Math.min(from, to), Math.max(from, to) + 1);
      const isMeant = (photo) => !view.review || photo.name === name || !hasOriginal(photo);
      for (const photo of range.filter(isMeant)) view.selection.add(photo.name);
    } else if (!view.selection.delete(name)) view.selection.add(name);
    view.anchor = name;
  },
  'clear-selection': () => view.selection.clear(),
  'select-all'() {
    const found = server.photos.filter(view.review ? isRawByScanner : isFound);
    view.selection = new Set(found.map(({ name }) => name));
  },
  review() {
    if (view.review) return leaveReview();
    view.review = { only: null };
    view.selection = new Set(server.photos.filter(isRawByScanner).map(({ name }) => name));
  },
  'review-only'(name) {
    view.review.only = view.review.only === name ? null : name;
  },
  'ask-delete-raws'() {
    const photos = chosenForReview();
    const names = photos.map(({ name }) => name);
    const originals = photos.filter(hasOriginal).map(({ name }) => name);
    const n = photos.flatMap(({ scans }) => scans).filter(({ imported }) => imported).length;
    const lost = { n, names: originals.map(titleOf).map(whole).join(', ') };
    view.dialog = {
      kind: 'confirm',
      title: t(names.length === 1 ? 'delete_raws_title_one' : 'delete_raws_title', {
        n: names.length,
      }),
      text: t('delete_raws_text'),
      warning: n && t(n === 1 ? 'delete_original' : 'delete_originals', lost),
      action: 'delete-raws',
      label: t('delete_raws_label'),
      photos: asShown(names),
      originals,
    };
  },
  'delete-raws'() {
    const { photos, originals } = view.dialog;
    leaveReview();
    leaveDialog();
    return api('POST', 'photos/delete_raws', { photos, originals });
  },
  'clear-search'() {
    clearSearch();
    $('#search')?.focus();
  },
  'toggle-check'() {
    view.check = !view.check;
    searchChanged();
    scrollToTop();
  },
  'confirm-turn': (name) => api('PUT', `${photoPath(name)}/confirmed/turn`),
  'confirm-crop': (name) => api('PUT', `${photoPath(name)}/confirmed/crop`),
  'confirm-more': (name) => api('PUT', `${photoPath(name)}/confirmed/more`),
  'confirm-cut_off': (name) => api('PUT', `${photoPath(name)}/confirmed/cut_off`),
  'toggle-missing'(what) {
    if (!view.missing.delete(what)) view.missing.add(what);
    searchChanged();
    scrollToTop();
  },
  escape: () => (view.selection.size ? view.selection.clear() : clearSearch()),
  download: () => download([view.photo]),
  'download-selection': () => download([...view.selection]),
  keep: () => keepScans([currentPhoto()]),
  'keep-photo': (name) => keepScans(server.photos.filter((photo) => photo.name === name)),
  'keep-selection': () => keepScans(selectedWithScans()),
  done: () => setDone([currentPhoto()]),
  'done-selection': () => setDone(selectedPhotos()),
  'turn-selection'(degrees) {
    for (const name of view.selection) turn(name, Number(degrees));
  },
  'ask-delete-selection'() {
    if (view.selection.size === 1) return askDeletePhoto([...view.selection][0]);
    view.dialog = {
      kind: 'confirm',
      title: t('delete_photos_title', { n: view.selection.size }),
      text: t('delete_photos_text'),
      action: 'delete-photos',
      photos: asShown([...view.selection]),
    };
  },

  'ask-describe'() {
    const names = [...view.selection];
    view.dialog = { kind: 'describe', names, taken: '', note: '', tags: [] };
  },
  async describe() {
    finishTags($('#dialog [name=tag]'), true);
    const { names, taken, note, tags } = view.dialog;
    if (taken.trim() || note.trim() || tags.length) {
      const body = { names, taken, note: note.trim(), tags };
      view.wrong = {};
      const done = await api('POST', 'photos/describe', body, refuse('taken', taken));
      if (done === undefined) return;
    }
    Object.assign(view, { dialog: null, picker: null });
    view.selection.clear();
  },

  async picker(place) {
    if (view.picker?.place === place) return closePicker();
    const byKey = document.activeElement.matches(':focus-visible');
    const text = $(place === 'dialog' ? '#dialog [name=taken]' : '#main [name=taken]').value;
    const known = await api('GET', `date?${new URLSearchParams({ text })}`, undefined, () => {});
    openPicker(place, known?.date ?? '');
    view.picker.grab = byKey && !document.activeElement.matches('input');
  },
  'clear-date'(place, { target }) {
    view.picker = null;
    return setDate(place, '', false, photoIn(target.closest('.details')));
  },
  'picker-mode'(mode) {
    const { picker: open } = view;
    if (mode === 'period') {
      if (open.mode !== 'period') open.precision = { start: open.mode, end: open.mode };
    }
    Object.assign(open, { mode, side: 'start' });
    turnTo(open.start);
  },
  'picker-precision'(precision) {
    const { picker: open } = view;
    open.precision[open.side] = precision;
    turnTo(open[open.side]);
  },
  'picker-side'(side) {
    view.picker.side = side;
    turnTo(view.picker[side]);
  },
  'picker-page': (direction) => turnPage(Number(direction)),
  'picker-up'() {
    const levels = Object.keys(LEVELS);
    view.picker.level = levels[levels.indexOf(view.picker.level) - 1];
    view.picker.focus = null;
  },
  'picker-choose'(value) {
    view.picker.grab = document.activeElement.matches('.cell:focus-visible');
    return chooseCell(value);
  },
  'remove-tag': (tag) => setTags(chosenTags().filter((other) => other !== tag)),

  async 'ask-move'() {
    const { folder, selection } = view;
    const names = [...selection].sort();
    const photos = asShown(names);
    const dialog = { kind: 'move', names, photos, folder, folders: server.folders };
    // Without folders in it the photos can only go to those beside it.
    if (folder && !server.folders.length) await browse(dialog, folderPath(folder).at(-2));
    if (folder === view.folder && !view.dialog && view.selection.size) view.dialog = dialog;
  },
  browse: (folder) => browse(view.dialog, folder),
  async move() {
    const { photos, folder } = view.dialog;
    view.dialog = null;
    const done = await api('POST', 'photos/move', { photos, folder });
    if (done !== undefined) view.selection.clear();
    return done;
  },
  'ask-move-note'() {
    const { photo, file } = view;
    view.dialog = { kind: 'note', photo, file, photos: asShown([photo]), to: null, search: '' };
  },
  'choose-photo'(to) {
    const { dialog } = view;
    const { [dialog.photo]: version } = dialog.photos;
    Object.assign(dialog, { to, photos: { [dialog.photo]: version, ...asShown([to]) } });
  },
  async 'move-note'() {
    const { photo: from, file, to, photos } = view.dialog;
    view.dialog = null;
    const done = await api('POST', `${photoPath(from)}/move_note`, { file, to, photos });
    if (!done) return done;
    view.moved = { from, to, file: done.file };
    openMovedNote();
    return done;
  },
  'ask-merge'() {
    const names = [...view.selection].sort();
    const title = t('merge_title', { n: names.length, name: whole(titleOf(names[0])) });
    // A date that somebody has typed wins over one from a stamp, and only one can stay.
    const photos = names.map((name) => server.photos.find((photo) => photo.name === name));
    const dated = photos.filter((photo) => photo?.taken);
    dated.sort((a, b) => a.stamped - b.stamped);
    const [kept, ...lost] = [...new Set(dated.map(({ taken }) => dateText(taken)))];
    const text = lost.length ? t('merge_dates', { kept, lost: lost.join(', ') }) : '';
    const taken = dated[0]?.taken ?? '';
    const shown = asShown(names);
    view.dialog = { kind: 'confirm', title, text, action: 'merge', photos: shown, taken };
  },
  merge() {
    const { photos, taken } = view.dialog;
    view.dialog = null;
    view.selection.clear();
    return api('POST', 'photos/merge', { photos, taken });
  },
  separate() {
    const { photo: name, file } = view;
    view.asked = { name, file };
    return api('POST', `${photoPath(name)}/separate`, { file });
  },
  'line-turn': turnLine,
  async 'line-save'() {
    const { edit } = view;
    const { version, points } = edit;
    const line = points.flat().map((share) => Number(share.toFixed(5)));
    const saving = saveEdit([view.photo], 'separate', ({ names: [name], ids }, fail) => {
      const change = { file: edit.file, version, line, scans_id: ids[name] };
      return api('POST', `${photoPath(name)}/separate`, change, fail);
    });
    const { entry, answer, reason } = await saving;
    if (answer === undefined) notSaved(entry, entry.names, reason);
    return answer;
  },
  split: () => api('POST', `${photoPath(view.photo)}/split`, { file: view.file }),

  glass() {
    view.glass = !view.glass;
    Object.assign(zoom, { url: null, width: null }); // opens as a whole
  },
  trash: () => (view.trash ? open(null) : openTrash()),
  restore(key) {
    const { kind, entries, deleted } = view.trash.find((other) => other.key === key) ?? {};
    if (kind !== 'versions') return actions.undo(key);
    const title = t('versions_folder', { date: dateText(deleted.slice(0, 10)) });
    return api('POST', 'trash/versions', { entries, title });
  },
  'ask-erase'(key) {
    const entry = view.trash.find((other) => other.key === key);
    if (!entry) return;
    askErase([entry], t('erase_title', { what: whole(deletedName(entry)) }), t('erase'));
  },
  erase() {
    const { entries } = view.dialog; // what was shown with the question, and nothing else
    leaveDialog();
    for (const key of Object.keys(entries)) removeUndo(key);
    return api('POST', 'trash/erase', { entries });
  },
  'ask-empty-trash'() {
    const { length: n } = view.trash;
    const title = t(n === 1 ? 'empty_trash_title_one' : 'empty_trash_title', { n });
    askErase(view.trash, title, t('empty_trash'));
  },
  home: () => open(null),
  step(offset) {
    const next = nextPhoto(Number(offset));
    if (next) open(next);
  },
  show(file) {
    chooseSlot(null);
    view.file = findFile(currentPhoto(), file) ? file : null;
  },
  details: () => (view.details = !view.details),
  turn: (degrees) => turn(view.photo, Number(degrees), view.file),
  async sidecar() {
    const { sidecar } = currentPhoto();
    const response = await fetch(`api/${filePath(sidecar)}`);
    view.dialog = { kind: 'sidecar', title: sidecar, text: await response.text() };
  },
  'ask-delete-photo': () => askDeletePhoto(view.photo),
  async 'delete-photos'() {
    const { photos } = view.dialog;
    const names = Object.keys(photos);
    view.dialog = null;
    view.selection.clear();
    const next = names.includes(view.photo) ? (nextPhoto(1) ?? nextPhoto(-1)) : null;
    const { order } = view;
    const done = await api('POST', 'photos/delete', { photos });
    if (done === undefined || !next || names.includes(next)) return done;
    open(next);
    view.order = order; // the photo may have been gone before the answer came
    return done;
  },
  'take-date': (taken) => savePhoto(view.photo, { taken }),
  async 'take-text'(file, { target }) {
    const details = target.closest('.details');
    const { photo: name, seen } = photoIn(details);
    const { text } = currentPhoto().notes.find((note) => note.file === file);
    const typed = $('[name="note"]', details).value.trim();
    const note = [typed, text].filter(Boolean).join('\n');
    const done = await savePhoto(name, { note }, undefined, seen);
    if (done !== undefined)
      await dismissText(done.name, titleOf(done.name) + file.slice(titleOf(name).length));
  },
  'dismiss-text': (file) => dismissText(view.photo, file),
  'dismiss-date': (day) => api('DELETE', `${photoPath(view.photo)}/suggested/${day}`),
  undo(key) {
    removeUndo(key);
    return api('POST', `undo/${encodeURIComponent(key)}`);
  },
  'ask-delete-file'() {
    const photo = currentPhoto();
    const file = findFile(photo, view.file);
    const what = photo.notes.includes(file) ? 'note' : 'scan';
    if (what === 'scan' && photo.scans.length === 1 && !isExpecting(photo))
      return askDeletePhoto(photo.name, true);
    view.dialog = {
      kind: 'confirm',
      title: t(`delete_${what}_title`, { n: file.number }),
      text: t(`delete_${what}_text`, { file: file.file }),
      action: 'delete-file',
      photo: photo.name,
      file: file.file,
      version: file.version,
    };
  },
  async 'delete-file'() {
    const { photo: name, file, version } = view.dialog;
    view.dialog = null;
    const photo = server.photos.find((other) => other.name === name);
    // Something may have come or changed while the question was open.
    if (!photo || findFile(photo, file)?.version !== version)
      return showMessage(t('message_file_changed', { file }), { isError: true });
    const { scans, notes } = photo;
    const others = (entries) => entries.filter((entry) => entry.file !== file);
    if (view.file === file) view.file = null;
    Object.assign(photo, { scans: others(scans), notes: others(notes) }); // gone at once
    render();
    const path = `${photoPath(photo.name)}/files/${encodeURIComponent(file)}`;
    const done = await api('DELETE', `${path}?version=${version}`);
    if (done === undefined) Object.assign(photo, { scans, notes });
  },

  edit() {
    const { master, scans } = currentPhoto();
    const { size_mm: size, turn: fileTurn = 0 } = scans[0];
    view.edit = {
      image: scans[0],
      size: fileTurn % 180 ? size.toReversed() : size,
      fileTurn,
      turn: master.turn,
      angle: master.angle,
      fine: 0,
      crop: [...master.crop_mm],
    };
  },
  'edit-cancel': () => (view.edit = null),
  freshen: () => startFreshening([view.photo]),
  'freshen-selection': () => startFreshening([...view.selection]),
  async 'freshen-automatic'() {
    view.edit.picking = false;
    if (await adjustAutomatically()) remember();
  },
  'freshen-original'() {
    Object.assign(view.edit, UNCHANGED, { picking: false, isAutomatic: false });
    remember();
    followSliders();
  },
  'freshen-undo': () => goToStep(-1),
  'freshen-redo': () => goToStep(1),
  'freshen-compare': () => {}, // works while it is held down
  async 'freshen-step'(offset) {
    const { edit } = view;
    if (!edit.names[edit.index + Number(offset)]) return;
    edit.index += Number(offset);
    Object.assign(edit, { shown: null, original: null, suggested: null });
    edit.waits = performance.now();
    render();
    if (edit.isAutomatic) await adjustAutomatically({ onlyBrightness: true });
    else followSliders();
  },
  'freshen-pick': () => (view.edit.picking = !view.edit.picking),
  'freshen-help': () => (view.edit.help = !view.edit.help),
  async 'freshen-save'() {
    const { isAutomatic, strength, names: all } = view.edit;
    const look = chosenLook(view.edit);
    if (isAutomatic && all.length > 1) look.automatic = strength;
    const saving = saveEdit(all, 'freshen', ({ ids }, fail) =>
      api('PUT', 'photos/freshen', { photos: ids, look }, fail),
    );
    if (!view.photo) view.selection.clear();
    const { entry, answer, reason } = await saving;
    if (!answer) return notSaved(entry, entry.names, reason);
    const { failed } = answer;
    const reasons = [...new Set(failed.map(messageText))].join(' ');
    if (failed.length) notSaved(entry, failed.map(({ name }) => name), reasons);
    return failed.length < entry.names.length ? null : undefined;
  },
  'edit-turn'(degrees) {
    view.edit.turn = (view.edit.turn + Number(degrees) + 360) % 360;
    drawCanvas();
  },
  async 'edit-automatic'() {
    const { edit } = view;
    const found = await api('GET', `${photoPath(view.photo)}/crop`);
    if (!found || view.edit !== edit) return;
    const fine = Math.min(45, Math.max(-45, found.angle - edit.angle));
    const isOther = (value, side) => Math.abs(value - edit.crop[side]) > SAME_CROP;
    const isNew = Math.abs(fine - edit.fine) > SAME_ANGLE || found.crop_mm.some(isOther);
    Object.assign(edit, { crop: [...found.crop_mm], fine });
    $('#main').source = null;
    showMessage(t(isNew ? 'crop_found' : 'crop_same'));
  },
  async 'detect-crops'() {
    const photos = asShown([...view.selection]);
    view.selection.clear();
    return api('POST', 'photos/crop', { photos });
  },
  async 'edit-save'() {
    const { edit } = view;
    const { image, turn, angle, fine, crop } = edit;
    const change = {
      turn,
      angle: Number((angle + fine).toFixed(3)),
      crop_mm: crop.map((value) => Number(value.toFixed(2))),
      version: image.version,
    };
    const saving = saveEdit([view.photo], 'crop', ({ names: [name], ids }, fail) => {
      const scan = { file: edit.image.file, scans_id: ids[name] };
      return api('PUT', `${photoPath(name)}/edit`, { ...change, ...scan }, fail);
    });
    const { entry, answer, reason } = await saving;
    if (answer === undefined) notSaved(entry, entry.names, reason);
    return answer;
  },
  'drop-offer': (id) => dropOffer(id),
  /** Go to a photo that could not be saved, with everything that was set for it. */
  async 'edit-again'(id) {
    const entry = offers.get(id);
    dropOffer(id);
    if (view.folder !== entry.folder) {
      await goTo(entry.folder);
      if (!loaded) await new Promise((go) => whenLoaded.push(go));
    }
    if (entry.photo && !server.photos.some(({ name }) => name === entry.photo))
      return showMessage(t('message_unknown_photo', { name: titleOf(entry.photo) }), { isError: true });
    open(entry.photo);
    openAgain(entry);
  },
};

// --- Saving what was set in an editor ----------------------------------------

/** What was set, until the masters show it, by the names of the photos. A later one replaces it. */
const saves = new Map();
/** What the app does not have yet, one after the other in the order in which it was saved. */
const notSent = [];
let sending = Promise.resolve();
/** What could not be saved and can be opened again, by the ids of the messages that say so. */
const offers = new Map();
const whenLoaded = []; // goes on when the photos of a folder are there

/**
 * Close the editor and save what was set, after everything that was saved before. ``send`` gets the
 * ``names`` of the photos, as they may have others meanwhile, with the ``ids`` that tell which ones
 * are meant, and what takes the reason of a refusal.
 */
async function saveEdit(names, title, send) {
  const { edit, photo, folder } = view;
  const idOf = (name) => server.photos.find((other) => other.name === name)?.scans_id ?? '';
  const ids = Object.fromEntries(names.map((name) => [name, idOf(name)]));
  const entry = { edit, photo, folder, names, ids, selection: new Set(view.selection) };
  if (edit.image) edit.image = { ...edit.image }; // gets the new names by itself
  view.edit = null;
  for (const name of names) {
    saves.set(name, entry);
    for (const [id, offer] of offers) if (offer.names.includes(name)) dropOffer(id);
  }
  notSent.push(entry);
  let reason;
  const answer = sending.then(async () => {
    notSent.splice(notSent.indexOf(entry), 1);
    render();
    return named(t(title), () => send(entry, (text) => (reason = text)));
  });
  sending = answer.catch(() => {});
  return { entry, answer: await answer, reason };
}

function forgetSaved(edit) {
  for (const [name, entry] of saves) if (entry.edit === edit) saves.delete(name);
}

function followSaved(entry, from, to) {
  const follow = (name) => (name === from ? to : name);
  const { edit, names, ids, photo } = entry;
  const followed = Object.entries(ids).map(([name, id]) => [follow(name), id]);
  Object.assign(entry, { names: names.map(follow), photo: follow(photo), ids: Object.fromEntries(followed) });
  if (edit.names) edit.names = edit.names.map(follow);
  const drawnOn = edit.image ?? edit;
  if (names.includes(from) && drawnOn.file)
    drawnOn.file = titleOf(to) + drawnOn.file.slice(titleOf(from).length);
}

/** A crop or a line was drawn on this scan and fits no other one. */
function fits({ edit, names, ids }) {
  const isMeant = ({ name, scans_id: id }) => names.includes(name) && ids[name] === id;
  const photos = server.photos.filter(isMeant);
  if (edit.kind === 'freshen') return photos.some(({ raws }) => raws !== 'gone');
  const { file, version } = edit.image ?? edit;
  return photos.some(({ scans }) =>
    scans.some((scan) => scan.file === file && scan.version === version),
  );
}

/** Open the editor with what was set, unless something else is open meanwhile. */
function openAgain(entry) {
  const { edit, photo, folder, names, selection } = entry;
  const { dialog, glass, trash, review, slot } = view;
  if (view.photo !== photo || view.folder !== folder || view.edit) return false;
  if (dialog || glass || trash || review || slot || !fits(entry)) return false;
  view.edit = edit;
  if (edit.kind !== 'freshen') {
    if (edit.kind === 'line') view.file = edit.file;
    return true;
  }
  if (names.length < edit.names.length) {
    // The others have the settings already.
    const first = { index: 0, shown: null, original: null, suggested: null, wanted: null };
    Object.assign(edit, { names, ...first });
    if (edit.isAutomatic) adjustAutomatically({ onlyBrightness: true });
  }
  if (!photo) view.selection = new Set(selection);
  followSliders();
  return true;
}

/** Open the editor again, or offer it if somebody is busy with something else. */
function notSaved(entry, names, reason = t('not_saved')) {
  const { image } = entry.edit;
  const edit = { ...entry.edit, isLoading: false, wanted: null, waits: null };
  if (image) edit.image = { ...image };
  const left = { ...entry, edit, names: entry.names.filter((name) => names.includes(name)) };
  for (const name of left.names) if (saves.get(name) === entry) saves.delete(name);
  if (openAgain(left)) return void showMessage(reason, { isError: true });
  const isNamed = left.names.every((name) => reason.includes(titleOf(name)));
  const text = isNamed ? reason : `${left.names.map(titleOf).join(', ')}: ${reason}`;
  if (left.folder === view.folder && !fits(left)) return void showMessage(text, { isError: true });
  const id = String(Math.random());
  offers.set(id, left);
  showMessage(text, { isError: true, again: id });
  showTasks();
}

/** What was saved is there, but the master could not be made with it. */
function masterFailed(name, reason) {
  const entry = saves.get(name);
  if (entry) return notSaved(entry, [name], reason);
  const title = titleOf(name);
  showMessage(reason.includes(title) ? reason : `${title}: ${reason}`, { isError: true });
}

function dropOffer(id) {
  offers.delete(id);
  $(`#snackbar [data-again="${id}"]`)?.remove();
}

/** Mark all of them, or if they are marked already none. */
function keepScans(photos) {
  const names = photos.map(({ name }) => name);
  const keep = !photos.every((photo) => photo.keep_scans);
  return api('PUT', 'photos/keep_scans', { names, keep });
}

function setDone(photos) {
  const names = photos.map(({ name }) => name);
  return api('PUT', 'photos/done', { names, done: !photos.every(({ done }) => done) });
}

function askDeletePhoto(name, isOnlyScan = false) {
  view.dialog = {
    kind: 'confirm',
    title: t(isOnlyScan ? 'delete_only_scan_title' : 'delete_photo_title'),
    ...(isOnlyScan && { label: t('delete_photo') }),
    text: t('delete_photo_text', { name: whole(titleOf(name)) }),
    action: 'delete-photos',
    photos: asShown([name]),
  };
}

const otherTheme = () => (document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark');

function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
}

document.addEventListener('click', async (event) => {
  if (event.target.matches('.chips')) $('input', event.target).focus();
  const target = event.target.closest('[data-action]');
  const isCheckbox = target?.matches('[role=menuitemcheckbox]'); // there may be more to choose
  if (view.menu && target?.dataset.action !== 'menu' && !isCheckbox) {
    view.menu = null; // a click beside it only closes it
    if (!event.target.closest('.menu')) return render();
  }
  if (!target || target.disabled) return;
  await run(target.dataset.action, target.dataset.value, event);
});

document.addEventListener('submit', (event) => event.preventDefault()); // the click does it

document.addEventListener('pointerdown', (event) => {
  if (event.target.closest('.sheet') && view.dialog?.step === 3 && !event.button) {
    const handle = event.target.closest('[role=slider]');
    if (!handle) return drawArea(event);
    event.preventDefault();
    handle.focus();
    handle.setPointerCapture(event.pointerId);
    const { left, width } = handle.parentElement.getBoundingClientRect();
    const [area, side] = [Number(handle.dataset.area), Number(handle.dataset.side)];
    // The handle lies beside the edge that it moves.
    const offset = event.clientX - left - (view.dialog.streaks[area][side] / glass().width) * width;
    handle.onpointermove = ({ clientX }) =>
      moveStreak(area, side, ((clientX - left - offset) / width) * glass().width);
    handle.onpointerup = handle.onpointercancel = () => {
      handle.onpointermove = null;
      setTimeout(joinAreas);
    };
  }
});

document.addEventListener('input', ({ target }) => {
  if (target.dataset.area) {
    const { area, side } = target.dataset;
    if (target.value) moveStreak(Number(area), Number(side), Number(target.value));
  } else if (target.id === 'zoom') {
    localStorage.setItem('zoom', target.value);
    layOut();
  } else if (target.id === 'search') {
    view.search = target.value;
    searchChanged();
    scrollToTop();
    render();
  } else if (target.name === 'tag') {
    finishTags(target);
    suggestTags(target);
  } else if (view.dialog?.kind === 'note') {
    view.dialog.search = target.value;
    renderDialog();
  } else if (['describe', 'network', 'folder'].includes(view.dialog?.kind)) {
    view.dialog[target.name] = target.value;
    showReplaced();
  } else if (target.dataset.freshen) {
    view.edit[target.dataset.freshen] = Number(target.value);
    if (target.dataset.freshen === 'brightness') view.edit.isAutomatic = false; // for all photos
    showFreshened();
    if (target.dataset.freshen === 'strength') adjustAutomatically();
    else followSliders();
  } else if (target.id === 'fine') {
    view.edit.fine = Number(target.value);
    $('.edit output').textContent = `${number(view.edit.fine, 1)}°`;
    $('.canvas img').style = placeScan(view.edit);
  }
});

document.addEventListener('change', async ({ target }) => {
  if (isReplacing) return;
  const { name, value } = target;
  const save = (begin) => named($('span', target.closest('.field'))?.textContent, begin);
  if (target.dataset.area) return joinAreas();
  if (target.dataset.freshen === 'strength' && !(await adjustAutomatically())) return;
  if (target.dataset.freshen) return finishSlider();
  if (name === 'tag') return finishTags(target, true);
  if (!name || ['search', 'address', 'title'].includes(name) || view.dialog?.kind === 'describe')
    return;
  if (name === 'scanner') {
    await save(() => saveSettings((settings) => (settings.scanner = value)));
  } else if ($('#side').contains(target)) {
    await save(() =>
      saveScannerSettings((settings) => {
        const quality = settings[view.kind];
        quality[name] = name === 'color' ? value : Number(value);
        if (!server.settings.capabilities.dpi_y.length) quality.dpi_y = quality.dpi_x;
      }),
    );
  } else if ($('#dialog').contains(target)) {
    if (name.startsWith('button-'))
      await save(() =>
        saveScannerSettings((settings) => (settings.buttons[name.slice(7)] = value)),
      );
    else
      await save(() =>
        saveSettings((settings) => {
          settings[name] = ['digits', 'margin'].includes(name) ? Number(value) : value;
        }),
      );
    $('#dialog').source = null; // show the saved value again if it was refused
  } else {
    const { photo, seen } = photoIn(target.closest('.details'));
    delete view.wrong[name];
    if (name === 'name' && !hasName(name, value)) return render();
    await savePhoto(photo, { [name]: value.trim() }, (reason, photo) => {
      if (view.photo === nameNow(photo) && CHECKED.includes(name)) refuse(name, value)(reason);
      else showMessage(reason, { isError: true });
    }, seen);
    $('#main').source = null;
  }
  render();
});

document.addEventListener('focusin', ({ target }) => target.name === 'tag' && askForTags());

document.addEventListener('focusout', () => {
  if (isReplacing) return;
  if (view.edit?.timer) remember();
  setTimeout(() => {
    renderMain();
    renderDialog();
    followUpdate();
  });
});

document.addEventListener('keydown', (event) => {
  if (view.picker && event.key === 'Escape') return pickerKey(event);
  if (event.target.closest('.picker')) return pickerKey(event);
  if (event.key === 'Escape' && view.dialog && !$('#dialog .suggestions:not([hidden])')) {
    actions['close-dialog']();
    return render();
  }
  // Leaving a field saves it, and the keys for the photo work again.
  if (event.key === 'Escape' && event.target.matches('.details :is(input, textarea)') && !$('.suggestions:not([hidden])'))
    return event.target.blur();
  if (event.target.name === 'tag') return tagKey(event);
  if (event.target.name === 'address' && event.key === 'Enter')
    return run('add-address');
  if (event.target.id === 'search' && event.key === 'Escape') {
    clearSearch();
    return render();
  }
  if (event.target.matches('input:not([type=range]),textarea,select')) return;
  if (view.edit?.kind === 'freshen' && !view.dialog && freshenerKey(event)) return;
  const isOverview = !(view.dialog || view.photo || view.edit || view.glass || view.trash);
  if (isOverview && (event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'a') {
    event.preventDefault(); // it would mark the texts of the page
    actions['select-all']();
    return render();
  }
  if (event.ctrlKey || event.metaKey || event.altKey) return;
  const direction = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
  if (event.target.matches('.handle') && direction) {
    event.preventDefault();
    const [area, side] = [Number(event.target.dataset.area), Number(event.target.dataset.side)];
    moveStreak(area, side, view.dialog.streaks[area][side] + direction);
    return joinAreas();
  }
  let keys = { Escape: 'escape' };
  if (view.dialog) keys = {};
  else if (view.menu) keys = { Escape: 'menu' };
  else if (view.edit?.kind === 'freshen') {
    const { picking, help, names } = view.edit;
    const leave = picking ? 'freshen-pick' : help ? 'freshen-help' : 'edit-cancel';
    keys = { Escape: leave, Enter: 'freshen-save' };
    if (names.length > 1 && !event.target.matches('[type=range]'))
      Object.assign(keys, { ArrowLeft: ['freshen-step', -1], ArrowRight: ['freshen-step', 1] });
  } else if (view.edit)
    keys = { Escape: 'edit-cancel', Enter: view.edit.kind === 'line' ? 'line-save' : 'edit-save' };
  else if (view.glass) keys = { Escape: 'glass' };
  else if (view.trash) keys = { Escape: 'trash' };
  else if (view.review) keys = { Escape: 'review' };
  else if (!view.photo && view.selection.size)
    Object.assign(keys, { e: 'done-selection', Delete: 'ask-delete-selection' });
  else if (view.photo) {
    keys = { Escape: 'home', ArrowLeft: ['step', -1], ArrowRight: ['step', 1], i: 'details' };
    if (!view.slot && !isWaiting(view.photo)) {
      keys.e = 'done';
      keys.Delete = view.file ? 'ask-delete-file' : 'ask-delete-photo';
    }
  }
  const [action, value] = [keys[event.key]].flat();
  if (!action || (event.key === 'Enter' && event.target.matches('button'))) return;
  event.preventDefault();
  if (event.target.matches('[type=range]')) event.target.blur(); // it would count as typing
  run(action, value);
});

addEventListener('resize', () => {
  drawCanvas();
  placePicture();
});

// --- Start ------------------------------------------------------------------

document.documentElement.lang = language;
document.title = t('title');
view.folder = addressFolder();
setTheme(
  localStorage.getItem('theme') ??
    (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'),
);
connect();
