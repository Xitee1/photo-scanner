/** Pictures from a camera: choosing them, dragging them into the window and sending them. */

const SUFFIXES = ['.cr2', '.jpg', '.jpeg', '.png', '.tif', '.tiff'];
const TRIES = 3; // for a file that does not arrive although there is a connection
const PAUSE = 1000; // ms between them
/** These files will never work. After any other reason the next ones would fail as well. */
const HOPELESS = ['no_picture', 'too_large'];
const ONLY_THIS = [...HOPELESS, 'not_sent', 'not_imported'];
const newId = () =>
  [...crypto.getRandomValues(new Uint8Array(16))].map((n) => n.toString(16).padStart(2, '0')).join('');

const isPicture = ({ name }) => SUFFIXES.some((suffix) => name.toLowerCase().endsWith(suffix));

/**
 * ``app`` has what this needs from the page: ``prepare`` a target, ``send`` a file, the ids that are ``waiting`` in the
 * app and those that ``failed``, ``whenConnected``, the ``target`` for a place on the page,
 * ``tell`` a message, ``made`` with the number of photos, ``done`` for the end, and ``render``.
 */
export function createImports(app) {
  const queue = []; // files that are not sent yet, with their targets
  const sent = new Map(); // files that the app has, by their ids
  const made = new Map(); // how many photos were made of them, and how many were left out
  const state = { total: 0, begun: 0, isSending: false };
  /** Files that the folder has already. They are only sent again if somebody wants this. */
  let known = [];
  /** Files that did not become photos, with the reasons. All of them are named. */
  let left = [];

  const reset = () => {
    Object.assign(state, { total: 0, begun: 0 });
    sent.clear();
    made.clear();
  };

  /** Everything is over once the app has made photos of all files. */
  function follow() {
    // The app only knows the last ones.
    for (const [id, key] of Object.entries(app.failed())) {
      if (!sent.has(id)) continue;
      const entry = sent.get(id);
      left.push({ ...entry, id: null, reason: { key, params: { name: entry.file.name } } });
      sent.delete(id);
      state.total -= 1;
      if (!state.total) app.render();
    }
    for (const [id, counts] of Object.entries(app.made())) if (sent.has(id)) made.set(id, counts);
    if (!state.total || state.isSending || queue.length) return;
    if ([...sent.keys()].some((id) => app.waiting().includes(id))) return;
    const n = sent.size;
    const { arePhotos } = state;
    const [photos, others] = [0, 1].map((which) =>
      [...made.values()].reduce((sum, counts) => sum + counts[which], 0),
    );
    reset();
    if (n) app.done({ n, photos: arePhotos && photos, left: others });
    app.render();
  }

  function add(files, target, anyway = false) {
    const pictures = [...files].filter(isPicture);
    const others = [...files].filter((file) => !isPicture(file)).map(({ name }) => name);
    if (others.length) app.tell('message_no_picture', { name: others.join(', ') }, true);
    if (!pictures.length) return;
    if (!anyway) known = [];
    prepare(target);
    if (!state.total) Object.assign(state, { begun: performance.now(), arePhotos: true });
    if (target.kind !== 'photo') state.arePhotos = false;
    state.total += pictures.length;
    queue.push(...pictures.map((file) => ({ file, target, anyway })));
    app.render();
    sendAll();
  }

  /** Find out at once which photo is meant, sending all files may take minutes. */
  function prepare(target) {
    if (target.kind === 'photo' || target.others || target.ready) return;
    target.ready = app.prepare(target, () => {}).then((found) => {
      target.others = found?.others;
      if (!target.others) target.ready = null; // it is asked for again
    });
  }

  /** One after the other, so that the first ones are there soon. */
  async function sendAll() {
    if (state.isSending) return;
    state.isSending = true;
    while (queue.length) {
      await sendOne(queue[0]);
      queue.shift();
      app.render();
    }
    state.isSending = false;
    follow();
  }

  async function sendOne(entry) {
    const { file, target, anyway } = entry;
    for (let n = 1; ; n += 1) {
      await app.whenConnected();
      prepare(target);
      await target.ready;
      const { kind, folder, photo, others } = target;
      const values = { kind, folder, ...(photo && { photo }), others, name: file.name, anyway };
      entry.id ??= newId(); // so the app knows it again if only its answer gets lost
      const again = { upload: entry.id, is_repeated: Boolean(entry.isRepeated) };
      const answer = await app.send(file, { ...values, ...again });
      if (answer?.id) return sent.set(answer.id, entry);
      if (answer?.known) {
        state.total -= 1;
        return known.push({ ...entry, id: null, photo: answer.known });
      }
      if (answer) return leave(entry, answer);
      entry.isRepeated = true;
      const isGone = await file.slice(0, 1).arrayBuffer().then(() => false, () => true);
      if (isGone || (n >= TRIES && app.isConnected())) {
        return leave(entry, { key: 'not_sent', params: { name: file.name } });
      }
      await new Promise((go) => setTimeout(go, PAUSE));
    }
  }

  /** Name a file that was refused, and those after it if the same would happen to them. */
  function leave(entry, reason) {
    const rest = ONLY_THIS.includes(reason.key) ? [] : queue.splice(1);
    state.total -= 1 + rest.length;
    left.push(...[entry, ...rest].map((one) => ({ ...one, reason })));
  }

  // --- Dragging ---------------------------------------------------------------------------

  const hint = Object.assign(document.createElement('div'), { id: 'drop', hidden: true });
  document.body.append(hint);
  let shown = null; // the element that shows where the files will land

  function show(target) {
    const element = target?.element ?? null;
    if (shown !== element) shown?.classList.remove('dropping');
    shown = element;
    shown?.classList.add('dropping');
    hint.hidden = !target;
    hint.classList.toggle('refused', Boolean(target?.reason));
    const text = target ? (target.reason ?? target.text) : '';
    if (hint.textContent !== text) hint.textContent = text;
  }

  const hasFiles = ({ dataTransfer }) => dataTransfer?.types.includes('Files');

  for (const type of ['dragenter', 'dragover'])
    addEventListener(type, (event) => {
      if (!hasFiles(event)) return;
      event.preventDefault(); // otherwise the browser would open the file
      const target = app.target(event.target);
      event.dataTransfer.dropEffect = target && !target.reason ? 'copy' : 'none';
      show(target);
    });
  addEventListener('dragleave', ({ relatedTarget }) => relatedTarget || show(null));
  addEventListener('drop', (event) => {
    if (!hasFiles(event)) return;
    event.preventDefault();
    const target = app.target(event.target);
    show(null);
    if (target && !target.reason) add(event.dataTransfer.files, target.request);
  });

  return {
    /** Let somebody choose files. */
    choose(target) {
      const input = Object.assign(document.createElement('input'), {
        type: 'file',
        multiple: true,
        accept: SUFFIXES.join(),
      });
      input.onchange = () => add(input.files, target);
      input.click();
    },
    follow,
    /** Photos and folders may be called differently while files are being sent. */
    rename({ photo, folder }) {
      for (const target of new Set([...queue, ...known, ...left].map((entry) => entry.target))) {
        if (folder) target.folder = folder(target.folder);
        if (target.photo) target.photo = (folder ?? photo)(target.photo);
      }
    },
    isPicture,
    accept: SUFFIXES.join(),
    get isSending() {
      return state.isSending;
    },
    /** How far it is, null if there is nothing to do. */
    get progress() {
      if (!state.total) return null;
      const waiting = [...sent.keys()].filter((id) => app.waiting().includes(id)).length;
      const { total, begun } = state;
      return { done: Math.max(0, total - queue.length - waiting), total, begun };
    },
    get known() {
      return known;
    },
    get left() {
      return left;
    },
    get canResend() {
      return left.some(({ reason }) => !HOPELESS.includes(reason.key));
    },
    resend() {
      const entries = left.filter(({ reason }) => !HOPELESS.includes(reason.key));
      left = [];
      if (!state.total) Object.assign(state, { begun: performance.now(), arePhotos: true });
      if (entries.some(({ target }) => target.kind !== 'photo')) state.arePhotos = false;
      state.total += entries.length;
      queue.push(...entries.map(({ reason, ...entry }) => entry));
      sendAll();
    },
    drop() {
      left = [];
    },
    again() {
      for (const { file, target } of known.splice(0)) add([file], target, true);
    },
    forget() {
      known = [];
    },
  };
}
