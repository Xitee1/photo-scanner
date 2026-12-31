/** Pictures from a camera: choosing them, dragging them into the window and sending them. */

const SUFFIXES = ['.cr2', '.jpg', '.jpeg', '.png', '.tif', '.tiff'];
const TRIES = 3; // for a file that does not arrive although there is a connection
const PAUSE = 1000; // ms between them
/** After these only this file is left out, otherwise the next ones would fail as well. */
const ONLY_THIS = ['no_picture', 'too_large'];

const isPicture = ({ name }) => SUFFIXES.some((suffix) => name.toLowerCase().endsWith(suffix));

/**
 * ``app`` has what this needs from the page: ``prepare`` a target, ``send`` a file, the ids that are ``waiting`` in the
 * app and those that ``failed``, ``whenConnected``, the ``target`` for a place on the page,
 * ``tell`` a message, ``made`` with the number of photos, ``done`` for the end, and ``render``.
 */
export function createImports(app) {
  const queue = []; // files that are not sent yet, with their targets
  const sent = new Set(); // ids of those that the app has
  const made = new Map(); // how many photos were made of them, and how many were left out
  const state = { total: 0, begun: 0, isSending: false };
  /** Files that the folder has already. They are only sent again if somebody wants this. */
  let known = [];

  const reset = () => {
    Object.assign(state, { total: 0, begun: 0 });
    sent.clear();
    made.clear();
  };

  /** Everything is over once the app has made photos of all files. */
  function follow() {
    // The app only knows the last ones.
    for (const [id, counts] of Object.entries(app.made())) if (sent.has(id)) made.set(id, counts);
    if (!state.total || state.isSending || queue.length) return;
    if ([...sent].some((id) => app.waiting().includes(id))) return;
    const n = [...sent].filter((id) => !app.failed().includes(id)).length;
    const { arePhotos } = state;
    const [photos, left] = [0, 1].map((which) =>
      [...made.values()].reduce((sum, counts) => sum + counts[which], 0),
    );
    reset();
    if (n) app.done({ n, photos: arePhotos && photos, left });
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
      const values = { kind, folder, ...(photo && { photo }), others };
      const answer = await app.send(file, { ...values, name: file.name, anyway });
      if (answer?.id) return sent.add(answer.id);
      // The answer to the last try was lost, so this is the same file.
      if (answer?.known && n > 1) return (state.total -= 1);
      state.total -= answer ? 1 : 0;
      if (answer?.known) return known.push({ ...entry, photo: answer.known });
      if (answer) {
        app.tell(`message_${answer.key}`, answer.params, true);
        if (!ONLY_THIS.includes(answer.key)) state.total -= queue.splice(1).length;
        return;
      }
      const isGone = await file.slice(0, 1).arrayBuffer().then(() => false, () => true);
      if (isGone || (n >= TRIES && app.isConnected())) {
        state.total -= 1;
        app.tell('message_not_sent', { name: file.name }, true);
        return;
      }
      await new Promise((go) => setTimeout(go, PAUSE));
    }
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
      for (const target of new Set([...queue, ...known].map((entry) => entry.target))) {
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
      const waiting = [...sent].filter((id) => app.waiting().includes(id)).length;
      const { total, begun } = state;
      return { done: Math.max(0, total - queue.length - waiting), total, begun };
    },
    get known() {
      return known;
    },
    again() {
      for (const { file, target } of known.splice(0)) add([file], target, true);
    },
    forget() {
      known = [];
    },
  };
}
