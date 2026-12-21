'use strict';

const get = (id) => document.getElementById(id);
const make = (tag, value = '') => {
  const node = document.createElement(tag);
  node.textContent = value;
  return node;
};
const set = (id, text) => {
  get(id).textContent = text;
};
const pct = (value) =>
  new Intl.NumberFormat('en', { style: 'percent', maximumFractionDigits: 2 }).format(value);
const fieldNames = {
  priority: 'Priority',
  category: 'Category',
  sentiment: 'Sentiment',
  assigned_team: 'Assign to',
  decision: 'Decision',
  draft_response: 'Draft reply',
  escalation_reason: 'Escalation reason',
};
const labels = {
  ACCOUNT_MGMT: 'Account management',
  TIER1_SUPPORT: 'Tier 1 support',
  AUTO_RESOLVE: 'Resolve automatically',
};
function words(raw) {
  if (labels[raw]) return labels[raw];
  const text = raw.toLowerCase().replaceAll('_', ' ');
  return text.charAt(0).toUpperCase() + text.slice(1);
}

let options,
  exercise,
  seed = 42,
  session,
  current;
let records = [];
let pending = false;
let reviewing = false;

function announce(message = '', reconnect = false) {
  set('status', message);
  get('notice').hidden = !message;
  get('retry').hidden = !reconnect;
}
function busy(value) {
  pending = value;
  get('setupButton').disabled = value || !options;
  get('actionFields').disabled = value || session?.readyState !== WebSocket.OPEN;
  get('submit').disabled = value || reviewing || current?.done;
  get('retry').disabled = value;
  get('action').setAttribute('aria-busy', String(value));
}

function addChoice(field) {
  const choices = options.choices[field];
  if (field === 'priority') {
    const list = get('priority');
    list.replaceChildren();
    for (const value of choices) {
      const [code, label] = value.split('_');
      const button = make('label'),
        input = make('input');
      input.type = 'radio';
      input.name = field;
      input.value = value;
      input.required = true;
      button.append(make('i'), make('b', code), make('span', words(label)), input);
      list.append(button);
    }
    return;
  }
  const group = make('div'),
    label = make('label', fieldNames[field]);
  label.htmlFor = field;
  const control = make(choices ? 'select' : 'textarea');
  control.name = control.id = field;
  control.required = true;
  group.append(label, control);
  get('extra').append(group);
  if (choices) {
    control.add(new Option('Choose…', '', true, true));
    for (const value of choices) control.add(new Option(words(value), value));
  } else {
    control.maxLength = 4096;
    const hint = make('small');
    hint.id = field + 'Help';
    control.setAttribute('aria-describedby', hint.id);
    group.append(hint);
    const count = () => {
      const n = Array.from(control.value.trim()).length;
      hint.textContent =
        field === 'draft_response'
          ? n + ' characters · Aim for 50–300'
          : 'Explain why a specialist should review this ticket.';
      control.setCustomValidity(control.value && !n ? 'Enter more than spaces.' : '');
    };
    control.oninput = count;
    count();
    if (field === 'escalation_reason') {
      const decision = get('decision');
      const sync = () => {
        group.hidden = decision.value !== 'ESCALATE';
        control.disabled = group.hidden;
        control.required = !group.hidden;
      };
      decision.onchange = sync;
      sync();
    }
  }
}

function row(list, label, value, detail = '') {
  const pair = make('div');
  pair.append(make('dt', label), make('dd', value));
  if (detail) {
    const text = make('dd', detail);
    text.className = 'detail';
    pair.append(text);
  }
  list.append(pair);
}

function progress() {
  const total = exercise.count;
  document.querySelector('.run').hidden = false;
  set('mode', { task_1: 'Priority', task_2: 'Routing', task_3: 'Full triage' }[exercise.id]);
  set(
    'number',
    current.done
      ? total + ' graded'
      : 'Ticket ' + (records.length + (reviewing ? 0 : 1)) + ' of ' + total,
  );
  const meter = get('segments');
  meter.replaceChildren();
  for (let i = 0; i < total; i++) {
    const mark = make('span');
    mark.className =
      i < records.length ? 'complete' : i === records.length && !reviewing ? 'current' : '';
    meter.append(mark);
  }
  get('review').disabled = !records.length;
  set('review', records.length ? 'Review (' + records.length + ')' : 'Review');
}

function displayTicket(focus = true) {
  reviewing = false;
  const t = current.ticket;
  get('desk').hidden = false;
  get('result').hidden = true;
  set('ticket', t.ticket_id);
  set('channel', words(t.channel));
  set('subject', t.subject);
  set('customer', t.customer_name);
  set('tier', words(t.customer_tier) + ' plan');
  set('body', t.body);
  const facts = get('facts');
  facts.replaceChildren();
  row(facts, 'Account age', t.account_age_days + (t.account_age_days === 1 ? ' day' : ' days'));
  row(facts, 'Prior tickets', t.previous_tickets);
  row(facts, 'Attachments', t.has_attachments ? 'Yes' : 'None');
  get('extra').replaceChildren();
  for (const field of exercise.fields) addChoice(field);
  get('guide').querySelector('details').open = false;
  set('instructions', current.task_instructions);
  get('heuristic').hidden = !exercise.fields.includes('draft_response');
  get('guideButton').disabled = false;
  get('submit').disabled = false;
  progress();
  if (focus) {
    get('subject').focus({ preventScroll: true });
    window.scrollTo(0, 0);
  }
}

function displayResult() {
  reviewing = true;
  const record = records.at(-1);
  get('desk').hidden = true;
  get('result').hidden = false;
  progress();
  const done = current.done;
  set('graded', done ? 'QUEUE COMPLETE' : 'TICKET ' + records.length + ' GRADED');
  set(
    'resultTitle',
    done
      ? 'Queue score · ' + pct(current.metadata.episode_score)
      : 'Ticket score · ' + pct(record.score),
  );
  set(
    'last',
    done
      ? 'Last ticket · ' + record.ticket.subject + ' · ' + pct(record.score)
      : record.ticket.subject,
  );
  const scores = get('scores');
  scores.replaceChildren();
  for (const [field, score] of Object.entries(record.fields)) {
    const label = fieldNames[field] || words(field);
    const input = record.action[field];
    const choice = options.choices[field] && input ? ' · ' + words(input) : '';
    const detail = score === 1 ? '' : (record.details?.[field] || '').replaceAll('_', ' ');
    row(
      scores,
      label + choice,
      pct(score),
      detail ? detail[0].toUpperCase() + detail.slice(1) : '',
    );
  }
  get('penalties').replaceChildren(...record.penalties.map((text) => make('li', text)));
  set('next', done ? 'Review queue' : 'Next ticket →');
  get('export').hidden = !done;
  get('resultTitle').focus({ preventScroll: true });
  window.scrollTo(0, 0);
}

function review() {
  set(
    'average',
    pct(records.reduce((sum, r) => sum + r.score, 0) / records.length) +
      ' average · ' +
      records.length +
      ' of ' +
      exercise.count +
      ' graded · Seed ' +
      seed,
  );
  const list = get('records');
  list.replaceChildren();
  records.forEach((r, i) => {
    const details = make('details');
    details.open = i === records.length - 1;
    details.append(make('summary', i + 1 + '. ' + r.ticket.subject + ' · ' + pct(r.score)));
    const body = make('p', r.ticket.body);
    body.className = 'original';
    details.append(body);
    for (const [name, value] of Object.entries(r.action)) {
      const item = make('p');
      item.className = 'decision';
      item.append(
        make('b', fieldNames[name] + ' · '),
        document.createTextNode(options.choices[name] ? words(value) : value),
      );
      details.append(item);
    }
    for (const [key, score] of Object.entries(r.fields)) {
      const detail = r.details?.[key];
      details.append(
        make(
          'p',
          fieldNames[key] +
            ' · ' +
            pct(score) +
            (detail ? ' · ' + detail.replaceAll('_', ' ') : ''),
        ),
      );
    }
    for (const text of r.penalties) details.append(make('p', text));
    list.append(details);
  });
  get('history').showModal();
}

// Each tab owns a private socket. Never use the HTTP session cookie for practice.
const failure = 'The simulator disconnected. Reconnect to continue with this draft.';
function send(socket, payload) {
  return new Promise((resolve, reject) => {
    let settled = false;
    const finish = (error, result) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      socket.removeEventListener('message', read);
      socket.removeEventListener('close', interrupted);
      socket.removeEventListener('open', write);
      if (error) reject(error);
      else resolve(result);
    };
    const interrupted = () => finish(new Error(failure));
    const timer = setTimeout(() => {
      interrupted();
      socket.close();
    }, 12000);
    const read = (event) => {
      let message;
      try {
        message = JSON.parse(event.data);
      } catch {
        interrupted();
        socket.close();
        return;
      }
      if (message.type === 'error') finish(new Error(message.error));
      else if (message.type === payload.type + '_result') finish(null, message);
      else {
        interrupted();
        socket.close();
      }
    };
    const write = () => {
      try {
        socket.send(JSON.stringify(payload));
      } catch {
        interrupted();
      }
    };
    socket.addEventListener('close', interrupted);
    socket.addEventListener('message', read);
    if (socket.readyState === WebSocket.CONNECTING) socket.addEventListener('open', write);
    else if (socket.readyState === WebSocket.OPEN) write();
    else interrupted();
  });
}

// TicketData and the grader's field scores are flat JSON objects. Compare all
// values, even when a new server serializes the fields in a different order.
function sameFields(left, right) {
  if (!left || !right) return left === right;
  const keys = Object.keys(left);
  return keys.length === Object.keys(right).length && keys.every((key) => left[key] === right[key]);
}

async function connect(task, nextSeed, resume = false) {
  if (pending) return;
  busy(true);
  announce(resume ? 'Restoring the queue…' : 'Opening a queue…');
  let candidate;
  try {
    const url = new URL('ws', location.href);
    url.protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
    candidate = new WebSocket(url);
    let observation = await send(candidate, { type: 'reset', task_id: task.id, seed: nextSeed });
    if (resume) {
      // Recreate only acknowledged answers. A submission interrupted in flight
      // stays in the form until the user explicitly submits again.
      const mismatch = new Error(
        'The queue has changed. Keep your answers open or start a new queue.',
      );
      for (const record of records) {
        if (!sameFields(observation.ticket, record.ticket)) throw mismatch;
        observation = await send(candidate, { type: 'step', action: record.action });
        if (
          observation.reward !== record.score ||
          !sameFields(observation.metadata?.field_scores, record.fields)
        )
          throw mismatch;
      }
      if (
        !sameFields(observation.ticket, current.ticket) ||
        observation.task_id !== current.task_id ||
        observation.task_instructions !== current.task_instructions ||
        observation.tickets_remaining !== current.tickets_remaining ||
        observation.done !== current.done
      )
        throw mismatch;
    }
    session?.close();
    session = candidate;
    session.addEventListener('close', () => {
      // An active reset or submission owns the busy state until its own
      // promise settles. A previous connection cannot release its lock.
      if (pending || candidate !== session || current.done) return;
      busy(false);
      announce(failure, true);
    });
    current = observation;
    exercise = task;
    seed = nextSeed;
    if (!resume) {
      records = [];
      displayTicket(false);
      window.scrollTo(0, 0);
    }
    announce();
  } catch (error) {
    candidate?.close();
    announce(error.message || failure, session?.readyState !== WebSocket.OPEN);
  } finally {
    busy(false);
  }
}

get('action').onsubmit = async (event) => {
  event.preventDefault();
  if (pending || reviewing || current.done) return;
  const action = Object.fromEntries(new FormData(event.currentTarget));
  busy(true);
  const t = current.ticket;
  try {
    const result = await send(session, { type: 'step', action });
    const m = result.metadata;
    records.push({
      ticket: t,
      details: m.field_feedback,
      action,
      score: result.reward,
      fields: m.field_scores,
      feedback: m.grade_feedback,
      penalties: m.penalties,
    });
    current = result;
    announce();
    displayResult();
  } catch (error) {
    announce(error.message, session?.readyState !== WebSocket.OPEN);
    get('notice').scrollIntoView({ block: 'center' });
  } finally {
    busy(false);
  }
};

get('setupButton').onclick = () => {
  get('task').value = exercise?.id ?? options.tasks[0].id;
  get('seed').value = seed;
  get('discard').hidden = !current;
  get('settings').showModal();
};
get('setup').onsubmit = (event) => {
  event.preventDefault();
  get('settings').close();
  connect(
    options.tasks.find((item) => item.id === get('task').value),
    get('seed').valueAsNumber,
  );
};
get('guideButton').onclick = () => get('guide').showModal();
get('review').onclick = review;
get('next').onclick = () => (current.done ? review() : displayTicket());
get('export').onclick = () => {
  const data = JSON.stringify(
    {
      task_id: exercise.id,
      seed,
      score: current.metadata.episode_score,
      // Keep extra customer context in memory only. The download retains the original shape.
      records: records.map(({ ticket, details, ...graded }) => ({
        id: ticket.ticket_id,
        subject: ticket.subject,
        message: ticket.body,
        ...graded,
      })),
    },
    null,
    2,
  );
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([data], { type: 'application/json' }));
  link.download = 'triage-' + exercise.id + '-' + seed + '.json';
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 5000);
};
document
  .querySelectorAll('[data-dismiss]')
  .forEach((button) => (button.onclick = () => button.closest('dialog').close()));

async function init() {
  try {
    const response = await fetch('practice/options');
    if (!response.ok) throw new Error('Options unavailable');
    options = await response.json();
    get('task').replaceChildren();
    for (const task of options.tasks)
      get('task').add(new Option(task.title + ' · ' + task.count + ' tickets', task.id));
    await connect(options.tasks[0], seed);
  } catch {
    announce('Could not load the exercises. Check the simulator connection.', true);
  }
}
get('retry').onclick = () =>
  options ? connect(exercise ?? options.tasks[0], seed, Boolean(current)) : init();
init();
