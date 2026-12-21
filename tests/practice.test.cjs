// node --test tests/practice.test.cjs
// Control message arrival order without a server, a browser, or a real timer.
const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const path = require('node:path');

const script = fs.readFileSync(path.join(__dirname, '../server/practice/app.js'), 'utf8');
const first = {
  type: 'reset_result',
  task_id: 'task_1',
  done: false,
  task_instructions: 'Set priority',
  tickets_remaining: 2,
  ticket: {
    ticket_id: 'a1',
    subject: 'Help',
    customer_name: 'Taylor',
    body: 'Original',
    customer_tier: 'free',
    previous_tickets: 0,
    channel: 'email',
  },
};

async function desk() {
  const controls = new Map();
  const sockets = [];
  class Socket extends EventTarget {
    static OPEN = 1;
    readyState = 1;
    sent = [];
    constructor() {
      super();
      sockets.push(this);
    }
    send(data) {
      this.sent.push(JSON.parse(data));
    }
    reply(data) {
      this.dispatchEvent(new MessageEvent('message', { data: JSON.stringify(data) }));
    }
    close() {
      if (this.readyState === 3) return;
      this.readyState = 3;
      this.dispatchEvent(new Event('close'));
    }
  }
  const element = (id) => {
    if (!controls.has(id)) controls.set(id, { setAttribute() {}, value: '' });
    return controls.get(id);
  };
  const context = vm.createContext({
    document: { getElementById: element, querySelectorAll: () => [] },
    fetch: () => new Promise(() => {}),
    location: { href: 'http://localhost/practice' },
    WebSocket: Socket,
    URL,
    window: { scrollTo() {} },
    FormData: class {
      *[Symbol.iterator]() {
        yield ['priority', 'P2_MEDIUM'];
      }
    },
    setTimeout: () => 1,
    clearTimeout() {},
  });
  const run = (text) => vm.runInContext(text, context);
  run(script);
  // Replace rendering only. The form submission, replay and socket handlers are unmodified.
  run('options = {}; displayTicket = () => { get("draft").value = "" }; displayResult = () => {}');
  const start = run('connect({id:"task_1"},42)');
  sockets[0].reply(first);
  await start;
  assert.equal(run('current.ticket.body'), 'Original');
  return { run, sockets, element };
}

test('closing a previous socket does not allow another reset to overtake the pending queue', async () => {
  const { run, sockets, element } = await desk();
  const next = run('connect(exercise,11)');
  sockets[0].close();
  assert.equal(element('setupButton').disabled, true);
  await run('connect(exercise,12)');
  assert.equal(sockets.length, 2);
  sockets[1].reply(first);
  await next;
  assert.equal(run('seed'), 11);
  assert.equal(element('setupButton').disabled, false);
});

for (const patch of [
  { body: 'Revised' },
  { customer_name: 'Sam' },
  { customer_tier: 'pro' },
  { previous_tickets: 4 },
]) {
  test('a reconnect cannot silently replace ' + Object.keys(patch)[0], async () => {
    const { run, sockets, element } = await desk();
    element('draft').value = 'Preserve this answer';
    sockets[0].close();
    const next = element('retry').onclick();
    sockets[1].reply({ ...first, ticket: { ...first.ticket, ...patch } });
    await next;
    assert.match(element('status').textContent, /queue has changed/);
    assert.equal(element('draft').value, 'Preserve this answer');
    assert.equal(element('actionFields').disabled, true);
    assert.equal(sockets[1].readyState, 3);
    assert.equal(run('current.ticket.body'), 'Original');
  });
}

test('a previously graded ticket is compared before its confirmed answer is replayed', async () => {
  const { run, sockets, element } = await desk();
  const submit = element('action').onsubmit({ preventDefault() {} });
  sockets[0].reply({
    ...first,
    type: 'step_result',
    ticket: { ...first.ticket, ticket_id: 'a2' },
    reward: 1,
    metadata: { field_scores: { priority: 1 }, grade_feedback: 'Priority: correct', penalties: [] },
  });
  await submit;
  sockets[0].close();
  const retry = element('retry').onclick();
  sockets[1].reply({ ...first, ticket: { ...first.ticket, body: 'Revised' } });
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(sockets[1].sent.length, 1);
  await retry;
  assert.match(element('status').textContent, /queue has changed/);
  assert.equal(run('current.ticket.ticket_id'), 'a2');
});

test('a changed breakdown cannot pass replay by keeping the same total', async () => {
  const { run, sockets, element } = await desk();
  const submit = element('action').onsubmit({ preventDefault() {} });
  const approved = {
    ...first,
    type: 'step_result',
    ticket: { ...first.ticket, ticket_id: 'a2' },
    reward: 0.5,
    metadata: {
      field_scores: { priority: 1, category: 0 },
      grade_feedback: 'Priority: correct',
      penalties: [],
    },
  };
  sockets[0].reply(approved);
  await submit;
  sockets[0].close();
  const retry = element('retry').onclick();
  sockets[1].reply(first);
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(sockets[1].sent.length, 2);
  sockets[1].reply({
    ...approved,
    metadata: { ...approved.metadata, field_scores: { priority: 0, category: 1 } },
  });
  await retry;
  assert.match(element('status').textContent, /queue has changed/);
  assert.equal(run('records[0].fields.priority'), 1);
});

test('the same fields in another order keep the draft editable', async () => {
  const { sockets, element } = await desk();
  element('draft').value = 'Preserve this answer';
  sockets[0].close();
  const retry = element('retry').onclick();
  sockets[1].reply({
    ...first,
    ticket: Object.fromEntries(Object.entries(first.ticket).reverse()),
  });
  await retry;
  assert.equal(element('actionFields').disabled, false);
  assert.equal(element('draft').value, 'Preserve this answer');
});
