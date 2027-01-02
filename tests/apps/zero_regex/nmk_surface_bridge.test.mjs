// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { randomBytes } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { request } from 'node:http';
import { PassThrough } from 'node:stream';
import test from 'node:test';
import { createJsonRpcStdioMcpClient, createOpenJiuwenMcpBackend, createOpenSkydiveMcpBackend,
  FORBIDDEN_MCP_TOOLS, normalizeDesktopAxControls } from './nmk_mcp_desktop_drivers.mjs';
import { createSurfaceHostDaemon, createVirtualFramebufferBackend, buildOsActionCommands } from './nmk_surface_host_daemon.mjs';
import { validateBridgeOrigin, connectHttpSurfaceBridge, encodeRgbaToBmpDataUrl, decodeBmpDataUrlToRgba }
  from '../../../apps/vlive/web/lib/surface_bridge_client.mjs';
import { RemoteSurface, attachRemoteSurface, REMOTE_CAPTURE_MIN_GAP_MS, ONLY_A_PERSON_REFUSAL,
  COMMIT_HOLD_REFUSAL } from '../../../apps/vlive/web/tasks/job/remote_surface.mjs';
import { createGameplayTracker } from '../../../apps/vlive/web/tasks/job/gameplay.mjs';

const token = () => randomBytes(24).toString('hex');
const sleep = ms => new Promise(ok => setTimeout(ok, ms));
const auth = key => ({ Authorization: 'Bearer ' + key, 'X-VLive-Surface-Protocol': '1' });
const denied = { code: 'SUBAGENT_DELEGATION_FORBIDDEN' };
const secret = 'private-placeholder-789';
function rpc(names, tool) {
  const stdin = new PassThrough(), stdout = new PassThrough(), messages = [], calls = [];
  const client = createJsonRpcStdioMcpClient({ stdin, stdout });
  stdin.on('data', raw => {
    const { jsonrpc, method, params, id } = JSON.parse(raw);
    assert.equal(jsonrpc, '2.0'); messages.push(method);
    let result;
    if (method === 'initialize') {
      assert.equal(params.protocolVersion, '2024-11-05');
      result = { protocolVersion: params.protocolVersion, capabilities: { tools: {} } };
    } else if (method === 'notifications/initialized') return;
    else if (method === 'tools/list') result = { tools: names.map(n => typeof n === 'string' ? { name: n } : n) };
    else {
      assert.equal(method, 'tools/call'); calls.push(params);
      const value = tool(params.name, params.arguments);
      result = { content: [{ type: 'text', text: JSON.stringify(value) }] };
    }
    const reply = Buffer.from(JSON.stringify({ jsonrpc: '2.0', id, result }) + '\n');
    for (let i = 0; i < reply.length; i += 19) stdout.write(reply.subarray(i, i + 19));
  });
  return { client, messages, calls };
}
async function setup(t, backend, options = {}, hostOptions = {}) {
  const authToken = token(), paths = [], host = await createSurfaceHostDaemon({ backend, authToken, ...hostOptions });
  let surface, ended = 0, now = 1000;
  t.after(async () => {
    try { await surface?.close(); if (surface) assert.equal(ended, 1); } finally { await host.close(); }
  });
  const nowFn = () => now, wait = async ms => { now += ms; };
  const bridge = await connectHttpSurfaceBridge({ bridgeOrigin: host.origin, authToken, sleepFn: wait, nowFn,
    fetchFn: (url, opts) => {
      assert.equal(opts.headers.Authorization, 'Bearer ' + authToken);
      assert.equal(opts.headers['X-VLive-Surface-Protocol'], '1');
      assert.equal(opts.redirect, 'error'); paths.push(new URL(url).pathname);
      return fetch(url, opts);
    } });
  surface = new RemoteSurface(bridge, () => ended++, options);
  return { host, authToken, bridge, surface, paths, nowFn, wait };
}
function raw(host, path, headers, data) {
  return new Promise((ok, bad) => {
    const req = request(host.origin + '/v1/surface/' + path, { method: data ? 'POST' : 'GET', headers, agent: false }, res => {
      const body = []; res.on('data', b => body.push(b));
      res.on('end', () => ok({ status: res.statusCode, data: JSON.parse(Buffer.concat(body)) }));
    });
    req.on('error', bad); req.end(data && JSON.stringify(data));
  });
}
test('origins and bearer tokens fail before I/O, requests have a deadline', async () => {
  for (const o of ['http://127.0.0.1:91', 'https://localhost', 'http://[::1]:8006']) assert.equal(validateBridgeOrigin(o), o);
  for (const o of ['file:///x', 'https://elsewhere.invalid', 'http://user:pass@localhost', 'http://127.0.0.1.evil',
    'http://localhost?a=1', 'http://127.0.0.1/path']) assert.throws(() => validateBridgeOrigin(o));
  const remote = 'https://remote.invalid', bridgeOrigin = 'http://localhost';
  assert.equal(validateBridgeOrigin(remote, { allowRemoteHost: true }), remote);
  for (const authToken of ['', undefined, '123456789012345'])
    await assert.rejects(connectHttpSurfaceBridge({ bridgeOrigin, authToken, fetchFn: () => assert.fail() }), TypeError);
  await assert.rejects(connectHttpSurfaceBridge({ bridgeOrigin, authToken: token(), timeoutMs: 20,
    fetchFn: () => new Promise(() => {}) }), { code: 'bridge_timeout' });
});
test('32-bit BMP preserves BGRA channels, top and bottom row order, alpha and rejects corruption', () => {
  const frame = { width: 2, height: 2, data: Uint8Array.from({ length: 16 }, (_, i) => 17 * i) };
  const url = encodeRgbaToBmpDataUrl(frame);
  assert.deepEqual(decodeBmpDataUrlToRgba(url), frame);
  const bytes = Buffer.from(url.split(',')[1], 'base64'), prefix = 'data:image/bmp;base64,';
  assert.equal(bytes.length, 70); assert.equal(bytes.readInt32LE(22), -2);
  assert.deepEqual([...bytes.subarray(54, 58)], [34, 17, 0, 51]);
  const rows = Buffer.concat([bytes.subarray(0, 54), bytes.subarray(62), bytes.subarray(54, 62)]);
  rows.writeInt32LE(2, 22);
  assert.deepEqual(decodeBmpDataUrlToRgba(prefix + rows.toString('base64')), frame);
  for (const bad of [url.slice(0, -4), prefix + '???', 'data:image/png;base64,AAAA', null])
    assert.equal(decodeBmpDataUrlToRgba(bad), null);
  for (const offset of [0, 2, 10, 14, 18, 22, 26, 28, 30, 34]) {
    const bad = Buffer.from(bytes); bad[offset] ^= 1;
    assert.equal(decodeBmpDataUrlToRgba(prefix + bad.toString('base64')), null);
  }
});
test('AX roles, nested bounds, credential redaction and structural holds normalize with contain fit', () => {
  const roles = ['AXSecureTextField', 'PasswordBox', 'password text', 'AXTextField', 'AXTextArea', 'Edit', 'Document', 'entry', 'text'];
  const holds = [{ asks: true }, { isDestructive: true }, { priceAmount: 0 }, { isPurchase: true }, { isPrivilegeEscalation: true },
    { requiresConfirmation: true }, ...['irreversible_commit', 'destructive_delete', 'security_bypass'].map(risk => ({ risk }))];
  const ctls = normalizeDesktopAxControls([{ children: roles.map((role, i) => ({ role, value: i < 3 ? secret : 'ordinary' })) },
    ...holds.map(h => ({ role: 'button', name: '○', ...h })), { role: 'AXLink', name: 'Open', bounds: [300, 150, 60, 30] },
    { role: 'MenuItem', name: 'Buy', risk: 'cart_or_draft' }, { role: 'text', secure: true, children: [{ role: 'text', value: secret, focused: true }] }]);
  assert.equal(ctls.length, roles.length + holds.length + 3);
  assert.ok(ctls.at(-1).focused && !JSON.stringify(ctls).includes(secret));
  assert.ok(ctls.slice(0, 9).every((c, i) => c.n === i + 1 && c.isEditable && c.isPersonal === (i < 3)));
  assert.ok(ctls.slice(9, -3).every(c => c.asks && c.kind === 'button'));
  assert.deepEqual(ctls.at(-3).box, [100, 110, 20, 10]);
  assert.equal(ctls.at(-3).kind, 'link'); assert.equal(ctls.at(-2).asks, false);
});
for (const os of ['linux', 'macos', 'windows']) test('Read, directed Act and Check on ' + os + ' prevent secret and purchase inputs', async t => {
  const [read, act, check] = os === 'macos' ? ['computer_read', 'computer_act', 'computer_check'] : ['read_state', 'act', 'check_state'];
  const state = { windowTitle: 'Notes 📝', nodes: [
    { role: 'AXButton', name: 'Save Note', id: 'note', tag: 'save', bounds: [90, 60, 150, 90] },
    { role: 'button', name: 'Buy Pro $19.99', isPurchase: true, id: 'buy', bounds: [300, 120, 120, 60] },
    os === 'linux' ? { role: 'password text', value: secret, id: 'password' } :
      os === 'macos' ? { AXRole: 'AXSecureTextField', AXValue: secret, AXIdentifier: 'pw' } :
        { ControlType: 'PasswordBox', Value: secret, AutomationId: 'pw' },
    { role: 'Edit', name: 'Note', id: 'text' },
  ] };
  let changed = true;
  const mock = rpc([read, { name: act, supportsText: true }, check],
    n => n === read ? state : n === check ? { changed, receiptText: 'Checked' } : { ok: true });
  const backend = await createOpenJiuwenMcpBackend({ mcpClient: mock.client, os, peekScope: () => state });
  const { surface, bridge, paths } = await setup(t, backend);
  const prior = () => 7, target = { tabCall: prior }, detach = attachRemoteSurface(surface, target);
  const look = await target.tabCall('open', []);
  assert.equal(look.controls[0].name, state.windowTitle);
  assert.ok(look.controls[2].asks && bridge.remoteMeta.hasAccessibilityTree); assert.equal(look.controls[3].value, '');
  assert.ok(!JSON.stringify(bridge.getLastObservation()).includes(secret));
  const count = paths.length;
  for (const step of [{ do: 'type', on: 3, text: secret }, { do: 'key', on: 3, key: '7' },
    { do: 'click', on: 3 }, { do: 'dictate', on: 3, text: secret }]) {
    const r = await target.tabCall('act', step);
    assert.equal(r.result, ONLY_A_PERSON_REFUSAL); assert.equal(r.driverReceipt.code, 'REFUSED');
  }
  for (const step of [{ on: 2 }, { on: 'buy', approvedCommit: 'true' }, { point: [110, 110] }, { on: 1, point: [110, 110] }]) {
    const r = await surface.act({ do: 'click', ...step });
    assert.equal(r.result, COMMIT_HOLD_REFUSAL); assert.equal(r.driverReceipt.code, 'AWAITING_CONFIRMATION');
  }
  assert.equal(paths.length, count); assert.deepEqual(mock.calls.map(c => c.name), [read]);
  const save = await target.tabCall('act', { do: 'click', on: 'save' });
  assert.deepEqual([save.driverReceipt.status, save.driverReceipt.targetChanged, surface.captureStats.captures], ['ok', true, 1]);
  assert.deepEqual(mock.calls.map(c => c.name), [read, act, check]); assert.equal(mock.calls[1].arguments.elementId, 'note');
  state.nodes[0].name = 'Save Note (2)';
  assert.equal((await surface.act({ do: 'click', on: 'save' })).receiptStatus, 'ok');
  state.nodes[1].name = 'Buy Pro $45.99';
  assert.equal((await surface.act({ do: 'click', on: 2, approvedCommit: true })).reason, 'target_changed');
  await surface.look();
  assert.equal((await surface.act({ do: 'click', on: 2, approvedCommit: true })).receiptStatus, 'ok');
  assert.equal(mock.calls.at(-2).arguments.elementId, 'buy');
  assert.equal((await surface.act({ do: 'type', on: 4, text: 'hello' })).changed, true);
  assert.equal(mock.calls.at(-2).arguments.text, 'hello');
  changed = false;
  assert.equal((await surface.act({ do: 'click', on: 1 })).receiptStatus, 'noop');
  state.nodes[2].children = [{ role: 'text', id: 'child', value: secret }];
  if (os === 'macos') state.focusedElementId = 'child';
  else { state.isSensitiveFocus = true; state.nodes[3].value = secret; }
  await bridge.sleepFn(556); assert.ok(!JSON.stringify(await surface.look()).includes(secret));
  assert.equal((await surface.act({ do: 'type', text: secret })).result, ONLY_A_PERSON_REFUSAL);
  assert.ok(!JSON.stringify(mock.calls).includes(secret));
  assert.throws(() => target.tabCall('constructor'));
  detach(); detach(); assert.equal(target.tabCall, prior);
});
test('forbidden MCP tools are rejected before even starting the connection', async () => {
  const names = [...FORBIDDEN_MCP_TOOLS, 'run_agent_extra', 'autonomous_schedule', 'OPENSKYDIVE_ACT', 'BASH', 'another_planner', 'act'];
  const { client, calls, messages } = rpc(names, () => ({}));
  try {
    for (const name of names.slice(0, -1)) await assert.rejects(client.callTool(name), denied);
    assert.equal(messages.length, 0);
    await Promise.all([client.connect(), client.connect()]);
    assert.deepEqual(messages, ['initialize', 'notifications/initialized', 'tools/list']);
    for (const name of names.slice(0, -1)) await assert.rejects(client.callTool(name), denied);
    await assert.rejects(client.callTool('act', { action: 'run_task' }), denied);
    await assert.rejects(client.callTool('act', { action: 'click', command: 'not input' }), denied);
    assert.deepEqual(calls, []);
  } finally { client.close(); }
});
test('stdio deadlines and early EOF reject pending work and notify once', async () => {
  for (const eof of [false, true]) {
    const stdin = new PassThrough(), stdout = new PassThrough();
    let closed = 0;
    const client = createJsonRpcStdioMcpClient({ stdin, stdout, timeoutMs: 30, onClose: () => closed++ });
    const attempt = client.connect();
    if (eof) stdout.end();
    await assert.rejects(attempt, { code: eof ? 'MCP_CLOSED' : 'MCP_TIMEOUT' });
    client.close(); client.close(); assert.equal(closed, 1);
  }
});
test('openSkydive pairs low-level gestures, blocks planning and wipes blackout frames', async t => {
  const tools = ['observe', 'click', 'drag', 'scroll', 'press', 'type_text'].map(name => 'openskydive_' + name);
  const pictureDataUrl = encodeRgbaToBmpDataUrl({ width: 1, height: 1, data: [20, 60, 90, 255] });
  const data = { windowTitle: 'Notes', pictureDataUrl, controls: [{ kind: 'button', name: 'Select', box: [450, 150, 60, 60] }] };
  const names = ['run_task', 'bash', 'openskydive_act'];
  const mock = rpc([...tools, ...names], name => name === tools[0] ? data : { checkReceipt: { changed: true } });
  const backend = await createOpenSkydiveMcpBackend({ mcpClient: mock.client });
  const { surface, bridge } = await setup(t, backend);
  for (const name of names) await assert.rejects(mock.client.callTool(name), denied);
  assert.ok((await surface.open()).picture.startsWith('data:image/bmp'));
  for (const step of [{ do: 'click', on: 1, button: 'right' }, { do: 'drag', from: [200, 200], to: [400, 260] },
    { do: 'scroll', dy: 80 }, { do: 'key', key: 'Ctrl+a' }, { do: 'dictate', text: 'un café' }]) {
    const r = await surface.act(step);
    assert.equal(r.driverReceipt.status, 'ok', r.result);
  }
  const effects = mock.calls.filter(c => c.name !== tools[0]);
  assert.deepEqual(effects.map(c => c.name), tools.slice(1));
  assert.deepEqual(effects[0].arguments, { x: 480, y: 180, button: 'right' });
  assert.deepEqual(effects[1].arguments, { start_x: 600, start_y: 420, end_x: 1200, end_y: 600, button: 'left' });
  assert.deepEqual([effects[2].arguments.direction, effects[3].arguments.key, effects[4].arguments.text], ['down', 'ctrl+a', 'un café']);
  for (const flag of ['privacyBlackout', 'excludedApp']) {
    data[flag] = true; await bridge.sleepFn(556);
    const obs = await surface.look();
    assert.equal(obs.picture, ''); assert.equal(obs.controls[0].accessDenied, true);
    assert.equal(obs.controls.length, 1); assert.equal((await surface.sampleGameSurface()).luma16x16, null);
    assert.deepEqual(bridge.getLastObservation().controls, []);
    assert.equal((await surface.act({ do: 'click', x: 320, y: 240 })).receiptStatus, 'refused');
    delete data[flag];
  }
  assert.equal(mock.calls.filter(c => c.name !== tools[0]).length, 5);
});
test('a compensating openSkydive release discards a half gesture', async () => {
  const mock = rpc(['openskydive_screenshot', 'openskydive_click', 'openskydive_drag'], () => ({}));
  const b = await createOpenSkydiveMcpBackend({ mcpClient: mock.client });
  try {
    await b.observe();
    await b.sendEvent({ type: 'mouse_down', button: 'left', x: 10, y: 20 });
    await b.sendEvent({ type: 'mouse_move', x: 80, y: 100 });
    await b.sendEvent({ type: 'mouse_up', button: 'left', x: 80, y: 100, emergency: true });
    assert.deepEqual(mock.calls.map(c => c.name), ['openskydive_screenshot']);
  } finally { await b.close(); }
});
test('one capture cache serves look and sampling, invalidation waits for the gap, and luma determines outcomes', async t => {
  const backend = createVirtualFramebufferBackend(), { surface, wait, nowFn } = await setup(t, backend, { gameSurface: true });
  const view = await surface.open(['gamePlay']);
  assert.deepEqual(view.controls[0].primaryGameRect, { x: 0, y: 0, w: 640, h: 480 });
  assert.equal(view.scale, 1); assert.equal(view.part.height, 480);
  const [again, sample] = await Promise.all([surface.look(), surface.sampleGameSurface()]);
  assert.deepEqual([sample.visualSensing, sample.active, sample.luma16x16.length], ['remote_rgba', true, 256]);
  assert.equal(again, view); await wait(555); assert.equal(await surface.look(), view); assert.equal(surface.captureStats.count, 1);
  const still = await surface.act({ do: 'hover', point: [120, 100] });
  assert.equal(still.receiptStatus, 'noop'); assert.equal(still.driverReceipt.changed, false);
  assert.equal(nowFn(), 1556); assert.equal(surface.captureStats.count, 2);
  const moved = await surface.act({ do: 'key', key: 'ArrowRight' });
  assert.deepEqual([moved.receiptStatus, moved.driverReceipt.targetChanged, moved.driverReceipt.formSubmitted], ['ok', true, false]);
  assert.equal(surface.captureStats.minGapMs, REMOTE_CAPTURE_MIN_GAP_MS);
  await wait(556);
  const views = await Promise.all(Array.from({ length: 12 }, () => surface.look()));
  assert.ok(views.every(v => v === views[0])); assert.equal(surface.captureStats.captures, 4);
});
test('response latency cannot shorten the interval between remote captures', async t => {
  const backend = createVirtualFramebufferBackend(), { surface, wait, nowFn } = await setup(t, backend);
  const starts = [], read = backend.observe.bind(backend);
  backend.observe = async () => {
    if (!starts.length) await wait(120);
    starts.push(nowFn()); return read();
  };
  await surface.open();
  await surface.act({ do: 'hover', x: 200, y: 220 });
  assert.equal(starts[1] - starts[0], REMOTE_CAPTURE_MIN_GAP_MS);
});
test('VM rejects bars, reserves once across concurrent submissions, preserves receipt and rejects replay', async t => {
  const backend = createVirtualFramebufferBackend({ kind: 'vm_remote' }), { surface, host, authToken } = await setup(t, backend);
  const { obsId: frameObsId } = await surface.open();
  const step = { do: 'click', button: 'right', point: [400, 276.67], frameObsId };
  for (const y of [59, 421]) assert.equal((await surface.act({ ...step, point: [250, y] })).reason, 'mapped_point_in_letterbox');
  assert.equal((await surface.act({ ...step, frameObsId: 'unknown' })).reason, 'stale_or_missing_frame_obs_id');
  assert.equal(backend.events.length, 0);
  const [r, duplicate] = await Promise.all([surface.act(step), surface.act(step)]);
  assert.deepEqual([r.receiptStatus, r.driverReceipt.frameObsId, r.mappedPoint.x, r.mappedPoint.y], ['ok', frameObsId, 1200, 650]);
  assert.equal(duplicate.reason, 'consumed_single_use_frame');
  assert.equal((await surface.act({ do: 'type', text: 'old' })).reason, 'consumed_single_use_frame');
  assert.deepEqual(backend.events.map(e => e.type), ['mouse_move', 'mouse_down', 'mouse_up']);
  assert.equal(backend.events[1].button, 'right');
  assert.equal((await raw(host, 'event', auth(authToken), { type: 'key_down', key: 'q', frameObsId })).status, 409);
  const next = await surface.look(); assert.notEqual(next.obsId, frameObsId);
  assert.ok((await surface.act({ do: 'drag', from: [160, 160], to: [320, 260], frameObsId: next.obsId })).changed);
});
test('GameplayTracker duplex norm1000 point and Q move the cursor before key dispatch', async t => {
  const backend = createVirtualFramebufferBackend({ kind: 'vm_remote' });
  const { surface } = await setup(t, backend, { gameSurface: true, coordinateSpace: 'norm1000' });
  await surface.open(['gamePlay']);
  const tracker = createGameplayTracker({ fixes: { gamePlay: true }, sampleSurface: () => surface.sampleGameSurface(),
    executeStep: step => surface.act(step), authorizeStep: () => ({ verdict: 'authorized' }) });
  tracker.overrideTempo('real_time');
  assert.equal((await surface.handleDuplexActCall(tracker, { argsJson: '{"do":"key","point":[625,500],"k":"Q"}' })).status, 'ok');
  assert.equal((await surface.handleDuplexActCall(tracker, { do: 'key', point: [620, null], k: 'Q' })).status, 'refused');
  assert.deepEqual(backend.events.map(e => e.type), ['mouse_move', 'key_down', 'key_up']);
  assert.deepEqual([backend.events[0].x, backend.events[0].y, backend.events[1].key], [1200, 540, 'q']);
  assert.equal((await surface.act({ do: 'key', key: 'Ctrl+r' })).receiptStatus, 'refused');
  await tracker.stop(() => surface.releaseHeldInputs());
});
test('host rejects invalid credentials, Origin, Host, protocol versions and non-loopback binds', async t => {
  const backend = createVirtualFramebufferBackend(), { host, authToken } = await setup(t, backend);
  const good = auth(authToken);
  for (const bad of [{}, auth(token()), auth(authToken + 'extra')])
    assert.equal((await raw(host, 'capabilities', bad)).status, 401);
  for (const extra of [{ Origin: 'https://attacker.invalid' }, { Origin: 'null' }, { Host: 'rebound.invalid' }]) {
    assert.equal((await raw(host, 'event', { ...good, ...extra }, { type: 'key_down', key: 'q' })).status, 403);
  }
  assert.equal((await raw(host, 'capabilities', { ...good, 'X-VLive-Surface-Protocol': '2' })).status, 400);
  assert.equal((await raw(host, 'unknown', good)).status, 404);
  assert.equal((await raw(host, 'observe', good)).status, 405);
  assert.equal(backend.events.length, 0);
  await assert.rejects(createSurfaceHostDaemon({ backend, authToken, host: '0.0.0.0' }), { code: 'loopback_required' });
  await assert.rejects(createSurfaceHostDaemon({ backend, authToken: 'too short' }), { code: 'invalid_token' });
});
test('window protection discards the previous picture and disallows every input route, even across a focus change', async t => {
  const backend = createVirtualFramebufferBackend(), { host, surface, authToken, wait, bridge } = await setup(t, backend);
  assert.ok((await surface.open()).picture);
  for (const title of ['sudo prompt', 'Apple Keychain', 'UAC access']) {
    backend.setWindowTitle(title);
    for (const route of ['type', 'event', 'act_element']) {
      const r = await raw(host, route, auth(authToken), { type: 'key_down', key: 'q', text: secret });
      assert.equal(r.status, 403); assert.equal(r.data.code, 'protected_window_blocked');
    }
    const r = await raw(host, 'observe', auth(authToken), {});
    assert.equal(r.data.pictureDataUrl, ''); assert.equal(r.data.rgba, undefined); assert.deepEqual(r.data.controls, []);
    await wait(556);
    const { picture, controls } = await surface.look();
    assert.equal(picture, ''); assert.equal(bridge.getLastObservation().pictureDataUrl, '');
    assert.deepEqual(controls, [{ kind: 'page', name: 'Protected surface', now: 'access_denied', accessDenied: true, n: 0 }]);
  }
  assert.equal(backend.events.length, 0);
});
test('sandbox enforces exclusive edges and a dead-man switch releases abandoned presses exactly once', async t => {
  const backend = createVirtualFramebufferBackend({ sandboxRect: { x: 300, y: 80, w: 600, h: 400 } });
  const { host, authToken } = await setup(t, backend, {}, { deadManTimeoutMs: 80 });
  const send = e => raw(host, 'event', auth(authToken), e);
  for (const [x, y] of [[299, 200], [900, 200], [310, 79], [400, 480]])
    assert.equal((await send({ type: 'mouse_move', x, y })).data.code, 'outside_sandbox_bounds');
  const downs = [{ type: 'key_down', key: 'q' }, { type: 'mouse_down', button: 'right', x: 300, y: 80 }];
  const results = await Promise.all(downs.map(send));
  assert.ok(results.every(r => r.status === 200));
  const deadline = Date.now() + 2000;
  while (backend.events.length < 4 && Date.now() < deadline) await sleep(10);
  const releases = backend.events.filter(e => e.emergency);
  assert.deepEqual(releases.map(e => e.type).sort(), ['key_up', 'mouse_up']);
  assert.equal(releases.find(e => e.type === 'mouse_up').button, 'right');
  await raw(host, 'release', auth(authToken), {});
  assert.equal(backend.events.length, 4);
});
test('native action descriptions keep literal text in one argument and emit typed OS and QMP events', () => {
  const text = '; rm -rf / #', type = 'type', [x] = buildOsActionCommands('linux_x11', { type, text });
  assert.deepEqual(x.argv, ['xdotool', 'type', '--', text]); assert.equal(x.env.DISPLAY, ':99');
  assert.equal(buildOsActionCommands('macos_quartz', { type, text })[0].text, text);
  assert.equal(buildOsActionCommands('windows_win32', { type, text })[0].api, 'SendInput');
  const key = { type: 'key_down', key: 'q' };
  assert.equal(buildOsActionCommands('macos_quartz', key)[0].keyCode, 12);
  assert.equal(buildOsActionCommands('windows_win32', key)[0].wVk, 81);
  const [q] = buildOsActionCommands('vm_qmp', key);
  assert.equal(q.execute, 'input-send-event'); assert.equal(q.arguments.events[0].data.key.data, 'q');
  const [move] = buildOsActionCommands('vm_qmp', { type: 'mouse_move', x: 1919, y: 0 });
  assert.deepEqual(move.arguments.events.map(e => e.data.value), [32767, 0]);
  assert.throws(() => buildOsActionCommands('linux_x11', { ...key, key: text }));
  assert.throws(() => buildOsActionCommands('vm_qmp', { type: 'run_task' }));
});
test('live focus pins tagged and untagged actions to the frame and named owner', async t => {
  const nodes = ['A', 'B'].map(id => ({ role: 'group', name: 'Group ' + id, children: [
    { role: 'button', id: 'choose-' + id, name: 'Open', bounds: [90, 60, 150, 90], risk: id === 'A' ? 'safe_ui' : 'irreversible_commit' }] }));
  const state = { windowId: 'win_A', nodes }, mock = rpc(['read_state', 'act_element', 'insert_text', 'press_key'],
    name => name === 'read_state' ? state : { checkReceipt: { changed: true } });
  let live = state;
  const backend = await createOpenJiuwenMcpBackend({ mcpClient: mock.client, peekScope: () => live });
  const { surface, bridge, wait, paths } = await setup(t, backend), target = {}, detach = attachRemoteSurface(surface, target);
  const first = await surface.look(), [, a, b] = first.controls;
  assert.deepEqual([first.hasImage, first.accessDenied, first.picture, first.docGeneration], [false, false, '', 1]);
  assert.deepEqual([a.x, a.y, a.w, a.h, a.box], [55, 95, 50, 30, [30, 80, 50, 30]]);
  assert.deepEqual([a.of, b.of, b.risk, b.asks], ['Group A', 'Group B', 'irreversible_commit', true]);
  for (const ops of [backend.capabilities, bridge.remoteMeta]) assert.deepEqual(ops.supportedOps, surface.supportedOps());
  assert.deepEqual(surface.supportedOps(), ['click', 'type', 'key', 'wait']);
  assert.ok(Object.isFrozen(surface.source) && Object.isFrozen(first.source.origin));
  assert.deepEqual([first.obsId, first.observationId, first.observation_id], Array(3).fill(surface.source.obsId));
  const click = { do: 'click', on: 1 }, swap = { windowId: 'win_B' };
  for (const [delta, step] of [[swap, click], [swap, { ...click, tagged: true }], [{ focusedWindowId: 'win_B' }, click],
    [{ docGeneration: 2 }, click], [{ windowGeneration: 3 }, click], [{ taskRevision: 1 }, click], [{ scale: 2 }, click],
    [{ envInstanceId: 'new' }, click], [{ units: 'dip' }, click], [{ surfaceKey: 'new' }, click],
    [{ origin: [8, 0] }, { do: 'type', text: 'x' }], [swap, { do: 'click', point: [20, 90] }]]) {
    const frame = await surface.look(), count = mock.calls.length;
    live = { ...state, ...delta };
    const r = await surface.act({ ...step, frameObsId: step.tagged ? frame.obsId : undefined });
    assert.deepEqual([r.reason, r.effectOccurred, mock.calls.length], ['host_scope_changed', false, count]);
    assert.deepEqual(r.driverReceipt.issuedInput, { preInputRefused: true, dispatchedToPage: false });
    live = state;
  }
  await wait(556);
  const next = await surface.look();
  assert.notEqual(next.obsId, first.obsId); assert.equal(surface.docGeneration, 1);
  assert.equal((await surface.act(click)).receiptStatus, 'ok');
  assert.equal(mock.calls.at(-1).arguments.elementId, 'choose-A');
  await target.tabCall.interrupt(); detach();
  assert.equal(paths.filter(p => p.endsWith('/act')).length, 13);
});
test('screenshot-only MCP advertises wait through the host and cannot send a key', async t => {
  const mock = rpc(['openskydive_screenshot'], () => ({}));
  const { surface, bridge } = await setup(t, await createOpenSkydiveMcpBackend({ mcpClient: mock.client }));
  assert.deepEqual(bridge.remoteMeta.supportedOps, ['wait']); assert.deepEqual(surface.supportedOps(), ['wait']);
  assert.equal((await surface.act({ do: 'key', key: 'a' })).reason, 'unsupported_operation');
  assert.equal(mock.calls.length, 1);
});
test('all five files meet the import, layer, SPDX, line and syntax limits', () => {
  const web = '../../../apps/vlive/web/', lib = web + 'lib/', job = web + 'tasks/job/';
  const paths = [lib + 'surface_bridge_client.mjs', job + 'remote_surface.mjs', './nmk_mcp_desktop_drivers.mjs',
    './nmk_surface_host_daemon.mjs', './nmk_surface_bridge.test.mjs'];
  const local = [['./surface_driver.mjs', './luma.mjs'],
    ['surface_driver', 'surface_bridge_client', 'luma', 'game_keys'].map(s => '../../lib/' + s + '.mjs'), [], [],
    [...paths.slice(0, 4), lib + 'surface_driver.mjs', job + 'gameplay.mjs']];
  const builtins = ['', '', 'child_process crypto events', 'crypto http url',
    'assert/strict child_process crypto fs http path stream test url'];
  for (const [i, p] of paths.entries()) {
    const allowed = [...local[i], ...builtins[i].split(' ').filter(Boolean).map(k => 'node:' + k)];
    const source = readFileSync(new URL(p, import.meta.url), 'utf8');
    assert.ok(source.startsWith('// SPDX-License-Identifier: Apache-2.0\n// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project\n'));
    assert.ok(source.endsWith('\n') && source.split('\n').length - 1 <= [245, 335, 380, 380, 445][i], p);
    execFileSync(process.execPath, ['--check', '--input-type=module'], { input: source });
    let quote = '', code = '';
    for (let j = 0; j < source.length; j++) {
      const c = source[j];
      if (quote) { if (c === '\\') j++; else if (quote === c) quote = ''; }
      else if (c === "'" || c === '"') quote = c;
      else if (source.startsWith('//', j)) j = source.indexOf('\n', j);
      else if (source.startsWith('/*', j)) j = source.indexOf('*/', j + 2) + 1;
      else code += c;
    }
    for (const divisor of ['height', 'width', 'scale', '2', 'surfaceWidth', 'surfaceHeight', 'Math.max(']) {
      code = code.replaceAll(' / ' + divisor, '');
    }
    const flat = code.replaceAll(' ', '').replaceAll('\t', '').replaceAll('\n', '');
    for (const term of ['/', 'Reg' + 'Exp', '.ma' + 'tch(', '.ma' + 'tchAll(', '.sea' + 'rch(', String.fromCharCode(96),
      'req' + 'uire(', 'imp' + 'ort(', 'export*', 'export{']) assert.ok(!flat.includes(term), p + ' contains ' + term);
    const lines = source.split('\nimport ').slice(1).map(v => v.split(';')[0]);
    assert.equal(flat.replaceAll('import.meta', '').split('import').length - 1, lines.length);
    for (const statement of lines) assert.ok(allowed.some(k => statement.endsWith(" from '" + k + "'")), statement);
  }
});
