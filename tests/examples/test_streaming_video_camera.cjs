// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
const assert = require('node:assert/strict');
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');
const { after, before, test } = require('node:test');
const { setTimeout: delay } = require('node:timers/promises');
const { chromium } = require('playwright');
const WebSocketServer = require('faye-websocket');

const example = path.resolve(__dirname, '../../examples/online_serving/streaming_video_generation');
const panel = '#vllm-camera-controls';
let browser, server, origin;
const peers = new Map();
let nextSession = 0;

async function received(check, description) {
  const deadline = Date.now() + 5000;
  while (!check()) {
    if (Date.now() >= deadline) assert.fail('Timed out awaiting ' + description);
    await delay(10);
  }
}

before(async () => {
  const html = fs.readFileSync(path.join(example, 'video-stream-view.html'), 'utf8');
  const script = fs.readFileSync(path.join(example, 'video-stream-view.js'), 'utf8');
  server = http.createServer((req, res) => {
    if (['/live-avatar.html', '/video-stream-view.js', '/live-avatar.js', '/microphone.js'].includes(req.url)) {
      res.setHeader('Content-Type', req.url.endsWith('.js') ? 'text/javascript' : 'text/html');
      res.end(fs.readFileSync(path.join(example, req.url.slice(1))));
    } else if (req.url === '/player.js') {
      res.setHeader('Content-Type', 'text/javascript');
      res.end(script);
    } else {
      res.setHeader('Content-Type', 'text/html');
      res.end('<!doctype html><meta charset="utf-8"><textarea id="prompt"></textarea>' +
        '<button id="streaming-video-start">Start</button>' + html + '<script src="/player.js"></script>');
    }
  });
  server.on('upgrade', (req, socket, head) => {
    const ws = new WebSocketServer(req, socket, head);
    const messages = [];
    const peer = { messages, ws, send: data => ws.send(JSON.stringify(data)) };
    ws.on('message', e => {
      if (Buffer.isBuffer(e.data)) {
        messages.push(e.data);
        return;
      }
      const msg = JSON.parse(e.data);
      messages.push(msg);
      if (msg.type === 'session.start') peers.set(msg.prompt, peer);
    });
  });
  await new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', resolve);
  });
  origin = 'http://127.0.0.1:' + server.address().port;
  browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_EXECUTABLE_PATH || undefined,
    args: ['--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream'],
  });
});

after(async () => {
  await browser?.close();
  for (const peer of peers.values()) peer.ws.close();
  if (server?.listening) await new Promise(resolve => server.close(resolve));
});

async function fixture(t) {
  const context = await browser.newContext({ hasTouch: true });
  t.after(() => context.close());
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  t.after(() => assert.deepEqual(errors, []));
  await page.addInitScript(() => {
    window.seenVideoStarts = [];
    for (const name of ['WebSocket', 'MediaSource']) {
      const seen = window['seen' + name] = [];
      window[name] = new Proxy(window[name], {
        construct(target, args) {
          const instance = Reflect.construct(target, args);
          seen.push(instance);
          if (name === 'WebSocket') instance.addEventListener('message', e => {
            if (typeof e.data !== 'string' || !e.data.includes('"video.start"')) return;
            const msg = JSON.parse(e.data);
            if (msg.type === 'video.start') window.seenVideoStarts.push(msg.request_id);
          });
          return instance;
        },
      });
    }
  });
  await page.goto(origin);
  return page;
}

function configuration(camera = true) {
  const id = 'stream-' + ++nextSession;
  return {
    url: origin.replace('http:', 'ws:') + '/v1/realtime/video',
    ...(camera ? { camera_controls: 'hy_nomas' } : {}),
    payload: {
      type: 'session.start', format: 'm4s', prompt: id,
      model: camera ? 'tencent/Hy-Nomas-Diffusers' : 'BestWishYsh/Helios-Distilled',
    },
  };
}

async function connect(page, config = configuration()) {
  await page.evaluate(c => window.vllmStreamingVideoStart(JSON.stringify(c)), config);
  await received(() => peers.has(config.payload.prompt), 'session.start on the loopback WebSocket');
  const peer = peers.get(config.payload.prompt);
  peer.id = config.payload.prompt;
  return peer;
}

async function accept(page, peer) {
  peer.send({ type: 'video.start', request_id: peer.id, format: 'm4s', config: {} });
  await page.waitForFunction(id => window.seenVideoStarts.includes(id), peer.id);
}

function interactions(peer) {
  return peer.messages.filter(m => m.type === 'session.interaction').map(m => m.interaction);
}

async function wire(page, peer, expected) {
  const marker = 'barrier-' + peer.messages.length;
  await page.evaluate(m => window.seenWebSocket.at(-1).send(JSON.stringify({ type: m })), marker);
  await received(() => peer.messages.some(m => m.type === marker), marker);
  const events = interactions(peer);
  assert.deepEqual(events.map(i => i.event.multi_modal_data.camera), expected.map(camera_trajectory => ({ camera_trajectory })));
  assert.ok(events.every(i => i.transition_chunks === 0 && typeof i.event_id === 'string' && i.event_id.length > 0));
  assert.equal(new Set(events.map(i => i.event_id)).size, events.length);
}

test('arrow and focused-button input use distinct IDs, deduplicate holds and restore the latest remaining direction', async t => {
  const page = await fixture(t);
  const peer = await connect(page);
  await page.keyboard.press('ArrowLeft');
  await wire(page, peer, []);
  await accept(page, peer);
  await page.locator(panel).focus();
  await page.keyboard.down('ArrowLeft');
  await page.keyboard.down('ArrowLeft');
  await page.keyboard.down('ArrowRight');
  await page.keyboard.up('ArrowRight');
  await page.keyboard.up('ArrowLeft');
  const expected = ['pan_left', 'pan_right', 'pan_left', null];
  await wire(page, peer, expected);
  for (const key of ['Space', 'Enter']) {
    await page.locator(panel + ' [data-trajectory="tilt_up"]').focus();
    await page.keyboard.down(key);
    await page.keyboard.down(key);
    await page.keyboard.up(key);
    expected.push('tilt_up', null);
  }
  await wire(page, peer, expected);
  const [first, second] = interactions(peer);
  peer.send({ type: 'session.interaction.queued', request_id: peer.id, event_id: first.event_id });
  peer.send({ type: 'video.chunk_metadata', generation_chunk_index: 3, started_event_ids: [second.event_id],
    active_event_ids: [second.event_id], completed_event_ids: [second.event_id], coalesced_event_ids: [first.event_id] });
  await page.waitForFunction(() => document.getElementById('vllm-streaming-video-log').textContent.includes('coalesced_event_ids'));
});

test('typing, focus loss, hidden page and touch cancellation release camera ownership', async t => {
  const page = await fixture(t);
  const peer = await connect(page);
  await accept(page, peer);
  await page.locator('#prompt').focus();
  await page.keyboard.press('ArrowDown');
  await wire(page, peer, []);
  const controls = page.locator(panel);
  await controls.focus();
  await page.keyboard.down('ArrowDown');
  await page.locator('#prompt').focus();
  await page.keyboard.up('ArrowDown');
  await controls.focus();
  await page.keyboard.down('ArrowUp');
  await page.evaluate(() => {
    Object.defineProperty(document, 'hidden', { configurable: true, value: true });
    Object.defineProperty(document, 'visibilityState', { configurable: true, value: 'hidden' });
    document.dispatchEvent(new Event('visibilitychange'));
    delete document.hidden;
    delete document.visibilityState;
  });
  await page.keyboard.up('ArrowUp');
  await page.keyboard.down('ArrowRight');
  await page.evaluate(() => window.dispatchEvent(new Event('blur')));
  await page.keyboard.up('ArrowRight');
  const expected = ['tilt_down', null, 'tilt_up', null, 'pan_right', null];
  await wire(page, peer, expected);

  const left = controls.locator('[data-trajectory="pan_left"]');
  await left.scrollIntoViewIfNeeded();
  const box = await left.boundingBox();
  const cdp = await page.context().newCDPSession(page);
  const start = () => cdp.send('Input.dispatchTouchEvent', { type: 'touchStart',
    touchPoints: [{ x: box.x + box.width / 2, y: box.y + box.height / 2 }] });
  await start();
  await wire(page, peer, [...expected, 'pan_left']);
  await cdp.send('Input.dispatchTouchEvent', { type: 'touchCancel', touchPoints: [] });
  expected.push('pan_left', null);
  await wire(page, peer, expected);

  await controls.focus();
  await page.keyboard.down('ArrowLeft');
  await start();
  await page.keyboard.up('ArrowLeft');
  await wire(page, peer, [...expected, 'pan_left']);
  await cdp.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] });
  expected.push('pan_left', null);
  await wire(page, peer, expected);

  await left.evaluate(button => {
    button.addEventListener('gotpointercapture', e => { button.dataset.testPointer = e.pointerId; }, { once: true });
    button.addEventListener('lostpointercapture', () => { delete button.dataset.testPointer; }, { once: true });
  });
  await page.mouse.move(box.x + 2, box.y + 2);
  await page.mouse.down();
  await wire(page, peer, [...expected, 'pan_left']);
  await page.mouse.move(box.x + 6, box.y + 6);
  await page.waitForFunction(() => document.querySelector('[data-test-pointer]'));
  await left.evaluate(button => button.releasePointerCapture(Number(button.dataset.testPointer)));
  await page.mouse.move(box.x + 10, box.y + 10);
  await page.waitForFunction(() => !document.querySelector('[data-test-pointer]'));
  await wire(page, peer, [...expected, 'pan_left', null]);
  await page.mouse.up();
  await wire(page, peer, [...expected, 'pan_left', null]);
});

test('disconnect, restart and stale callbacks cannot control the replacement session or another model', async t => {
  const page = await fixture(t);
  const old = await connect(page);
  await accept(page, old);
  await page.locator(panel).focus();
  await page.keyboard.down('ArrowLeft');
  await wire(page, old, ['pan_left']);
  await page.evaluate(() => {
    const ws = window.seenWebSocket.at(-1);
    window.deliverOldEvents = () => {
      ws.dispatchEvent(new MessageEvent('message', { data: JSON.stringify({ type: 'error', message: 'stale-error' }) }));
      ws.dispatchEvent(new Event('close'));
      ws.dispatchEvent(new Event('error'));
    };
  });
  old.ws.close();
  await page.waitForFunction(() => window.seenWebSocket.at(-1).readyState === WebSocket.CLOSED);
  const current = await connect(page);
  await accept(page, current);
  await page.evaluate(() => window.deliverOldEvents());
  await page.keyboard.up('ArrowLeft');
  await wire(page, current, []);
  await page.locator(panel).focus();
  await page.keyboard.press('ArrowDown');
  await wire(page, current, ['tilt_down', null]);
  assert.ok(!(await page.locator('#vllm-streaming-video-log').innerText()).includes('stale-error'));

  await page.evaluate(() => {
    SourceBuffer.prototype.appendBuffer = () => { throw new DOMException('Test quota', 'QuotaExceededError'); };
  });
  current.ws.send(Buffer.from([1]));
  await received(() => current.messages.some(m => m.type === 'session.stop'), 'session.stop after MSE failure');
  assert.equal(await page.locator(panel).isVisible(), false);

  const other = await connect(page, configuration(false));
  await accept(page, other);
  await page.keyboard.press('ArrowDown');
  await wire(page, other, []);
  assert.equal(await page.locator(panel).isVisible(), false);
});

test('a late MediaSource open from a superseded start cannot spawn a second socket', async t => {
  const page = await fixture(t);
  const old = configuration();
  const current = configuration();
  await page.evaluate(([oldConfig, nextConfig]) => {
    window.vllmStreamingVideoStart(JSON.stringify(oldConfig));
    const media = window.seenMediaSource.at(-1);
    window.vllmStreamingVideoStart(JSON.stringify(nextConfig));
    media.dispatchEvent(new Event('sourceopen'));
  }, [old, current]);
  await received(() => peers.has(current.payload.prompt), 'replacement WebSocket connection');
  await accept(page, { ...peers.get(current.payload.prompt), id: current.payload.prompt });
  assert.ok(!peers.has(old.payload.prompt));
  assert.equal(await page.evaluate(() => window.seenWebSocket.length), 1);
});

test('an individual interaction rejection leaves release, media and session completion active', async t => {
  const page = await fixture(t);
  const peer = await connect(page);
  await accept(page, peer);
  const expected = [];
  for (const code of ['event_id_conflict', 'interaction_failed']) {
    await page.locator(panel).focus();
    await page.keyboard.down('ArrowLeft');
    expected.push('pan_left');
    await wire(page, peer, expected);
    const held = interactions(peer).at(-1).event_id;
    peer.send({ type: 'error', request_id: peer.id, code, event_id: held, message: code });
    await page.waitForFunction(code => document.getElementById('vllm-streaming-video-log').textContent.includes(code), code);
    await page.keyboard.up('ArrowLeft');
    expected.push(null);
    await wire(page, peer, expected);
  }
  const release = interactions(peer).at(-1).event_id;
  await page.evaluate(() => {
    window.seenMediaSource.at(-1).sourceBuffers[0].addEventListener('updateend', () => {
      window.fragmentAppended = true;
    }, { once: true });
  });
  const fragment = Buffer.from('000000186674797069736f6d0000020069736f6d69736f36', 'hex');
  const receipt = { type: 'video.chunk_metadata', request_id: peer.id, kind: 'media', generation_chunk_index: 3,
    byte_length: fragment.length, completed_event_ids: [release] };
  peer.send(receipt);
  peer.ws.send(fragment);
  await page.waitForFunction(({ json, bytes }) => {
    const log = document.getElementById('vllm-streaming-video-log').textContent;
    return window.fragmentAppended && log.includes(json) && log.includes('[chunk 001] bytes=' + bytes);
  }, { json: JSON.stringify(receipt), bytes: fragment.length });
  peer.send({ type: 'session.done', request_id: peer.id, stopped: false });
  await page.waitForFunction(() => document.getElementById('vllm-streaming-video-status').textContent === 'Done');
  assert.equal(await page.locator(panel).isVisible(), false);

  const fatal = await connect(page);
  await accept(page, fatal);
  await page.locator(panel).focus();
  await page.keyboard.down('ArrowLeft');
  await wire(page, fatal, ['pan_left']);
  fatal.send({ type: 'error', code: 'interaction_queue_full', request_id: fatal.id,
    event_id: interactions(fatal)[0].event_id, message: 'interaction queue is full' });
  await page.waitForFunction(() => document.getElementById('vllm-streaming-video-status').textContent === 'Error');
  assert.equal(await page.locator(panel).isVisible(), false);
});

test('a rejected outstanding neutral command stops the stream only while it is still current', async t => {
  const page = await fixture(t);
  const peer = await connect(page);
  await accept(page, peer);
  await page.locator(panel).focus();
  await page.keyboard.press('ArrowLeft');
  await page.keyboard.down('ArrowRight');
  await wire(page, peer, ['pan_left', null, 'pan_right']);
  const oldNeutral = interactions(peer)[1].event_id;
  peer.send({ type: 'error', code: 'interaction_failed', request_id: peer.id,
    event_id: oldNeutral, message: 'older release rejected' });
  await page.waitForFunction(() => document.getElementById('vllm-streaming-video-log').textContent.includes('older release rejected'));
  await page.keyboard.up('ArrowRight');
  await wire(page, peer, ['pan_left', null, 'pan_right', null]);
  assert.ok(!peer.messages.some(m => m.type === 'session.stop'));
  const currentNeutral = interactions(peer).at(-1).event_id;
  peer.send({ type: 'session.interaction.queued', request_id: peer.id, event_id: currentNeutral });
  peer.send({ type: 'error', code: 'interaction_failed', request_id: peer.id,
    event_id: currentNeutral, message: 'latest release rejected' });
  await received(() => peer.messages.some(m => m.type === 'session.stop'), 'stop after the latest release was rejected');
  assert.equal(await page.locator(panel).isVisible(), false);
});

test('a malformed control message leaves the shared player ready to restart', async t => {
  const page = await fixture(t);
  const peer = await connect(page, configuration(false));
  await accept(page, peer);
  assert.ok(await page.isDisabled('#streaming-video-start'));
  peer.ws.send('invalid JSON');
  await page.getByRole('button', { name: 'Restart' }).waitFor();
  assert.ok(await page.isEnabled('#streaming-video-start'));
  assert.equal(await page.textContent('#vllm-streaming-video-status'), 'Error');
  const next = await connect(page, configuration(false));
  await accept(page, next);
  assert.equal(await page.textContent('#vllm-streaming-video-status'), 'Streaming...');
});

test('scheduled prompts at the same time send distinct IDs through the browser timers', async t => {
  const page = await fixture(t);
  const config = configuration();
  config.prompt_updates = ['forest', 'river'].map(prompt => ({ at: 0.05, prompt, transition_chunks: 0 }));
  const peer = await connect(page, config);
  await accept(page, peer);
  await received(() => interactions(peer).length >= 2, 'both scheduled prompt updates');
  const updates = interactions(peer);
  assert.deepEqual(updates.map(i => i.event.prompt), ['forest', 'river']);
  assert.ok(updates.every(i => typeof i.event_id === 'string' && i.event_id.length > 0));
  assert.notEqual(updates[0].event_id, updates[1].event_id);
});

test('live avatar streams microphone windows after acceptance and releases the device on stop and error', async t => {
  const page = await fixture(t);
  await page.goto(origin + '/live-avatar.html');
  await page.evaluate(() => {
    const devices = navigator.mediaDevices;
    const capture = devices.getUserMedia.bind(devices);
    devices.getUserMedia = async options => {
      const stream = await capture(options);
      window.micTrack = stream.getAudioTracks()[0];
      return stream;
    };
  });
  const image = await page.locator('header').screenshot();
  await page.setInputFiles('#file', { name: 'portrait.png', mimeType: 'image/png', buffer: image });
  await page.click('summary');
  await page.fill('#url', configuration().url);
  await page.selectOption('#duration', '10');
  for (const prompt of ['cancel', 'error']) {
    await page.fill('#prompt', prompt);
    await page.click('#start');
    await page.waitForFunction(n => window.seenWebSocket.length === n || !document.querySelector('#error').hidden,
      prompt === 'cancel' ? 1 : 2);
    assert.equal(await page.textContent('#error'), '');
    await received(() => peers.has(prompt), 'microphone session');
    const peer = peers.get(prompt);
    peer.id = prompt;
    const [start] = peer.messages;
    assert.equal(start.num_frames, 241);
    assert.equal(start.extra_params.live_pcm, true);
    assert.match(start.image_reference.image_url, /^data:image\/png;base64,/);
    assert.equal(peer.messages.length, 1);
    await accept(page, peer);
    await received(() => peer.messages.length >= 3, 'two audio windows');
    assert.deepEqual(peer.messages.slice(1, 3).map(packet => packet.length), [48000, 48000]);
    if (prompt === 'cancel') {
      await page.click('#stop');
      await received(() => peer.messages.some(msg => msg.type === 'session.stop'), 'stop message');
    } else {
      peer.send({ type: 'error', message: 'Invalid portrait' });
      await page.getByText('Invalid portrait').waitFor();
    }
    await page.waitForFunction(() => window.micTrack.readyState === 'ended');
    assert.ok(await page.isEnabled('#start'));
  }
});

test('stopping during microphone permission closes a late track without opening a socket', async t => {
  const page = await fixture(t);
  await page.goto(origin + '/live-avatar.html');
  await page.evaluate(() => {
    const devices = navigator.mediaDevices;
    const get = devices.getUserMedia.bind(devices);
    devices.getUserMedia = async options => {
      const stream = await get(options);
      window.track = stream.getAudioTracks()[0];
      await new Promise(resolve => { window.grant = resolve; });
      return stream;
    };
  });
  const buffer = await page.locator('header').screenshot();
  await page.setInputFiles('#file', { name: 'photo.png', mimeType: 'image/png', buffer });
  await page.click('#start');
  await page.waitForFunction(() => window.grant);
  await page.click('#stop');
  await page.evaluate(() => window.grant());
  await page.waitForFunction(() => window.track.readyState === 'ended');
  assert.equal(await page.evaluate(() => window.seenWebSocket.length), 0);
});
