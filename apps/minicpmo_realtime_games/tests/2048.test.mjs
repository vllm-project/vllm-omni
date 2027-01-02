// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import assert from 'node:assert/strict';
import test from 'node:test';

import {legalMoves, newGame, play, slide} from '../web/2048/board.mjs';
import {actionFor, Player, sessionConfig} from '../web/2048/realtime.mjs';
import {Utterance} from '../web/2048/voice.mjs';

const empty = Array(12).fill(0);

test('pairs merge once, even across gaps, in leading-edge order', () => {
  const board = [2, 2, 4, 0, 2, 2, 2, 2, 4, 0, 4, 4, 0, 2, 4, 2];
  const left = slide(board, 'left');
  assert.deepEqual(left.cells, [4, 4, 0, 0, 4, 4, 0, 0, 8, 4, 0, 0, 2, 4, 2, 0]);
  assert.equal(left.points, 20);
  assert.deepEqual(left.merged, [0, 4, 5, 8]);
  assert.deepEqual(slide(board, 'right').cells, [0, 0, 4, 4, 0, 0, 4, 4, 0, 0, 4, 8, 0, 2, 4, 2]);
  assert.deepEqual(slide(board, 'up').cells, [4, 4, 4, 2, 4, 2, 2, 4, 0, 0, 8, 2, 0, 0, 0, 0]);
  assert.deepEqual(slide(board, 'down').cells, [0, 0, 0, 0, 0, 0, 4, 2, 4, 2, 2, 4, 4, 4, 8, 2]);
});

test('only a valid move spends the preview and advances the score and turn', () => {
  const game = newGame(() => 0);
  assert.deepEqual(game.cells, [2, 4, 0, 0, ...empty]);
  assert.equal(play(game, 'left', () => assert.fail('spawned after no-op')), null);
  const result = play(game, 'right', () => .99);
  assert.equal(result.added, 15);
  assert.equal(result.state.cells[15], game.next);
  assert.equal(result.state.next, 4);
  assert.equal(result.state.turns, 1);
  assert.deepEqual(game, newGame(() => 0));
});

test('winning pauses once, and no moves remain after the last gap is filled', () => {
  const start = {...newGame(), cells: [1024, 1024, 0, 0, ...empty]};
  const win = play(start, 'left', () => 0);
  assert.equal(win.won, true);
  assert.equal(win.over, false);
  assert.equal(win.state.score, 2048);
  assert.equal(play(win.state, 'right').won, false);
  const last = {cells: [4, 2, 4, 0, 8, 16, 8, 16, 4, 2, 4, 2, 2, 4, 2, 4], next: 2, turns: 9, score: 32};
  const end = play(last, 'right');
  assert.equal(end.over, true);
  assert.deepEqual(legalMoves(end.state.cells), []);
  end.state.cells[1] = end.state.cells[0];
  assert.deepEqual(legalMoves(end.state.cells), ['left', 'right']);
});

const call = (name, action, call_id = 'a') => ({
  type: 'function_call', name, call_id, arguments: JSON.stringify({action}),
});

const click = (call_id = 'a') => ({
  type: 'function_call', name: 'click', call_id, arguments: '{"x":375,"y":950}',
});

test('voice-only actions require a finished utterance and the correct tool', () => {
  const config = sessionConfig({model: 'test'});
  assert.equal(config.extra_body.clock, 'input');
  assert.equal(config.extra_body.slot_protocol, true);
  assert.deepEqual(config.tools.map(t => t.name), ['click']);
  const voice = (words, action) => ({name: 'command', arguments: JSON.stringify({words, action})});
  assert.equal(actionFor(voice('暂停游戏', 'pause'), 'VOICE'), 'pause');
  assert.equal(actionFor(voice('停下来', 'click'), 'VOICE'), 'pause');
  assert.equal(actionFor(voice('向下移动', 'click'), 'VOICE'), null);
  const spoken = words => actionFor({
    name: 'command', arguments: JSON.stringify({words, action: 'click', x: 620, y: 950}),
  }, 'VOICE');
  assert.deepEqual(spoken('向下移动'), {x: 620, y: 950, direction: 'down'});
  assert.deepEqual(spoken('往下滑一下'), {x: 620, y: 950, direction: 'down'});
  assert.equal(spoken('向左移一刀').direction, 'left');
  assert.equal(spoken('等一下'), null);
  assert.equal(spoken('下一个'), null);
  assert.equal(spoken('停一下'), 'pause');
  assert.equal(spoken('你好'), null);
  assert.equal(actionFor(click(), 'VOICE'), null);
  assert.deepEqual(actionFor(click(), 'AUTO'), {x: 375, y: 950});
  assert.equal(actionFor(voice('你自己玩吧', 'auto'), 'VOICE'), 'auto');
  assert.equal(actionFor(voice('快点', 'faster'), 'VOICE'), 'faster');
  assert.equal(actionFor(voice('慢点', 'slower'), 'VOICE'), 'slower');
  assert.equal(actionFor(call('command', 'pause'), 'VOICE'), null);
  assert.equal(actionFor(voice('你自己玩', 'auto'), 'LISTEN'), null);
  assert.equal(actionFor(voice('你自己玩', 'auto'), 'AUTO'), null);
  assert.equal(actionFor(call('move', 'pause'), 'AUTO'), null);
  assert.equal(actionFor(call('move', 'right'), 'VOICE'), null);
  assert.equal(actionFor({name: 'move', arguments: 'oops'}, 'AUTO'), null);
  assert.equal(actionFor({name: 'move', arguments: '{"action":"up","n":2}'}, 'AUTO'), null);
});

test('one in-flight frame, one move, one reply per call and manual takeover', () => {
  const sent = [], actions = [];
  const player = new Player({}, {
    action(point) { actions.push(point); return {ok: true}; },
    done() {},
    error: assert.fail,
  });
  player.send = event => sent.push(event);
  player.ready = true;
  try {
    player.observe('AUTO', 'frame1');
    player.observe('AUTO', 'old');
    assert.equal(sent.length, 1);
    assert.deepEqual(sent[0].video_frames, ['frame1']);
    assert.equal(Buffer.from(sent[0].audio, 'base64').length, 32000);
    const item = click();
    player.receive({...item, type: 'response.function_call_arguments.done'});
    player.receive({type: 'response.output_item.done', item});
    player.receive({type: 'response.output_item.done', item: click('b')});
    assert.equal(sent.length, 3);
    assert.equal(JSON.parse(sent[1].item.output).ok, true);
    assert.equal(JSON.parse(sent[2].item.output).ok, false);
    player.receive({type: 'input_audio_buffer.processed', input_index: 1});
    player.observe('AUTO', 'frame2');
    player.invalidate();
    player.receive({type: 'response.output_item.done', item: click('c')});
    assert.equal(JSON.parse(sent[4].item.output).ok, false);
    assert.deepEqual(actions, [{x: 375, y: 950}]);
  } finally {
    player.close();
  }
});

test('worklet fragments produce complete 16 kHz units with lead-in and final silence', () => {
  const events = [];
  const mic = new Utterance(() => events.push('speech'), (pcm, final) => events.push({pcm, final}));
  mic.push(new Int16Array(19000));
  assert.deepEqual(events, []);
  for (let i = 0; i < 130; i++) mic.push(new Int16Array(128).fill(1200));
  mic.push(new Int16Array(8800));
  assert.equal(events.length, 3);
  assert.equal(events[0], 'speech');
  assert.equal(events[1].final, false);
  assert.equal(events[2].final, true);
  assert.equal(events[2].pcm.length, 16000);
  assert.equal(events[2].pcm.at(-1), 0);
  assert.equal(events[1].pcm[200], 0);
  assert.equal(events[1].pcm[6000], 1200);
  assert.equal(mic.active, false);
});

test('long AUTO sessions rotate between frames without losing state or accepting stale moves', () => {
  let turn = 0;
  const sessions = [];
  function connect() {
    const player = new Player({}, {
      action() { turn++; return {ok: true}; },
      done() {},
      error: assert.fail,
    });
    player.ready = true;
    player.send = event => {
      if (event.type === 'input_audio_buffer.append') {
        assert.deepEqual(event.video_frames, [`board-${turn}`]);
      }
    };
    return player;
  }

  let player = connect();
  try {
    for (let i = 0; i < 180; i++) {
      const previous = player;
      if (player.closeIfNeeded(false, 0)) {
        sessions.push(player.sequence);
        assert.equal(player.ready, false);
        player = connect();
      }
      player.observe('AUTO', `board-${i}`);
      if (previous !== player) {
        previous.receive({type: 'response.output_item.done', item: click('late')});
        assert.equal(turn, i);
      }
      assert.equal(player.closeIfNeeded(false, 0), false);
      player.receive({type: 'response.output_item.done', item: click(String(i))});
      player.receive({type: 'input_audio_buffer.processed', input_index: player.sequence});
      assert.equal(player.closeIfNeeded(true, 0), false);
      assert.equal(player.closeIfNeeded(false, 1), false);
    }
    assert.deepEqual([...sessions, player.sequence], [64, 64, 52]);
    assert.equal(turn, 180);
  } finally {
    player.close();
  }
});

function voiceSession() {
  const sent = [], actions = [], played = [];
  const playback = {push: e => played.push(e.response_id), clear: () => { played.length = 0; }};
  const player = new Player({playback}, {
    action(action) { actions.push(action); return {ok: true}; },
    done() {}, error: assert.fail, ready: assert.fail,
  });
  player.ready = true;
  player.send = event => sent.push(event);
  const command = id => player.receive({
    type: 'response.function_call_arguments.done', name: 'command', call_id: id,
    arguments: JSON.stringify({words: '向上', action: 'click', x: 375, y: 950}),
  });
  const finish = decision => player.receive({type: 'input_audio_buffer.processed', input_index: player.sequence, decision});
  return {player, sent, actions, played, command, finish};
}

test('only speech-enabled sessions ask for audio and only a voice action opens a spoken turn', () => {
  assert.deepEqual(sessionConfig({}).modalities, ['text']);
  const config = sessionConfig({playback: {}});
  assert.deepEqual(config.modalities, ['text', 'audio']);
  assert.equal(config.playback_commit_policy, 'ack_only');
  const {player, sent, actions, played, command, finish} = voiceSession();
  const audio = id => player.receive({type: 'response.output_audio.delta', response_id: id, delta: 'AAAA'});
  try {
    player.observe('AUTO', 'board');
    command('spurious');
    audio('spurious');
    finish();
    assert.deepEqual(played, []);
    player.observe('VOICE', 'voice');
    command('one');
    command('one');
    finish();
    assert.deepEqual(actions, [{x: 375, y: 950, direction: 'up'}]);
    assert.equal(sent.at(-2).type, 'conversation.item.create');
    assert.equal(sent.at(-1).session.extra_body.force_listen_count, 0);
    player.receive({type: 'session.updated'});
    player.observe('REPLY');
    assert.equal(sent.at(-1).video_frames, undefined);
    audio('reply');
    assert.deepEqual(played, ['reply']);
    command('during-reply');
    assert.deepEqual(actions, [{x: 375, y: 950, direction: 'up'}]);
    player.invalidate();
    audio('reply');
    finish('cancelled');
    assert.equal(sent.at(-2).type, 'output_audio_buffer.clear');
    assert.deepEqual(played, []);
    assert.equal(player.reply.active, false);
  } finally {
    player.close();
  }
});

test('listening never moves the board before the final voice observation', () => {
  const {player, actions, command, finish, sent} = voiceSession();
  try {
    player.observe('LISTEN', 'frame');
    command('early');
    finish();
    assert.deepEqual(actions, []);
    assert.equal(sent.filter(e => e.item?.call_id === 'early').length, 1);
    player.observe('VOICE', 'voice');
    command('final');
    finish();
    assert.deepEqual(actions, [{x: 375, y: 950, direction: 'up'}]);
  } finally {
    player.close();
  }
});

test('short commands keep their last speech in VOICE across a one-second boundary', () => {
  for (const count of [5, 6, 7, 8, 9, 18, 19]) {
    const units = [];
    const mic = new Utterance(() => {}, (pcm, final) => units.push({pcm, final}));
    mic.push(new Int16Array(3200));
    for (let i = 1; i <= count; i++) mic.push(new Int16Array(1600).fill(200 + i));
    mic.push(new Int16Array(3200));
    assert.ok(units.every(unit => !unit.final));
    mic.push(new Int16Array(1600));
    assert.equal(units.length, Math.ceil((count + 2) / 10));
    assert.ok(units.at(-1).final);
    const frames = units.flatMap(({pcm}) => Array.from({length: 10}, (_, i) => pcm[i * 1600]));
    assert.deepEqual(frames.slice(0, 2), [0, 0]);
    assert.deepEqual(frames.slice(2, count + 2), Array.from({length: count}, (_, i) => 201 + i));
    assert.ok(frames.slice(count + 2).every(value => !value));
    assert.equal(mic.active, false);
  }
});

test('a short pause across a unit boundary preserves the next syllable', () => {
  const units = [];
  const mic = new Utterance(() => {}, (pcm, final) => units.push({pcm, final}));
  mic.push(new Int16Array(16000).fill(480));
  mic.push(new Int16Array(3200));
  mic.push(new Int16Array(1600).fill(600));
  mic.push(new Int16Array(4800));
  assert.deepEqual(units.map(unit => unit.final), [false, true]);
  assert.equal(units[0].pcm.at(-1), 480);
  assert.equal(units[1].pcm[3199], 0);
  assert.equal(units[1].pcm[3200], 600);
});

test('unrelated transcripts cannot move the board or start automatic play', () => {
  const parse = (words, action) => actionFor({name: 'command', arguments: JSON.stringify({words, action})}, 'VOICE');
  assert.equal(parse('你好今天天气怎么样', 'auto'), null);
  assert.equal(parse('你自己玩吧、交给你了', 'auto'), null);
  assert.equal(parse('你最近心情怎么样', 'left'), null);
  assert.equal(parse('向上移动', 'down'), null);
  assert.equal(parse('请你慢一点', 'slower'), 'slower');
  assert.equal(parse('你自己玩吧', 'auto'), 'auto');
});

test('a missing end event cannot keep the board in spoken reply mode', () => {
  const {player, sent, command, finish} = voiceSession();
  try {
    player.observe('VOICE', 'frame');
    command('start');
    finish();
    for (let i = 0; i < 8; i++) {
      player.observe('REPLY');
      player.receive({type: 'response.output_audio.delta', response_id: 'r', delta: 'AAAA'});
      finish();
    }
    assert.equal(player.reply.active, false);
    assert.equal(sent.at(-1).session.extra_body.force_listen_count, 1000);
  } finally {
    player.close();
  }
});

test('session renewal waits for the spoken turn and queued sound or input', () => {
  const {player, command, finish} = voiceSession();
  try {
    player.sequence = 63;
    player.observe('VOICE', 'voice');
    command('spoken');
    finish();
    player.receive({type: 'response.output_audio.delta', response_id: 'r', delta: 'AAAA'});
    assert.equal(player.closeIfNeeded(false, 0), false);
    player.receive({type: 'response.output_audio.done', response_id: 'r'});
    player.config.playback.sources = new Set(['playing']);
    assert.equal(player.closeIfNeeded(false, 0), false);
    player.config.playback.sources.clear();
    assert.equal(player.closeIfNeeded(true, 0), false);
    assert.equal(player.closeIfNeeded(false, 1), false);
    assert.equal(player.closeIfNeeded(false, 0), true);
  } finally {
    player.close();
  }
});

test('speech sessions expose only command, retain typed coordinates and reject bare clicks', () => {
  for (const playback of [null, {}]) {
    const cfg = sessionConfig({mic: true, playback});
    assert.deepEqual(cfg.tools.map(t => t.name), ['command']);
    assert.deepEqual(cfg.tools[0].parameters.required, ['words', 'action']);
    assert.equal(cfg.tools[0].parameters.properties.x.type, 'integer');
    assert.equal(cfg.tools[0].parameters.properties.y.type, 'integer');
    assert.equal(actionFor(click(), 'VOICE'), null);
    assert.deepEqual(cfg.modalities, playback ? ['text', 'audio'] : ['text']);
  }
  const auto = sessionConfig({mic: false});
  assert.deepEqual(auto.tools.map(t => t.name), ['click']);
  assert.deepEqual(auto.modalities, ['text']);
});

test('a timed-out voice or reply unit cannot deliver a command into the next observation', () => {
  for (const mode of ['VOICE', 'REPLY']) {
    const {player, actions, command} = voiceSession();
    const errors = [];
    player.handlers.error = error => errors.push(error);
    try {
      player.observe(mode, 'old');
      if (mode === 'VOICE') player.invalidate();
      player.receive({type:'input_audio_buffer.processed', input_index:1, units:[{decision:'timed_out'}]});
      player.observe('VOICE', 'new');
      command('late');
      assert.deepEqual(actions, []);
      assert.equal(errors.length, 1);
    } finally {
      player.close();
    }
  }
});
