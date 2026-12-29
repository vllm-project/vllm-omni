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

test('voice-only actions require a finished utterance and the correct tool', () => {
  const config = sessionConfig({model: 'test'});
  assert.equal(config.extra_body.clock, 'input');
  assert.equal(config.extra_body.slot_protocol, true);
  assert.deepEqual(config.tools.map(t => t.name), ['move', 'command']);
  const voice = (words, action) => ({name: 'command', arguments: JSON.stringify({words, action})});
  assert.equal(actionFor(voice('暂停游戏', 'pause'), 'VOICE'), 'pause');
  assert.equal(actionFor(voice('停下来', 'down'), 'VOICE'), 'pause');
  assert.equal(actionFor(voice('向下移动', 'down'), 'VOICE'), 'down');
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
    action(direction) { actions.push(direction); return {ok: true}; },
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
    const item = call('move', 'up');
    player.receive({...item, type: 'response.function_call_arguments.done'});
    player.receive({type: 'response.output_item.done', item});
    player.receive({type: 'response.output_item.done', item: call('move', 'down', 'b')});
    assert.equal(sent.length, 3);
    assert.equal(JSON.parse(sent[1].item.output).ok, true);
    assert.equal(JSON.parse(sent[2].item.output).ok, false);
    player.receive({type: 'input_audio_buffer.processed', input_index: 1});
    player.observe('AUTO', 'frame2');
    player.invalidate();
    player.receive({type: 'response.output_item.done', item: call('move', 'left', 'c')});
    assert.equal(JSON.parse(sent[4].item.output).ok, false);
    assert.deepEqual(actions, ['up']);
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
      if (player.closeIfFull(false, 0)) {
        sessions.push(player.sequence);
        assert.equal(player.ready, false);
        player = connect();
      }
      player.observe('AUTO', `board-${i}`);
      if (previous !== player) {
        previous.receive({type: 'response.output_item.done', item: call('move', 'up', 'late')});
        assert.equal(turn, i);
      }
      assert.equal(player.closeIfFull(false, 0), false);
      player.receive({type: 'response.output_item.done', item: call('move', 'left', String(i))});
      player.receive({type: 'input_audio_buffer.processed', input_index: player.sequence});
      assert.equal(player.closeIfFull(true, 0), false);
      assert.equal(player.closeIfFull(false, 1), false);
    }
    assert.deepEqual([...sessions, player.sequence], [64, 64, 52]);
    assert.equal(turn, 180);
  } finally {
    player.close();
  }
});
