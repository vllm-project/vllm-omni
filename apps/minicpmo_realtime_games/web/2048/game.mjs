// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import {agentClick, clickAt} from '../click.mjs';
import {legalMoves, newGame, play} from './board.mjs';
import {Player} from './realtime.mjs';
import {Microphone} from '../microphone.mjs';
import {VoicePlayback} from '../playback.mjs';
import {Utterance} from './voice.mjs';

const $ = id => document.getElementById(id);
const config = {realtimePath: '/v1/realtime', model: new URLSearchParams(location.search).get('model') || 'minicpmo-5.5'};
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
const labels = {left: '左', up: '上', right: '右', down: '下'};
const speeds = ['慢速', '常速', '快速'];
const interval = [1500, 750, 260];
const idle = '点“开启语音”说方向，或点“AI 接管”自动走棋。';
const slots = Array.from({length: 16}, (_, i) => {
  const slot = document.createElement('div');
  slot.className = 'slot';
  slot.style.gridArea = (1 + (i >> 2)) + ' / ' + (1 + i % 4);
  $('board').append(slot);
  return slot;
});

let game = newGame();
let previous;
let best = 0;
try { best = Number(localStorage.getItem('omni2048.best')) || 0; } catch {}
let player, mic, timer, playback;
let opening = false;
let auto = false;
let speed = 1;
let misses = 0;
let lastFrame = 0;
let settledAt = 0;
const audio = [];

function tile(node, value) {
  node.dataset.value = value;
  node.textContent = value;
  node.dataset.length = String(value).length;
}

function paint(result) {
  const board = $('board');
  board.querySelectorAll('.tile').forEach(el => el.remove());
  const animate = !reduced.matches && result;
  settledAt = animate ? performance.now() + 240 : 0;
  game.cells.forEach((value, i) => {
    if (!value) return;
    const node = document.createElement('div');
    node.className = 'tile';
    node.style.gridArea = slots[i].style.gridArea;
    tile(node, value);
    board.append(node);
    if (!animate) return;
    if (result.added === i) {
      node.animate({scale: [0, 1]}, {duration: 110, delay: 95, fill: 'backwards'});
      return;
    }
    const merge = result.merged.includes(i);
    for (const {from, to} of result.moves) {
      if (to !== i) continue;
      const moving = merge ? node.cloneNode() : node;
      if (merge) {
        tile(moving, value / 2);
        board.append(moving);
      }
      const dx = slots[from].offsetLeft - slots[to].offsetLeft;
      const dy = slots[from].offsetTop - slots[to].offsetTop;
      const slide = moving.animate({translate: [dx + 'px ' + dy + 'px', '0px 0px']}, 100);
      if (merge) slide.onfinish = () => moving.remove();
    }
    if (merge) node.animate({scale: [0, 1.13, 1]}, {duration: 145, delay: 95, fill: 'backwards'});
  });
  board.setAttribute('aria-label', '棋盘，从上到下，0 表示空格。' +
    [0, 4, 8, 12].map(i => game.cells.slice(i, i + 4).join(' ')).join('，'));
  if (game.score > best) {
    best = game.score;
    try { localStorage.setItem('omni2048.best', best); } catch {}
  }
  $('score').textContent = game.score;
  $('best').textContent = best;
  $('turns').textContent = game.turns;
  tile($('next'), game.next);
  $('undo').disabled = !previous;
  const available = result?.available ?? legalMoves(game.cells);
  for (const button of document.querySelectorAll('[data-dir]')) {
    button.disabled = !available.includes(button.dataset.dir);
  }
  if (animate && result.points) {
    $('gain').textContent = '+' + result.points;
    $('gain').animate({opacity: [1, 0], translate: ['0 0', '0 -28px']}, 650);
  }
}

const surface = $('surface');
const canvas = document.createElement('canvas');
const pen = canvas.getContext('2d');

function snapshot(mode) {
  const rect = surface.getBoundingClientRect();
  canvas.width = 480;
  canvas.height = Math.round(canvas.width * rect.height / rect.width);
  pen.scale(canvas.width / rect.width, canvas.height / rect.height);
  pen.fillStyle = '#e3eee9';
  pen.fillRect(0, 0, rect.width, rect.height);
  pen.textAlign = 'center';
  pen.textBaseline = 'middle';
  if (mode === 'VOICE') {
    pen.fillStyle = '#162533';
    pen.font = 'bold 32px sans-serif';
    pen.fillText(mode, rect.width / 2, rect.width / 2 - 23);
    pen.font = 'bold 22px sans-serif';
    pen.fillText('Call command now', rect.width / 2, rect.width / 2 + 25);
  }
  for (const el of surface.querySelectorAll('.slot, .tile, button[data-dir]')) {
    const button = el.dataset.dir;
    if (!button && mode !== 'AUTO') continue;
    const box = el.getBoundingClientRect();
    const x = box.left - rect.left, y = box.top - rect.top;
    const cx = x + box.width / 2, cy = y + box.height / 2;
    const css = getComputedStyle(el);
    pen.fillStyle = el.disabled ? '#b4c9c5' : css.backgroundColor;
    pen.beginPath();
    pen.roundRect(x, y, box.width, box.height, 9);
    pen.fill();
    pen.fillStyle = css.color;
    if (el.disabled && mode === 'AUTO') continue;
    if (button) {
      const center = [cx / rect.width, cy / rect.height].map(v => Math.round(v * 1000));
      pen.font = 'bold 22px sans-serif';
      pen.fillText(el.getAttribute('aria-label'), cx, cy - 8, box.width);
      pen.font = 'bold 15px sans-serif';
      pen.fillText('x=' + center[0] + ' y=' + center[1], cx, cy + 11, box.width - 4);
    } else {
      pen.font = 'bold ' + css.fontSize + ' sans-serif';
      pen.fillText(el.textContent, cx, cy, box.width);
    }
  }
  if (mode === 'AUTO') {
    pen.fillStyle = '#162533';
    pen.font = 'bold 20px sans-serif';
    pen.fillText('AUTO  ·  Click (x, y)  #' + (player.sequence + 1), rect.width / 2, rect.width + 19);
  }
  return canvas.toDataURL('image/jpeg', .9).split(',')[1];
}

function status(message, error = false) {
  if (error || !auto || mic || !$('status').classList.contains('error')) {
    $('status').textContent = message;
    $('status').classList.toggle('error', error);
  }
  $('badge').textContent = auto ? 'AI 接管中' : opening ? '请求麦克风' : mic ? '语音模式' : '手动模式';
  $('auto').setAttribute('aria-pressed', auto);
  $('auto').querySelector('span').textContent = auto ? '停止接管' : 'AI 接管';
  $('micInfo').hidden = !mic || opening;
  if (mic && !opening) {
    $('micMode').textContent = !player?.ready ? '麦克风已开 · 模型连接中'
      : playback ? '麦克风已开 · 语音回应' : '麦克风已开 · 仅文字回应';
  }
  $('voice').setAttribute('aria-pressed', !!mic && !opening);
  $('voice').querySelector('span').textContent = opening ? '取消请求' : mic ? '关闭语音' : '开启语音';
  document.body.toggleAttribute('data-auto', auto);
  document.body.toggleAttribute('data-mic', !!mic);
}

function setSpeed(value) {
  speed = Math.max(0, Math.min(2, value));
  for (const button of document.querySelectorAll('[data-speed]')) {
    button.setAttribute('aria-pressed', Number(button.dataset.speed) === speed);
  }
}

function clearCommand() {
  player?.invalidate();
  utterance.reset();
  audio.length = 0;
}

function stop(message = idle, error = false) {
  clearTimeout(timer);
  clearCommand();
  closeMic();
  player?.close();
  player = null;
  auto = false;
  status(message, error);
}

function blockedMove(direction) {
  const message = '向' + labels[direction] + '无法移动，换个方向试试。';
  status(message);
  return {ok: false, error: 'no_change', message};
}

function move(direction, source) {
  if (!$('result').hidden) return false;
  const button = document.querySelector('[data-dir="' + direction + '"]');
  button.classList.add('pressed');
  setTimeout(() => button.classList.remove('pressed'), 140);
  const result = play(game, direction);
  if (!result) {
    blockedMove(direction);
    return false;
  }
  previous = game;
  game = result.state;
  paint(result);
  const points = result.points ? '，得 ' + result.points + ' 分' : '';
  status(source + '向' + labels[direction] + '移动' + points);
  if (result.won || result.over) {
    $('result').querySelector('h2').textContent = result.won ? '合出 2048！' : '没有可移动的方块了';
    $('result').querySelector('p').textContent = game.turns + ' 步 · ' + game.score + ' 分';
    $('result').hidden = false;
    $('continue').hidden = result.over;
    $('auto').disabled = $('voice').disabled = true;
    queueMicrotask(() => stop('本局得分 ' + game.score));
  }
  return true;
}

function manual(direction) {
  if (!$('result').hidden) return;
  if (mic) clearCommand();
  else stop();
  auto = false;
  move(direction, '你');
}

function handleAction(action, mode) {
  if (typeof action === 'object') {
    if (mode === 'VOICE') auto = false;
    const {x, y, direction} = action;
    if (direction && document.querySelector('[data-dir="' + direction + '"]').disabled) {
      return blockedMove(direction);
    }
    const result = clickAt(surface, {x, y}, target => {
      const button = target.closest('button[data-dir]:enabled');
      return button && (!direction || direction === button.dataset.dir);
    });
    misses = result.ok ? 0 : misses + 1;
    if (result.error === 'miss') {
      status(direction ? '听到“向' + labels[direction] + '”，但未点中对应按钮。' : '未点中方向按钮。');
    }
    if (auto) {
      result.next = result.ok ? '下一张图是新棋盘，立刻调用 click 继续。' : '这次没有移动，立刻点击其他方向。';
    }
    return result;
  }
  if (action === 'auto' || action === 'pause') {
    auto = action === 'auto';
    misses = 0;
    status(auto ? '已接手，随时可以叫停。' : '已停下，等你下一条口令。');
  } else {
    setSpeed(speed + (action === 'faster' ? 1 : -1));
    status('AI 速度已调至' + speeds[speed] + '。');
  }
  return {ok: true, auto, speed: speeds[speed], next: auto ? '看下一张 AUTO 画面点击方向按钮。' : '等待语音'};
}

const utterance = new Utterance(
  () => {
    audio.length = 0;
    if (player?.sequence) {
      player.close();
      player = null;
    } else player?.invalidate();
    status('正在听…');
    pump();
  },
  (pcm, final) => {
    if (audio.length >= 5) return stop('语音积压，请检查连接后重试。', true);
    if (final && !player?.sequence && !audio.length) audio.push({mode: 'LISTEN'});
    audio.push({pcm, mode: final ? 'VOICE' : 'LISTEN'});
    if (final) status('正在识别口令…');
    pump();
  },
);

function onDone(observation) {
  if (observation?.valid) {
    if (observation.mode === 'AUTO') misses++;
    if (observation.mode === 'VOICE') {
      if (!observation.retry) audio.unshift({mode: 'VOICE', retry: true});
      else status('没听清，请再说一次。');
    }
  }
  if (misses >= 5 && auto) {
    auto = false;
    status('AI 暂时没找到可走的方向，请手动走一步。');
  }
  pump();
}

function pump() {
  clearTimeout(timer);
  if (!auto && !mic) {
    player?.close();
    player = null;
    return;
  }
  if (opening) return;
  const pendingVoice = player?.config.mic && player.pending;
  const voiceTurn = !!mic && (!auto || utterance.active || audio.length > 0 || !!pendingVoice || !!player?.reply?.active);
  if (player && player.config.mic !== voiceTurn) {
    if (playback?.sources.size) {
      timer = setTimeout(pump, 60);
      return;
    }
    player.close();
    player = null;
  }
  if (player?.pending) return;
  if (player?.closeIfNeeded(utterance.active, audio.length)) player = null;
  if (!player) {
    if (!utterance.active) status('正在连接模型…');
    player = new Player({...config, playback: voiceTurn ? playback : null, mic: voiceTurn}, {
      ready() {
        if (utterance.active) status('正在听…');
        else if (audio.length) status('正在识别口令…');
        else status(auto ? 'AI 正在看棋盘…' : '试着说“向左”或“你自己玩”。');
        pump();
      },
      action: handleAction, done: onDone, error: reason => stop(reason, true),
    });
    try {
      player.connect();
    } catch {
      stop('无法连接模型，请检查 WebSocket 地址。', true);
    }
    return;
  }
  if (!player.ready) return;
  if (audio.length) {
    const unit = audio.shift();
    player.observe(unit.mode, unit.mode === 'VOICE' ? snapshot('VOICE') : null, unit);
  } else if (player.reply?.active && !utterance.active) {
    player.observe('REPLY');
  } else if (auto && !utterance.active) {
    const wait = Math.max(settledAt, lastFrame + interval[speed]) - performance.now();
    if (wait > 0) timer = setTimeout(pump, Math.ceil(wait));
    else {
      lastFrame = performance.now();
      player.observe('AUTO', snapshot('AUTO'));
    }
  }
}

$('auto').onclick = () => {
  clearCommand();
  auto = !auto;
  misses = lastFrame = 0;
  status(auto ? 'AI 正在看棋盘…' : '已停下，你可以继续操作。');
  pump();
};

function closeMic() {
  opening = false;
  if (playback) {
    player?.close();
    player = null;
    playback = null;
  }
  mic?.close();
  mic = null;
}

async function supportsSpeech() {
  let info;
  try {
    const response = await fetch('/api/model-status', {cache: 'no-store', signal: AbortSignal.timeout(2500)});
    if (!response.ok) return false;
    info = await response.json();
  } catch {
    return false;
  }
  if (info.state === 'queued' || info.state === 'loading') throw Error('模型正在准备，请稍后再开启语音。');
  if (info.state === 'offline' || info.state === 'unavailable') throw Error('模型服务不可用，请检查连接后重试。');
  return info.speech === true;
}

$('voice').onclick = async () => {
  clearCommand();
  if (mic) {
    closeMic();
    status('麦克风已关闭。');
  } else {
    const capture = mic = new Microphone();
    opening = true;
    status('正在请求麦克风权限…');
    try {
      const [speak] = await Promise.all([
        supportsSpeech(),
        capture.open(samples => utterance.push(samples), () => stop('麦克风已断开。', true), $('level')),
      ]);
      if (capture !== mic) return;
      opening = false;
      if (speak) playback = new VoicePlayback(capture.context);
      status('试着说“向左”或“你自己玩”。');
    } catch (error) {
      if (capture !== mic) return;
      clearCommand();
      closeMic();
      status(error.name === 'NotAllowedError' ? '请允许此网站使用麦克风后重试。' : error.message, true);
    }
  }
  pump();
};

function resume() {
  $('result').hidden = true;
  $('auto').disabled = $('voice').disabled = false;
  status(idle);
}

function start() {
  stop();
  resume();
  game = newGame();
  previous = null;
  paint();
}

$('undo').onclick = () => {
  if (!previous) return;
  stop();
  resume();
  game = previous;
  previous = null;
  paint();
  status('已撤销上一步。');
};
$('continue').onclick = resume;
$('again').onclick = start;
$('reset').onclick = () => {
  stop();
  if (!game.turns || !$('result').hidden) return start();
  $('confirm').returnValue = '';
  $('confirm').showModal();
};
$('confirm').onclose = () => { if ($('confirm').returnValue === 'reset') start(); };
$('help').onclick = () => { stop(); $('guide').showModal(); };
for (const button of document.querySelectorAll('[data-speed]')) {
  button.onclick = () => { setSpeed(Number(button.dataset.speed)); pump(); };
}
for (const button of document.querySelectorAll('[data-dir]')) {
  button.onclick = event => {
    if (!event[agentClick]) return manual(button.dataset.dir);
    const ok = move(button.dataset.dir, auto ? 'AI ' : '按口令');
    event[agentClick] = ok ? {ok} : {ok, error: 'no_change'};
  };
}

const keys = {arrowup: 'up', arrowdown: 'down', arrowleft: 'left', arrowright: 'right',
  w: 'up', a: 'left', s: 'down', d: 'right'};
window.addEventListener('keydown', event => {
  if (event.altKey || event.ctrlKey || event.metaKey || document.querySelector('dialog[open]')) return;
  const key = event.key.toLowerCase();
  if (key === 'escape') stop();
  if (key === 'z' && !event.repeat) $('undo').click();
  if (Object.hasOwn(keys, key)) {
    event.preventDefault();
    manual(keys[key]);
  }
});
let pointer;
$('board').onpointerdown = event => {
  if (!event.isPrimary || event.button !== 0) return;
  $('board').setPointerCapture(event.pointerId);
  pointer = event;
};
$('board').onpointercancel = () => { pointer = null; };
$('board').onpointerup = event => {
  if (pointer?.pointerId !== event.pointerId) return;
  const x = event.clientX - pointer.clientX, y = event.clientY - pointer.clientY;
  pointer = null;
  if (Math.max(Math.abs(x), Math.abs(y)) < 22) return;
  manual(Math.abs(x) > Math.abs(y) ? (x > 0 ? 'right' : 'left') : (y > 0 ? 'down' : 'up'));
};
window.addEventListener('resize', () => player?.invalidate());
document.addEventListener('visibilitychange', () => {
  if (document.hidden && (player || mic)) stop('页面已暂停，点击按钮重新连接。');
});
window.addEventListener('pagehide', () => stop());
paint();
