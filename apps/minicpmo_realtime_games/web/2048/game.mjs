// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import {directions, legalMoves, newGame, play} from './board.mjs';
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
  if (animate && result.points) {
    $('gain').textContent = '+' + result.points;
    $('gain').animate({opacity: [1, 0], translate: ['0 0', '0 -28px']}, 650);
  }
}

const canvas = document.createElement('canvas');
canvas.width = 384;
canvas.height = 464;
const pen = canvas.getContext('2d');

function snapshot(mode) {
  pen.fillStyle = '#e3eee9';
  pen.fillRect(0, 0, 384, 464);
  pen.fillStyle = '#162533';
  pen.textAlign = 'center';
  pen.font = 'bold 32px sans-serif';
  if (mode !== 'AUTO') {
    pen.fillText(mode, 192, 205);
    pen.font = 'bold 22px sans-serif';
    pen.fillText(mode === 'VOICE' ? 'Call command now' : 'Wait for voice', 192, 256);
    return canvas.toDataURL('image/jpeg', .9).split(',')[1];
  }
  pen.fillText('AUTO  ·  MOVE #' + (game.turns + 1), 192, 36);
  pen.font = 'bold 19px sans-serif';
  pen.fillText('Move: ' + legalMoves(game.cells).join(' / '), 192, 69);
  game.cells.forEach((value, i) => {
    const x = (i % 4) * 94 + 7, y = (i >> 2) * 94 + 85;
    pen.fillStyle = value ? '#fffef8' : '#b4c9c5';
    pen.fillRect(x, y, 88, 88);
    if (value) {
      pen.fillStyle = '#172332';
      pen.font = 'bold 40px sans-serif';
      pen.fillText(value, x + 44, y + 14 + 44, 82);
    }
  });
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

function move(direction, source) {
  if (!$('result').hidden) return false;
  const button = document.querySelector('[data-dir="' + direction + '"]');
  button.classList.add('pressed');
  setTimeout(() => button.classList.remove('pressed'), 140);
  const result = play(game, direction);
  if (!result) {
    status('向' + labels[direction] + '无法移动，换个方向试试。');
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
  if (directions.includes(action)) {
    if (mode === 'VOICE') auto = false;
    const ok = move(action, mode === 'AUTO' ? 'AI ' : '按口令');
    misses = ok ? 0 : misses + 1;
    if (!auto) return ok ? {ok} : {ok, error: '无法向' + labels[action] + '移动，请换个方向'};
    return {ok, next: '继续游戏，立刻调用 move。允许的方向：' + legalMoves(game.cells).join(', ')};
  }
  if (action === 'auto' || action === 'pause') {
    auto = action === 'auto';
    misses = 0;
    status(auto ? '已接手，随时可以叫停。' : '已停下，等你下一条口令。');
  } else {
    setSpeed(speed + (action === 'faster' ? 1 : -1));
    status('AI 速度已调至' + speeds[speed] + '。');
  }
  return {ok: true, auto, speed: speeds[speed], next: auto ? '立刻调用 move 开始连续走棋。' : '等待语音'};
}

const utterance = new Utterance(
  () => {
    audio.length = 0;
    if (playback && !auto && player?.sequence) {
      player.close();
      player = null;
    } else player?.invalidate();
    status('正在听…');
    if (!auto || !playback) audio.push({mode: 'LISTEN'});
    pump();
  },
  (pcm, final, trailingSilence) => {
    if (audio.length >= 5) return stop('语音积压，请检查连接后重试。', true);
    audio.push({pcm, trailingSilence, mode: final ? 'VOICE' : 'LISTEN'});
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
  if (opening || player?.pending) return;
  if (player?.closeIfNeeded(utterance.active, audio.length, auto ? misses : 0)) player = null;
  if (!player) {
    if (!utterance.active) status('正在连接模型…');
    player = new Player({...config, playback}, {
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
    player.observe(unit.mode, snapshot(unit.mode), unit);
  } else if (player.reply?.active && !utterance.active) {
    player.observe('REPLY');
  } else if (auto && !utterance.active) {
    const wait = lastFrame + interval[speed] - performance.now();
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
      if (speak) {
        player?.close();
        player = null;
        playback = new VoicePlayback(capture.context);
      }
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
  button.onclick = () => manual(button.dataset.dir);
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
document.addEventListener('visibilitychange', () => {
  if (document.hidden && (player || mic)) stop('页面已暂停，点击按钮重新连接。');
});
window.addEventListener('pagehide', () => stop());
paint();
