// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import {BrowserAgent} from './browser_agent.mjs';
import {Microphone} from './microphone.mjs';

const $ = id => document.getElementById(id);
const screen = $('screen');
let agent, microphone, config, frame, pointer, ringTimer;

function stop(message) {
  pointer = null;
  agent?.close();
  agent = null;
  microphone?.close();
  microphone = null;
  $('stop').disabled = true;
  $('start').disabled = !frame;
  $('mic').disabled = $('single').disabled = $('tool').disabled = $('task').disabled = false;
  $('status').textContent = message;
}

async function perform(revision, name, args) {
  const ok = await window.browserDriver('input', revision, name, args);
  if (ok && name !== 'key_press') {
    const mark = $('mark');
    mark.style.left = (args.to_x ?? args.x) / 10 + '%';
    mark.style.top = (args.to_y ?? args.y) / 10 + '%';
    mark.hidden = false;
    clearTimeout(ringTimer);
    ringTimer = setTimeout(() => { mark.hidden = true; }, 450);
  }
  return ok;
}

async function capture() {
  try {
    const time = performance.now();
    const shot = await window.browserDriver('capture');
    if (shot) {
      const previous = frame;
      frame = {...shot, time};
      if (!previous) stop('已就绪，等待开始');
      else if (shot.revision !== previous.revision) stop('页面已切换，请确认后重新开始');
      screen.src = 'data:image/jpeg;base64,' + shot.image;
      agent?.observe(frame);
    }
    setTimeout(capture, 100);
  } catch (error) {
    frame = null;
    stop(error.message);
  }
}

document.querySelector('form').onsubmit = async event => {
  event.preventDefault();
  const task = $('task').value.trim();
  if (!task || agent || !frame) return;
  $('start').disabled = $('mic').disabled = $('single').disabled = $('tool').disabled = $('task').disabled = true;
  $('stop').disabled = false;
  $('last').textContent = '';
  $('status').textContent = '正在连接…';
  const current = agent = new BrowserAgent({
    model: 'minicpmo-5.5', keys: config.keys, task, tool: $('tool').value, mic: $('mic').checked, single: $('single').checked, perform,
    report(text) { if (agent === current) $('last').textContent = text; },
    ready() { if (agent === current) $('status').textContent = '正在观察页面'; },
    stop(message) { if (agent === current) stop(message); },
  });
  try {
    if ($('mic').checked) {
      microphone = new Microphone();
      await microphone.open(data => current.hear(data), () => current.stop('麦克风已断开'));
    }
    if (agent === current) current.connect();
  } catch (error) { current.stop(error.message); }
};

function point(e) {
  const rect = screen.getBoundingClientRect();
  return {x: Math.round(1000 * (e.clientX - rect.left) / rect.width),
          y: Math.round(1000 * (e.clientY - rect.top) / rect.height)};
}

screen.onpointerdown = e => {
  if (!frame || !e.isPrimary || e.button !== 0) return;
  stop('手动控制中');
  pointer = {start: point(e), revision: frame.revision};
  screen.setPointerCapture(e.pointerId);
};
screen.onpointerup = async e => {
  if (!pointer || !e.isPrimary) return;
  const {start, revision} = pointer;
  pointer = null;
  const end = point(e);
  const drag = Math.hypot(start.x - end.x, start.y - end.y) > 5;
  const ok = drag ? await perform(revision, 'drag', {...start, to_x:end.x, to_y:end.y})
    : await perform(revision, 'click', start);
  if (!ok) stop('操作未执行，请重试');
};
screen.onpointercancel = () => { pointer = null; };
$('stop').onclick = () => stop('已停止');
window.addEventListener('keydown', e => { if (e.key === 'Escape') stop('已停止'); });
window.addEventListener('pagehide', () => stop('已停止'));
document.addEventListener('visibilitychange', () => { if (document.hidden) stop('窗口已隐藏，已停止'); });

if (window.browserDriver) {
  config = await window.browserDriver('config');
  $('origin').textContent = config.origin;
  capture();
}
