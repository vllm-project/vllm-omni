// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import {isSessionError, nextCall, observation, realtimeURL, toolResult} from '../duplex.mjs';
import {SpokenReply} from '../playback.mjs';
import {clickTool, parseClick, validPoint} from '../click.mjs';

const commandWords = {
  pause: /停|我来|别动|别走|\b(pause|stop)\b/i,
  auto: /自动|自己|交给|接管|你来|你玩|继续|帮我|开始|代玩|\b(auto|play|start|resume)\b/i,
  faster: /快|加速|提速|\bfaster\b/i, slower: /慢|减速|降速|\bslower\b/i,
};
const command = {
  type: 'function', name: 'command',
  description: '仅在 VOICE 时执行语音口令。指定方向时填 click，并填写对应箭头的 x、y 坐标。',
  parameters: {
    type: 'object', required: ['words', 'action'],
    properties: {
      words: {type: 'string', description: '逐字转写刚刚听到的口令'},
      action: {type: 'string', enum: ['click', ...Object.keys(commandWords)]},
      ...clickTool.parameters.properties,
    },
  },
};

export function sessionConfig({model, playback, mic = false}) {
  return {
    model, modalities: playback ? ['text', 'audio'] : ['text'], temperature: 0, turn_detection: null,
    ...(playback ? {playback_commit_policy: 'ack_only', overlap_policy: 'listen_only'} : {}),
    input_audio_format: 'pcm16', audio: {input: {sample_rate_hz: 16000}},
    instructions: mic
      ? '你正在实时玩2048。用户用中文指挥你，每次说一条口令。严格按最新的画面执行。'
        + (playback ? '收到 command 工具结果后，用中文简短确认一次执行结果，不要解说棋盘，不要重复。' : '只调用工具，不要说话。')
        + '看到 LISTEN 等待用户说完。看到 VOICE 立即调用一次 command 记录刚听到的口令，words 填原话。'
        + '“你自己玩吧、交给你了、自动玩、你来接管”填 auto，“停、停下来、暂停游戏、我来”填 pause，“快一点”填 faster，“慢一点”填 slower。'
        + '只有指定上下左右方向时才填 click，并填写对应方向按钮上标出的 x、y 两个整数。'
      : '你正在实时玩2048。每张 AUTO 图都必须立刻调用一次 click，连续操作，不要等待。'
        + '看棋盘选择能移动或合并的方向，点击底部对应按钮。只能点击最下方印有 x 和 y 的白色方向按钮，不要点击棋盘中的数字或灰色按钮。读取按钮上的 x 和 y 两个整数，作为 click 的两个参数。每一帧只调用一次 click。'
        + '工具返回后立即观察下一张图并再次点击，无法移动时换一个方向。'
        + '只调用工具，不要说话。',
    tools: mic ? [command] : [clickTool],
    extra_body: {
      auto_response: true, clock: 'input', slot_protocol: true, force_listen_count: 1000,
      ls_speak_threshold: 1, listening_budget: 64, sliding_window_mode: 'off',
    },
  };
}

export function actionFor(call, mode) {
  if (mode === 'AUTO') return parseClick(call);
  if (mode !== 'VOICE' || call.name !== command.name) return null;
  try {
    const {words, action, ...point} = JSON.parse(call.arguments);
    if (typeof words !== 'string' || !words.trim()) return null;
    if (commandWords.pause.test(words)) return 'pause';
    if (action === 'click') {
      const match = words.trim().match(/^(?:请)?(?:你|帮我)?[向往朝]?([左右上下])(?=[移滑走挪吧。！!]|一[步下格点]|$)/)
        || words.match(/\b(left|right|up|down)\b/i);
      if (!match || !validPoint(point)) return null;
      const dir = match[1].toLowerCase();
      return {...point, direction: {左: 'left', 右: 'right', 上: 'up', 下: 'down'}[dir] || dir};
    }
    if (Object.keys(point).length || typeof action !== 'string' || !Object.hasOwn(commandWords, action)) return null;
    return commandWords[action].test(words) ? action : null;
  } catch {
    return null;
  }
}

export class Player {
  constructor(config, handlers) {
    this.config = config;
    this.handlers = handlers;
    this.seen = new Set();
    this.sequence = 0;
    if (config.playback) this.reply = new SpokenReply(config.playback, e => this.send(e), () => 1000);
  }

  connect() {
    const url = realtimeURL(this.config.realtimePath, this.config.model);
    const socket = this.socket = new WebSocket(url);
    this.watchdog();
    socket.onopen = () => this.send({type: 'session.update', session: sessionConfig(this.config)});
    socket.onmessage = event => {
      try {
        this.receive(JSON.parse(event.data));
      } catch (error) {
        this.fail(error.message);
      }
    };
    socket.onerror = socket.onclose = () => this.fail('模型连接中断，请检查推理服务');
  }

  watchdog() {
    clearTimeout(this.timeout);
    this.timeout = setTimeout(() => this.fail('模型响应超时，请检查服务后重试'), 45000);
  }

  send(event) {
    if (this.socket?.readyState === WebSocket.OPEN) this.socket.send(JSON.stringify(event));
  }

  observe(mode, frame, {pcm, retry = false, trailingSilence = false} = {}) {
    if (!this.ready || this.pending) return;
    if (this.early && mode === 'VOICE' && trailingSilence) {
      const {call, action} = this.early;
      this.early = null;
      this.execute(call, action, mode);
      this.handlers.done(null);
      return;
    }
    this.discardEarly();
    this.pending = {mode, retry, valid: true};
    this.watchdog();
    this.send(observation(++this.sequence, frame, pcm));
  }

  discardEarly() {
    if (!this.early) return;
    this.send(toolResult(this.early.call, {ok: false, error: 'still_speaking'}));
    this.early = null;
  }

  invalidate() {
    this.discardEarly();
    this.reply?.interrupt(this.sequence);
    if (this.pending) this.pending.valid = false;
  }

  receive(event) {
    if (isSessionError(event)) {
      return this.fail(event.code === 'backend_unavailable' ? '模型未连接，请先启动 MiniCPM-o 服务'
        : event.error?.message || event.message || '模型会话出错');
    }
    this.reply?.receive(event, this.sequence);
    if (event.type === 'session.updated' && !this.ready) {
      clearTimeout(this.timeout);
      this.ready = true;
      this.handlers.ready();
      return;
    }
    if (event.type === 'input_audio_buffer.processed' && this.pending && event.input_index === this.sequence) {
      clearTimeout(this.timeout);
      const previous = this.pending;
      this.pending = null;
      const failed = ['cancelled', 'aborted', 'timed_out', 'dropped', 'rejected'];
      const failure = failed.includes(event.decision) || event.units?.some(unit => failed.includes(unit.decision));
      if (failure && previous.valid && previous.mode !== 'REPLY') {
        return this.fail('模型未能处理这一帧，请重试');
      }
      this.reply?.expire(this.sequence);
      this.handlers.done(previous);
      return;
    }
    const call = nextCall(event, this.seen);
    if (!call) return;
    const pending = this.pending;
    const listening = pending?.mode === 'LISTEN';
    const action = pending?.valid && actionFor(call, listening ? 'VOICE' : pending.mode);
    if (!action) {
      this.send(toolResult(call, {ok: false, error: 'wait_for_next_frame'}));
      return;
    }
    pending.valid = false;
    if (listening) this.early = {call, action};
    else this.execute(call, action, pending.mode);
  }

  execute(call, action, mode) {
    const output = this.handlers.action(action, mode);
    this.send(toolResult(call, output));
    if (mode === 'VOICE') this.reply?.start(this.sequence);
  }

  fail(reason) {
    this.close();
    this.handlers.error(reason);
  }

  closeIfNeeded(speaking, queuedAudio) {
    if (this.sequence < 64 || this.pending || speaking || queuedAudio
        || this.reply?.active || this.config.playback?.sources?.size) return false;
    this.close();
    return true;
  }

  close() {
    clearTimeout(this.timeout);
    this.ready = false;
    this.invalidate();
    const socket = this.socket;
    if (!socket) return;
    socket.onopen = socket.onmessage = socket.onerror = socket.onclose = null;
    this.send({type: 'session.close'});
    socket.close();
    this.socket = null;
  }
}
