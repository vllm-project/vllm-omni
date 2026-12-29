// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import {nextCall, observation, realtimeURL, toolResult} from '../duplex.mjs';
import {directions} from './board.mjs';

const commands = [...directions, 'auto', 'pause', 'faster', 'slower'];
function tool(name, description, actions) {
  const properties = {};
  if (name === 'command') properties.words = {type: 'string', description: '逐字写下刚刚听到的语音口令'};
  properties.action = {type: 'string', enum: actions};
  return {
    type: 'function', name, description,
    parameters: {type: 'object', properties, required: Object.keys(properties)},
  };
}

export function sessionConfig({model}) {
  return {
    model, modalities: ['text'], temperature: 0, turn_detection: null,
    input_audio_format: 'pcm16', audio: {input: {sample_rate_hz: 16000}},
    instructions: '你正在实时玩2048，用户随时可以语音指挥你。只调用工具，不要说话。严格按每张图上方最新的模式执行。'
      + '看到 AUTO，必须马上调用 move 工具走一步。每次工具返回后都是新棋盘，请你立刻再次调用 move，不要等待，绝不能停。优先合并相同数字，尽量把大数留在左下角，避免反复横跳。'
      + '看到 VOICE 必须马上调用 command 工具执行刚才的口令，优先于之前的任何操作。用户说“你自己玩、交给你了、自动玩”就填 auto；“停、停下来、暂停游戏、我来”都填 pause，绝不是 down；“快点”填 faster；“慢点”填 slower；指定方向时才填 left、right、up、down。'
      + '当画面为 LISTEN，话还没说完，请等待。不要重复旧指令。',
    tools: [
      tool('move', '仅在 AUTO 画面走棋。每次看到新棋盘，必须且只能调用一次，每步之后继续。', directions),
      tool('command', '听从语音指令。VOICE 必须调用一次，用户要求你自己玩填 auto，停止填 pause，加快填 faster，减慢填 slower。', commands),
    ],
    extra_body: {
      auto_response: true, clock: 'input', slot_protocol: true, force_listen_count: 1000,
      ls_speak_threshold: 1, listening_budget: 64, sliding_window_mode: 'off',
    },
  };
}

export function actionFor(call, mode) {
  const name = mode === 'AUTO' ? 'move' : 'command';
  if (!['AUTO', 'VOICE'].includes(mode) || call.name !== name) return null;
  try {
    const args = JSON.parse(call.arguments);
    if (name === 'move') {
      return args && Object.keys(args).length === 1 && directions.includes(args.action) ? args.action : null;
    }
    if (typeof args?.words !== 'string' || !args.words.trim() || Object.keys(args).length !== 2
        || !commands.includes(args.action)) return null;
    if (args.action === 'down' && /停下|停一下|暂停/.test(args.words)) return 'pause';
    return args.action;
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

  observe(mode, frame, pcm, retry = false) {
    if (!this.ready || this.pending) return;
    this.pending = {mode, retry, valid: true};
    this.watchdog();
    this.send(observation(++this.sequence, frame, pcm));
  }

  invalidate() {
    if (this.pending) this.pending.valid = false;
  }

  receive(event) {
    if (event.type === 'error') {
      return this.fail(event.code === 'backend_unavailable' ? '模型未连接，请先启动 MiniCPM-o 服务'
        : event.error?.message || event.message || '模型会话出错');
    }
    if (event.type === 'session.updated') {
      clearTimeout(this.timeout);
      this.ready = true;
      this.handlers.ready();
      return;
    }
    if (event.type === 'input_audio_buffer.processed' && event.input_index === this.sequence) {
      clearTimeout(this.timeout);
      const previous = this.pending;
      this.pending = null;
      const failed = ['cancelled', 'aborted', 'timed_out', 'dropped', 'rejected'];
      if (failed.includes(event.decision) || event.units?.some(unit => failed.includes(unit.decision))) {
        return this.fail('模型未能处理这一帧，请重试');
      }
      this.handlers.done(previous);
      return;
    }
    const call = nextCall(event, this.seen);
    if (!call) return;
    const pending = this.pending;
    const action = pending?.valid && actionFor(call, pending.mode);
    let output = {ok: false, error: 'wait_for_next_frame'};
    if (action) {
      pending.valid = false;
      output = this.handlers.action(action, pending.mode);
    }
    this.send(toolResult(call, output));
  }

  fail(reason) {
    this.close();
    this.handlers.error(reason);
  }

  closeIfFull(speaking, queuedAudio) {
    if (this.sequence < 64 || this.pending || speaking || queuedAudio) return false;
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
