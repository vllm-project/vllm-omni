// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import {clickTool, parseClick} from '../click.mjs'
import {inputFailed, isSessionError, nextCall, observation, realtimeURL, toolResult} from '../duplex.mjs'
import {Microphone, hasVoice} from '../microphone.mjs'
import {SpokenReply} from '../playback.mjs'
import {ROUND} from './engine.mjs'
import {fruitNames, colorNames, taskFor, targetFor} from './targets.mjs'

const VISION_FPS = 3
const SILENT_SESSION_FRAMES = 64

const targetTool = {
  type: 'function', name: 'set_target',
  description: '仅在“确认口令”时调用一次，按刚刚听到的完整语音切换目标。“听口令”表示话还没说完，此时必须等待。禁止根据画面中的水果切换。',
  parameters: {
    type: 'object', properties: {
      words: {type: 'string', description: '逐字转写用户刚刚说的完整口令，禁止重复之前的口令'},
      fruit: {type: 'string', description:
        '填水果名（' + fruitNames.join('、') + '）或颜色（' + colorNames.join('、') + '）。'
        + '保留组合和排除条件，例如红色和黄色、除了绿色都切、红色不要草莓、再加上绿色。'},
    },
    required: ['words', 'fruit'],
  },
}

export function sessionConfig(model, task, {mic = false, speak = false, forecast = true} = {}) {
  const realtime = mic || speak
  const voice = task
    ? '语音优先。画面“确认口令”表示用户已说完，调用 set_target。只转写刚听到的中文口令，不要抄画面文字。保留用户说的水果和颜色，忽略之前的任务。'
    : '用户会用中文指定目标。听到语音立即停止切水果。只根据刚听到的这句话调用 set_target，逐字转写，保留原话中的水果名或颜色，忽略之前的任务。'
  return {
    model, modalities: speak ? ['text','audio'] : ['text'], temperature: 0,
    instructions: '你正在实时玩切水果。'
      + (mic ? voice : '当前任务：' + (task || '等待指定水果或颜色') + '。')
      + '每帧以画面顶部最新的“只切”指令为准。颜色只看完整果实的外皮，忽略叶片。'
      + (forecast ? '找到符合目标的水果，读取它身上黑底白字的两个数字，左边是x，右边是y，原样填入 click(x,y)。数字已预估移动后的点击位置。每帧只点击一个目标，看不到符合目标的带数字水果就等待。'
        : '匹配任一指定目标且未被排除时，调用 click 点击水果中心。优先点击接近最高处的目标。固定网格的白字是格子中心坐标(x,y)，每格宽高200，参考最近的白字估算水果中心坐标。每帧最多点击一次。')
      + '切完立刻看下一帧，连续出刀，不用等待确认。其他水果和炸弹都跳过，没有目标就等待。'
      + (speak ? '每次 set_target 成功后，只说一次“好，只切”加上新目标，随后静默操作。禁止解说游戏。' : '只调用工具，不要说话。'),
    input_audio_format: 'pcm16', sample_rate_hz: 16000, turn_detection: null,
    overlap_policy: 'listen_only', playback_commit_policy: 'ack_only',
    audio: {input: {sample_rate_hz: 16000}},
    tools: mic ? [clickTool, targetTool] : [clickTool], extra_body: {
      auto_response: true, force_listen_count: realtime ? ROUND + Number(speak) : SILENT_SESSION_FRAMES,
      ...(realtime ? {unit_receipts: true} : {clock: 'input'}),
      ls_speak_threshold: speak ? .3 : 1,
      slot_protocol: true, sliding_window_mode: 'off', listening_budget: 64, speaking_budget: 48,
    },
  }
}

export class RealtimePlayer {
  constructor({endpoint, model, task, snapshot, onReady, onCall, onTarget, onError, onListening, playback, forecast = true}) {
    Object.assign(this, {endpoint, model, task, snapshot, onReady, onCall, onTarget, onError, onListening, playback})
    this.seen = new Set()
    this.audio = []
    this.seq = 0
    this.completed = 0
    this.clickableFrames = new Map()
    this.leadSeconds = forecast ? .5 : null
    this.voiceUntil = 0
    this.voiceFrame = 0
    if (playback) this.reply = new SpokenReply(playback, e => this.send(e), seq => seq + ROUND)
    this.closed = false
  }

  async connect(mic, meter) {
    try {
      const url = realtimeURL(this.endpoint, this.model)
      if (mic) {
        this.mic = new Microphone()
        await this.mic.open(data => {
          if (this.closed || this.paused || !this.ready) return
          this.capture(data)
        }, () => this.fail('麦克风已断开。'), meter)
      }
      if (this.closed) return
      const socket = this.socket = new WebSocket(url)
      this.timeout = setTimeout(() => this.fail('连接超时，请确认模型服务已就绪'), 18000)
      const session = sessionConfig(this.model, this.task, {mic, speak: !!this.playback, forecast: this.leadSeconds !== null})
      this.inputClock = session.extra_body.clock === 'input'
      socket.onopen = () => this.send({type: 'session.update', session})
      socket.onmessage = e => {
        if (socket !== this.socket) return
        try { this.receive(JSON.parse(e.data)) }
        catch (error) { this.fail('处理模型消息失败：' + error.message) }
      }
      socket.onerror = () => this.fail('无法连接模型。请启动服务并检查地址，或观看实机回放。')
      socket.onclose = () => this.fail('模型连接已断开，请检查服务后重试。')
    } catch (err) {
      this.fail(err.name === 'NotAllowedError' ? '麦克风权限被拒绝，可关闭语音后重试。' : err.message)
    }
  }

  capture(data) {
    if (hasVoice(data)) {
      this.reply?.interrupt(this.seq)
      this.invalidateClicks()
      if (!this.voiceUntil) this.onListening?.(true)
      this.voiceUntil = performance.now() + 4000
    }
    this.audio.push(data)
    if (this.audio.length > 12) this.audio.shift()
    this.checkPendingTarget()
  }

  invalidateClicks() {
    this.clickableFrames.clear()
  }

  changeTask(task) {
    if (this.closed) return
    this.reply?.interrupt(this.seq)
    this.discardPendingTarget()
    this.task = task
    this.voiceUntil = 0
    this.audio = []
    this.invalidateClicks()
  }

  send(data) {
    if (this.socket?.readyState === WebSocket.OPEN) this.socket.send(JSON.stringify(data))
  }

  checkPendingTarget() {
    if (!this.pendingTarget) return
    if (this.audio.some(hasVoice)) return this.discardPendingTarget()
    if (this.audio.length < 2) return
    const item = this.pendingTarget
    this.pendingTarget = null
    this.speaking = false
    this.answer(item, this.setVoiceTarget(item))
  }

  discardPendingTarget() {
    if (!this.pendingTarget) return
    this.send(toolResult(this.pendingTarget, {ok:false, error:'still_speaking'}))
    this.pendingTarget = null
  }

  observe() {
    if (this.closed || this.paused || (this.inputClock && this.completed < this.seq)) return
    if (this.inputClock && this.completed >= SILENT_SESSION_FRAMES) {
      this.disconnect()
      this.ready = false
      this.seq = this.completed = 0
      this.seen.clear()
      return this.connect(false)
    }
    if (this.socket.bufferedAmount > 1e6) { this.fail('模型连接拥堵，请检查网络后重试。'); return }
    this.checkPendingTarget()
    const blocks = this.audio.splice(0, 10)
    const pcm = blocks.length ? new Int16Array(16000) : null
    blocks.forEach((block, i) => pcm.set(block, (10 - blocks.length + i) * 1600))
    const voiced = blocks.some(hasVoice)
    if (voiced) {
      this.discardPendingTarget()
      this.voiceFrame = this.seq + 1
      this.voiceUntil = performance.now() + 4000
    } else if (this.voiceUntil && performance.now() >= this.voiceUntil) {
      this.voiceUntil = 0
      this.onListening?.(false)
    }
    if (!this.task && !this.voiceUntil && !this.warming) return
    this.speaking = this.voiceUntil > 0 && blocks.slice(-2).some(hasVoice)
    this.reply?.expire(this.seq)
    const goal = this.voiceUntil ? '确认口令' : this.task
    const hideBoard = this.speaking || (voiced && this.task)
    const captured = performance.now()
    const frame = hideBoard ? null : this.snapshot(goal, this.leadSeconds)
    this.seq++
    if (frame && this.task && !this.voiceUntil && !this.warming) this.clickableFrames.set(this.seq, captured)
    this.send(observation(this.seq, frame, pcm))
  }

  receive(e) {
    if (this.closed) return
    if (isSessionError(e)) return this.fail(e.error?.message || '模型会话出错')
    const connected = e.type === 'session.updated' && !this.ready && !this.warming
    if (connected && this.playback) {
      clearTimeout(this.timeout)
      this.warming = true
      this.timeout = setTimeout(() => this.fail('语音模型预热超时，请重试。'), 60000)
      this.observe()
      return
    }
    if (connected || (this.warming && e.type === 'input_audio_buffer.unit_done' && e.audio_end_us === 1000000)) {
      clearTimeout(this.timeout)
      this.warming = false
      this.ready = true
      this.onReady?.()
      this.onReady = null
      this.timer = setInterval(() => this.observe(), this.inputClock ? 1000 / VISION_FPS : 1000)
    }
    if (this.inputClock && e.type === 'input_audio_buffer.processed') {
      if (inputFailed(e)) return this.fail('模型未能处理这一帧，请重试')
      this.finishFrames(e.input_index)
    }
    if (!this.inputClock && e.type === 'input_audio_buffer.unit_done') this.finishFrames(e.audio_end_us / 1e6)
    this.reply?.receive(e, this.seq)
    const item = nextCall(e, this.seen)
    if (!item) return
    let result
    if (this.warming) result = {ok:false, error:'warming_up'}
    else if (this.paused) result = {ok:false, error:'paused'}
    else if (item.name === targetTool.name) {
      if (this.completed + 1 < this.voiceFrame) result = {ok:false, error:'stale_frame'}
      else if (this.speaking && this.voiceUntil && !this.pendingTarget) {
        this.pendingTarget = item
        return this.checkPendingTarget()
      } else result = this.setVoiceTarget(item)
    } else if (!this.task || this.voiceUntil) result = {ok:false, error:'awaiting_target', task:this.task}
    else {
      const point = parseClick(item)
      const index = this.completed + 1
      const captured = this.clickableFrames.get(index)
      if (!point) result = {ok:false, error:'invalid_call'}
      else if (captured === undefined) result = {ok:false, error:'stale_frame'}
      else {
        this.clickableFrames.delete(index)
        if (this.leadSeconds !== null) {
          const delay = (performance.now() - captured) / 1000
          this.leadSeconds = .7 * this.leadSeconds + .3 * Math.min(delay, 1.5)
        }
        result = this.onCall(point)
      }
    }
    this.answer(item, result)
  }

  answer(item, result) {
    this.send(toolResult(item, result))
    if (result.ok && item.name === targetTool.name) this.reply?.start(this.seq)
  }

  finishFrames(index) {
    if (!Number.isInteger(index) || index > this.seq) return
    while (this.completed < index) this.clickableFrames.delete(++this.completed)
  }

  setVoiceTarget(item) {
    if (!this.mic || performance.now() >= this.voiceUntil) return {ok:false, error:'no_voice_command'}
    if (this.speaking || this.audio.some(hasVoice)) return {ok:false, error:'still_speaking', message:'目标尚未更新。请听完后半句，看到“确认口令”后重新调用 set_target。'}
    let args
    try { args = JSON.parse(item.arguments) } catch { return {ok:false, error:'invalid_call'} }
    if (typeof args?.words !== 'string' || !args.words.trim() || typeof args.fruit !== 'string'
        || Object.keys(args).length !== 2) return {ok:false, error:'invalid_target'}
    const previous = targetFor(this.task)
    const rule = targetFor(args.fruit, previous)
    if (!rule) return {ok:false, error:'invalid_target'}
    const heard = targetFor(args.words, previous)
    if (!heard || heard.kinds.length !== rule.kinds.length || heard.kinds.some(i => !rule.kinds.includes(i)))
      return {ok:false, error:'conflicting_target', message:'口令与目标不一致，目标未更新。请重新核对最后一句语音，再调用 set_target。'}
    if (!this.onTarget(rule.label)) return {ok:false, error:'invalid_target'}
    this.changeTask(taskFor(rule.label))
    return {ok:true, target:rule.label}
  }

  pause(value) {
    this.paused = value
    this.invalidateClicks()
    this.voiceUntil = 0
    if (value) {
      this.discardPendingTarget()
      this.reply?.interrupt(this.seq)
    }
    this.audio = []
    this.mic?.pause(value)
  }

  fail(reason) {
    if (this.closed) return
    this.close()
    this.onError(reason)
  }

  disconnect() {
    clearTimeout(this.timeout)
    clearInterval(this.timer)
    if (!this.socket) return
    this.socket.onopen = this.socket.onmessage = this.socket.onerror = this.socket.onclose = null
    this.send({type: 'session.close'})
    this.socket.close()
    this.socket = null
  }

  close() {
    if (this.closed) return
    this.closed = true
    this.disconnect()
    this.playback?.clear()
    this.mic?.close()
    this.audio = []
  }
}
