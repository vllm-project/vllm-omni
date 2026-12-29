// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import {nextCall, observation, realtimeURL, toolResult} from '../duplex.mjs'
import {Microphone} from '../microphone.mjs'
import {ROUND} from './engine.mjs'
import {fruitNames, colorNames, taskFor, targetFor} from './targets.mjs'

const VISION_FPS = 3
const SILENT_SESSION_FRAMES = 64
const REPLY_IDLE_FRAMES = 3
const silence = new Int16Array(16000)

const tool = {
  type: 'function', name: 'slice_fruit',
  description: '按最新目标核对水果种类或果皮颜色，读取匹配水果中央的编号。没有目标时不调用。',
  parameters: {
    type: 'object', properties: { id: { type: 'integer', minimum: 1, maximum: 99, description: '水果中央显示的数字编号' } },
    required: ['id'],
  },
}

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

export function sessionConfig(model, task, mic = false, speak = false) {
  const realtime = mic || speak
  const voice = task
    ? '语音优先。画面“确认口令”表示用户已说完，调用 set_target。只转写刚听到的中文口令，不要抄画面文字。保留用户说的水果和颜色，忽略之前的任务。'
    : '用户会用中文指定目标。听到语音立即停止切水果。只根据刚听到的这句话调用 set_target，逐字转写，保留原话中的水果名或颜色，忽略之前的任务。'
  return {
    model, modalities: speak ? ['text','audio'] : ['text'], temperature: 0,
    instructions: '你正在实时玩切水果。'
      + (mic ? voice : '当前任务：' + (task || '等待指定水果或颜色') + '。')
      + '每帧以画面顶部最新的“只切”指令为准。颜色只看完整果实的外皮，忽略叶片。匹配任一指定目标且未被排除时，立刻读取它中心的数字，调用 slice_fruit 出刀。'
      + '切完立刻看下一帧，连续出刀，不用等待确认。其他水果和炸弹都跳过，没有目标就等待。'
      + (speak ? '每次 set_target 成功后，只说一次“好，只切”加上新目标，随后静默操作。禁止解说游戏。' : '只调用工具，不要说话。'),
    input_audio_format: 'pcm16', sample_rate_hz: 16000, turn_detection: null,
    overlap_policy: 'listen_only', playback_commit_policy: 'ack_only',
    audio: {input: {sample_rate_hz: 16000}},
    tools: mic ? [tool, targetTool] : [tool], extra_body: {
      auto_response: true, force_listen_count: realtime ? ROUND + Number(speak) : SILENT_SESSION_FRAMES,
      ...(realtime ? {unit_receipts: true} : {clock: 'input'}),
      ls_speak_threshold: speak ? .3 : 1,
      slot_protocol: true, sliding_window_mode: 'off', listening_budget: 64, speaking_budget: 48,
    },
  }
}

export function parseCall(item) {
  if (item.name !== tool.name) return null
  try {
    const args = JSON.parse(item.arguments)
    if (!args || Object.keys(args).length !== 1 || !Number.isSafeInteger(args.id)) return null
    return args.id >= 1 && args.id <= 99 ? args.id : null
  } catch { return null }
}

function hasVoice(pcm) {
  return pcm.reduce((sum, sample) => sum + sample * sample, 0) / pcm.length > 180 ** 2
}

export class VoicePlayback {
  constructor(context) {
    this.context = context
    this.next = 0
    this.sources = new Set()
    this.duration = new Map()
  }

  push(event, acknowledge) {
    const {response_id, item_id, sample_rate_hz: rate = 24000} = event
    const bytes = Uint8Array.from(atob(event.delta), c => c.charCodeAt(0))
    if (!bytes.length || bytes.length % 2 || (event.format && event.format !== 'pcm16')) return
    const samples = new DataView(bytes.buffer)
    const buffer = this.context.createBuffer(1, bytes.length/2, rate)
    const output = buffer.getChannelData(0)
    for (let i = 0; i < output.length; i++) output[i] = samples.getInt16(i*2,true) / 32768
    const source = this.context.createBufferSource()
    source.buffer = buffer
    source.connect(this.context.destination)
    const start = Math.max(this.next, this.context.currentTime)
    this.next = start + buffer.duration
    const total = (this.duration.get(response_id) || 0) + buffer.duration
    this.duration.set(response_id, total)
    const played_ms = Math.round(total * 1000)
    this.sources.add(source)
    source.onended = () => {
      if (!this.sources.delete(source)) return
      source.disconnect()
      acknowledge({type:'playback.ack', response_id, item_id, played_ms, committed_ms:played_ms})
    }
    source.start(start)
  }

  clear() {
    for (const source of this.sources) {
      source.onended = null
      source.stop()
      source.disconnect()
    }
    this.sources.clear()
    this.duration.clear()
    this.next = 0
  }
}

export class RealtimePlayer {
  constructor({endpoint, model, task, snapshot, onReady, onCall, onTarget, onError, onListening, playback}) {
    Object.assign(this, {endpoint, model, task, snapshot, onReady, onCall, onTarget, onError, onListening, playback})
    this.seen = new Set()
    this.audio = []
    this.seq = 0
    this.completed = 0
    this.frameIds = new Map()
    this.voiceUntil = 0
    this.voiceFrame = 0
    this.finishedReplies = new Set()
    this.closed = false
  }

  async connect(mic) {
    try {
      const url = realtimeURL(this.endpoint, this.model)
      if (mic) {
        this.mic = new Microphone()
        await this.mic.open(data => {
          if (this.closed || this.paused || !this.ready) return
          this.capture(data)
        }, () => this.fail('麦克风已断开。'))
      }
      if (this.closed) return
      const socket = this.socket = new WebSocket(url)
      this.timeout = setTimeout(() => this.fail('连接超时，请确认模型服务已就绪'), 18000)
      const session = sessionConfig(this.model, this.task, mic, !!this.playback)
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
    if (hasVoice(data)) this.interruptReply()
    this.audio.push(data)
    if (this.audio.length > 12) this.audio.shift()
    this.checkPendingTarget()
  }

  changeTask(task) {
    if (this.closed) return
    this.interruptReply()
    this.discardPendingTarget()
    this.task = task
    this.voiceUntil = 0
    this.audio = []
    this.frameIds.clear()
  }

  send(data) {
    if (this.socket?.readyState === WebSocket.OPEN) this.socket.send(JSON.stringify(data))
  }

  endReply() {
    if (!this.replyUntil) return
    if (this.replyId) this.finishedReplies.add(this.replyId)
    this.replyId = null
    this.replyUntil = 0
    this.send({type:'session.update', session:{extra_body:{
      force_listen_count:this.seq + ROUND, ls_speak_threshold:.3,
    }}})
  }

  interruptReply() {
    this.playback?.clear()
    if (!this.replyUntil) return
    this.send({type:'output_audio_buffer.clear'})
    this.endReply()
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
    const pcm = this.audio.length ? new Int16Array(16000) : silence
    const count = Math.min(10, this.audio.length)
    for (let i = 0; i < count; i++) pcm.set(this.audio.shift(), (10 - count + i) * 1600)
    const voiced = count && hasVoice(pcm)
    if (voiced) {
      this.interruptReply()
      this.discardPendingTarget()
      if (!this.voiceUntil) this.onListening?.(true)
      this.frameIds.clear()
      this.voiceFrame = this.seq + 1
      this.voiceUntil = performance.now() + 4000
    } else if (this.voiceUntil && performance.now() >= this.voiceUntil) {
      this.voiceUntil = 0
      this.onListening?.(false)
    }
    this.speaking = this.voiceUntil > 0 && hasVoice(pcm.subarray(-3200))
    if (this.replyUntil && this.seq >= this.replyUntil) this.endReply()
    const goal = this.voiceUntil ? '确认口令' : this.task
    const hideBoard = this.speaking || (voiced && this.task)
    const frame = hideBoard ? null : this.snapshot(goal)
    this.seq++
    if (this.task && !this.voiceUntil && !this.warming) this.frameIds.set(this.seq, frame.ids)
    this.send(observation(this.seq, frame?.image, count ? pcm : null))
  }

  receive(e) {
    if (this.closed) return
    if (e.type === 'error') return this.fail(e.error?.message || '模型会话出错')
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
    if (this.inputClock && e.type === 'input_audio_buffer.processed') this.finishFrames(e.input_index)
    if (!this.inputClock && e.type === 'input_audio_buffer.unit_done') this.finishFrames(e.audio_end_us / 1e6)
    if (e.type === 'response.output_audio.delta' && e.delta) {
      if (!this.replyUntil || this.finishedReplies.has(e.response_id) ||
          (this.replyId && this.replyId !== e.response_id)) return
      this.replyId = e.response_id
      this.replyUntil = this.seq + REPLY_IDLE_FRAMES
      this.playback.push(e, ack => this.send(ack))
    }
    if (e.type === 'response.output_audio.done' && this.replyId && e.response_id === this.replyId)
      this.endReply()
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
      const id = parseCall(item)
      const ids = this.frameIds.get(this.completed + 1)
      if (id === null) result = {ok:false, error:'invalid_call'}
      else if (!ids) result = {ok:false, error:'stale_frame'}
      else if (!ids.has(id)) result = {ok:false, error:'not_visible', id}
      else result = this.onCall(id)
    }
    this.answer(item, result)
  }

  answer(item, result) {
    this.send(toolResult(item, result))
    if (result.ok && item.name === targetTool.name && this.playback) {
      this.replyUntil = this.seq + REPLY_IDLE_FRAMES
      this.send({type:'session.update',session:{extra_body:{force_listen_count:0, ls_speak_threshold:0}}})
    }
  }

  finishFrames(index) {
    if (!Number.isInteger(index) || index > this.seq) return
    while (this.completed < index) this.frameIds.delete(++this.completed)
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
      return {ok:false, error:'conflicting_target'}
    if (!this.onTarget(rule.label)) return {ok:false, error:'invalid_target'}
    this.changeTask(taskFor(rule.label))
    return {ok:true, target:rule.label}
  }

  pause(value) {
    this.paused = value
    this.frameIds.clear()
    this.voiceUntil = 0
    if (value) {
      this.discardPendingTarget()
      this.interruptReply()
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
