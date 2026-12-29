// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import {nextCall, observation, realtimeURL, toolResult} from '../duplex.mjs'
import {Microphone} from '../microphone.mjs'
import {ROUND} from './engine.mjs'
import {fruitNames, colorNames, taskFor, targetFor} from './targets.mjs'

const VISION_FPS = 3
const SILENT_SESSION_FRAMES = 64
const silence = new Int16Array(16000)

const tool = {
  type: 'function', name: 'slice_fruit',
  description: '切中当前画面里符合目标的水果。给出果实中心在整张图中的归一化坐标，左上角为(0,0)，右下角为(100,100)。',
  parameters: {
    type: 'object', properties: {
      x: {type:'integer', minimum:0, maximum:100, description:'从左到右的横坐标，0 到 100'},
      y: {type:'integer', minimum:0, maximum:100, description:'从上到下的纵坐标，0 到 100'},
    },
    required: ['x','y'],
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
  return {
    model, modalities: speak ? ['text','audio'] : ['text'], temperature: 0,
    instructions: '你正在实时玩切水果。'
      + (mic ? '用户的语音优先。画面提示“听口令”时只听不操作。出现“确认口令”时，忽略画面和之前的目标，调用 set_target，'
        + '先逐字转写最新口令，再提取用户说的颜色和种类。不要把颜色换成水果名。每张图只瞄准一颗最清晰的完整目标，先确认它位于哪一行哪一列，再出刀一次。'
        : '当前任务：' + (task || '等待指定水果或颜色') + '。')
      + '每帧以画面顶部最新的“只切”指令为准。颜色只看完整果实的外皮，忽略叶片。匹配任一指定目标且未被排除时，立刻调用 slice_fruit 瞄准它的中心出刀。'
      + '以整张图的左上角为原点，宽和高都归一化到100，x向右、y向下。画面固定分为5行5列，每格宽高各20。'
      + '正中是(50,50)，左上格中心是(10,10)，右下格中心是(90,90)。按当前画面的网格估算果实中心，不要预测移动，也不要重复旧坐标。'
      + '切完立刻看下一帧，连续出刀，不用等待确认。其他水果和炸弹都跳过，没有目标就等待。'
      + (speak ? '全程静默操作。仅当用户开口换目标时，简短回答“好，只切某某”。听到新指令要优先执行。禁止解说游戏。' : '只调用工具，不要说话。'),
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
    if (!args || Object.keys(args).length !== 2) return null
    return [args.x, args.y].every(n => Number.isInteger(n) && n >= 0 && n <= 100) ? args : null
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
    this.boards = new Map()
    this.voiceUntil = 0
    this.closed = false
  }

  async connect(mic) {
    try {
      const url = realtimeURL(this.endpoint, this.model)
      if (mic) {
        this.mic = new Microphone()
        await this.mic.open(data => {
          if (this.closed || this.paused || !this.ready) return
          this.audio.push(data)
          if (this.audio.length > 12) this.audio.shift()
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

  changeTask(task) {
    if (this.closed) return
    this.task = task
    this.voiceUntil = 0
    this.audio = []
    this.boards.clear()
  }

  send(data) {
    if (this.socket?.readyState === WebSocket.OPEN) this.socket.send(JSON.stringify(data))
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
    const pcm = this.audio.length ? new Int16Array(16000) : silence
    const count = Math.min(10, this.audio.length)
    for (let i = 0; i < count; i++) pcm.set(this.audio.shift(), (10 - count + i) * 1600)
    if (count && hasVoice(pcm)) {
      if (!this.voiceUntil) this.onListening?.(true)
      this.boards.clear()
      this.voiceUntil = performance.now() + 4000
    } else if (this.voiceUntil && performance.now() >= this.voiceUntil) {
      this.voiceUntil = 0
      this.onListening?.(false)
    }
    this.speaking = this.voiceUntil > 0 && hasVoice(pcm.subarray(-3200))
    if (this.replyUntil && (this.speaking || this.seq >= this.replyUntil)) {
      this.replyUntil = 0
      this.send({type:'session.update',session:{extra_body:{force_listen_count:this.seq + ROUND}}})
    }
    const goal = this.voiceUntil ? (this.speaking ? '听口令' : '确认口令') : this.task
    const {image, board} = this.snapshot(goal)
    this.seq++
    if (this.task && !this.voiceUntil && !this.warming) this.boards.set(this.seq, board)
    this.send(observation(this.seq, image, count ? pcm : null))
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
    if (!this.paused && e.type === 'response.output_audio.delta' && e.delta) {
      this.replyId = e.response_id
      this.playback?.push(e, ack => this.send(ack))
    }
    if (this.replyUntil && e.type === 'response.output_audio.done' && e.response_id === this.replyId)
      this.replyUntil = this.seq
    const item = nextCall(e, this.seen)
    if (!item) return
    let result
    if (this.warming) result = {ok:false, error:'warming_up'}
    else if (this.paused) result = {ok:false, error:'paused'}
    else if (item.name === targetTool.name) result = this.setVoiceTarget(item)
    else if (!this.task || this.voiceUntil) result = {ok:false, error:'awaiting_target', task:this.task}
    else {
      const point = parseCall(item)
      const board = this.boards.get(this.completed + 1)
      if (!point) result = {ok:false, error:'invalid_call'}
      else if (!board) result = {ok:false, error:'stale_frame'}
      else result = this.onCall(point, board)
    }
    this.send(toolResult(item, result))
    if (result.ok && item.name === targetTool.name && this.playback) {
      this.replyId = null
      this.replyUntil = this.seq + 3
      this.send({type:'session.update',session:{extra_body:{force_listen_count:0}}})
    }
  }

  finishFrames(index) {
    if (!Number.isInteger(index) || index > this.seq) return
    while (this.completed < index) this.boards.delete(++this.completed)
  }

  setVoiceTarget(item) {
    if (!this.mic || performance.now() >= this.voiceUntil) return {ok:false, error:'no_voice_command'}
    if (this.speaking) return {ok:false, error:'still_speaking', message:'目标尚未更新。请听完后半句，看到“确认口令”后重新调用 set_target。'}
    let args
    try { args = JSON.parse(item.arguments) } catch { return {ok:false, error:'invalid_call'} }
    if (typeof args?.words !== 'string' || !args.words.trim() || typeof args.fruit !== 'string'
        || Object.keys(args).length !== 2) return {ok:false, error:'invalid_target'}
    const previous = targetFor(this.task)
    const rule = targetFor(args.fruit, previous)
    if (!rule) return {ok:false, error:'invalid_target'}
    const heard = targetFor(args.words, previous)
    if (heard && (heard.kinds.length !== rule.kinds.length || heard.kinds.some(i => !rule.kinds.includes(i))))
      return {ok:false, error:'conflicting_target'}
    if (!this.onTarget(rule.label)) return {ok:false, error:'invalid_target'}
    this.changeTask(taskFor(rule.label))
    return {ok:true, target:rule.label}
  }

  pause(value) {
    this.paused = value
    this.boards.clear()
    this.voiceUntil = 0
    if (value) this.playback?.clear()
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
