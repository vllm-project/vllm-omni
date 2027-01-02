// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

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

export class SpokenReply {
  constructor(playback, send, listenCount) {
    this.playback = playback
    this.send = send
    this.listenCount = listenCount
    this.finished = new Set()
    this.active = false
  }

  start(seq) {
    this.active = true
    this.limit = seq + 8
    this.until = seq + 3
    this.send({type:'session.update', session:{extra_body:{force_listen_count:0, ls_speak_threshold:0}}})
  }

  receive(event, seq) {
    if (!this.active || this.finished.has(event.response_id)) return
    if (this.id && this.id !== event.response_id) return
    if (event.type === 'response.output_audio.delta' && event.delta) {
      this.id = event.response_id
      this.until = Math.min(this.limit, seq + 3)
      this.playback.push(event, this.send)
    }
    if (event.type === 'response.output_audio.done' && this.id) this.end(seq)
  }

  expire(seq) {
    if (this.active && seq >= this.until) this.end(seq)
  }

  end(seq) {
    if (this.id) this.finished.add(this.id)
    this.id = null
    this.active = false
    this.send({type:'session.update', session:{extra_body:{
      force_listen_count:this.listenCount(seq), ls_speak_threshold:.3,
    }}})
  }

  interrupt(seq) {
    this.playback.clear()
    if (!this.active) return
    this.send({type:'output_audio_buffer.clear'})
    this.end(seq)
  }
}
