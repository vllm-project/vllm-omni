// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
class MonoPCM extends AudioWorkletProcessor {
  block = new Int16Array(1600)
  index = 0
  process(inputs) {
    for (const value of inputs[0]?.[0] || []) {
      this.block[this.index++] = Math.max(-32768, Math.min(32767, value * 32768))
      if (this.index === this.block.length) {
        this.port.postMessage(this.block)
        this.index = 0
      }
    }
    return true
  }
}
registerProcessor('mono-pcm', MonoPCM)
