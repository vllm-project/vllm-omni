// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

class Microphone extends AudioWorkletProcessor {
  constructor() {
    super();
    this.packet = new DataView(new ArrayBuffer(48000));
    this.offset = 0;
    this.peak = 0;
  }

  process(inputs) {
    const samples = inputs[0][0];
    if (!samples) return true;
    for (const value of samples) {
      this.peak = Math.max(this.peak, Math.abs(value));
      const sample = Math.max(-32768, Math.min(32767, Math.round(value * 32768)));
      this.packet.setInt16(this.offset, sample, true);
      this.offset += 2;
      if (this.offset % 4800 === 0) {
        this.port.postMessage(this.peak);
        this.peak = 0;
      }
      if (this.offset === this.packet.byteLength) {
        const buffer = this.packet.buffer;
        this.port.postMessage(buffer, [buffer]);
        this.packet = new DataView(new ArrayBuffer(48000));
        this.offset = 0;
      }
    }
    return true;
  }
}

registerProcessor("microphone", Microphone);
