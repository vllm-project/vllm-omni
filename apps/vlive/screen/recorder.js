// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

class Microphone extends AudioWorkletProcessor {
  block = new Int16Array(sampleRate / 5);
  position = 0;
  energy = 0;

  constructor(options) {
    super();
    this.detect = options.processorOptions.detect;
  }

  speechEnergy = 0;
  speechSamples = 0;
  loud = 0;
  quiet = 0;

  detectOnset(value) {
    this.speechEnergy += value * value;
    if (++this.speechSamples !== 512) return;
    if (this.speechEnergy > 512 * 0.022 ** 2) {
      this.quiet = 0;
      if (++this.loud === 3) this.port.postMessage({ onset: true });
    } else if (++this.quiet >= 3) {
      this.loud = 0;
    }
    this.speechEnergy = 0;
    this.speechSamples = 0;
  }

  process(inputs) {
    const input = inputs[0][0];
    if (!input) return true;
    for (const value of input) {
      this.block[this.position++] = Math.max(-32768, Math.min(32767, Math.round(value * 32768)));
      this.energy += value * value;
      if (this.detect) this.detectOnset(value);
      if (this.position === this.block.length) {
        this.port.postMessage({ pcm: this.block, rms: Math.sqrt(this.energy / this.position) });
        this.energy = 0;
        this.position = 0;
      }
    }
    return true;
  }
}
registerProcessor('vlive-microphone', Microphone);
