// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import {hasVoice} from '../microphone.mjs';

export class Utterance {
  constructor(onStart, onUnit) {
    this.onStart = onStart;
    this.onUnit = onUnit;
    this.reset();
  }

  reset() {
    this.audio = [];
    this.quiet = 0;
    this.active = false;
    this.block = new Int16Array(1600);
    this.offset = 0;
  }

  push(samples) {
    while (samples.length) {
      const take = Math.min(samples.length, this.block.length - this.offset);
      this.block.set(samples.subarray(0, take), this.offset);
      samples = samples.subarray(take);
      this.offset += take;
      if (this.offset !== this.block.length) continue;
      const chunk = this.block;
      this.block = new Int16Array(1600);
      this.offset = 0;
      const loud = hasVoice(chunk);
      if (!this.active && loud) {
        this.active = true;
        this.onStart();
      }
      this.audio.push(chunk);
      if (!this.active) {
        if (this.audio.length > 2) this.audio.shift();
        continue;
      }
      this.quiet = loud ? 0 : this.quiet + 1;
      const final = this.quiet >= 3;
      if (this.audio.length === 10 || final) {
        const pcm = new Int16Array(16000);
        this.audio.forEach((frame, index) => pcm.set(frame, index * 1600));
        const trailingSilence = final && this.quiet >= this.audio.length;
        this.audio = [];
        if (final) this.active = false;
        this.onUnit(pcm, final, trailingSilence);
      }
    }
  }
}
