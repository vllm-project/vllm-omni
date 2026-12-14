// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
(function (root) {
  'use strict';

  const rate = 8000;
  const taps = 65;
  const alaw = 'g711_alaw';
  const ulaw = 'g711_ulaw';

  function codecOf(format) {
    const value = String(format || '').toLowerCase().replace(/^audio\//, '');
    if (value === alaw || value === 'pcma' || value === 'alaw') return alaw;
    if (value === ulaw || value === 'pcmu' || value === 'ulaw') return ulaw;
    return null;
  }

  function encodeSample(sample, codec) {
    if (codec === alaw) {
      const scaled = sample >> 3;
      const magnitude = scaled < 0 ? -scaled - 1 : scaled;
      const segment = Math.max(0, 27 - Math.clz32(magnitude));
      const mantissa = (magnitude >> Math.max(1, segment)) & 15;
      return ((segment << 4) | mantissa) ^ (scaled < 0 ? 0x55 : 0xd5);
    }
    const scaled = sample >> 2;
    const magnitude = Math.min(Math.abs(scaled), 8159) + 33;
    const segment = Math.max(0, 26 - Math.clz32(magnitude));
    const mantissa = (magnitude >> (segment + 1)) & 15;
    return Math.min((segment << 4) | mantissa, 127) ^ (scaled < 0 ? 0x7f : 0xff);
  }

  function decode(bytes, codec) {
    return Int16Array.from(bytes, (code) => {
      if (codec === alaw) {
        const linear = code ^ 0x55;
        const exponent = (linear >> 4) & 7;
        const fraction = (linear & 15) << 4;
        const magnitude = exponent === 0 ? fraction + 8 : (fraction + 264) << (exponent - 1);
        return linear & 0x80 ? magnitude : -magnitude;
      }
      const linear = (~code) & 255;
      const exponent = (linear >> 4) & 7;
      const magnitude = ((((linear & 15) << 3) + 132) << exponent) - 132;
      return linear & 0x80 ? -magnitude : magnitude;
    });
  }

  class CaptureResampler {
    constructor(sourceRate) {
      if (!Number.isFinite(sourceRate) || sourceRate < rate) {
        throw new Error('Microphone sample rate must be at least 8 kHz');
      }
      this.sourceRate = sourceRate;
      this.history = new Int16Array(taps);
      const cutoff = 3400 / sourceRate;
      this.kernel = Float64Array.from({ length: taps }, (_, index) => {
        const offset = index - (taps - 1) / 2;
        const sinc = offset === 0 ? 2 * cutoff : Math.sin(2 * Math.PI * cutoff * offset) / (Math.PI * offset);
        return sinc * (0.54 - 0.46 * Math.cos(2 * Math.PI * index / (taps - 1)));
      });
      const sum = this.kernel.reduce((total, value) => total + value, 0);
      this.kernel = this.kernel.map((value) => value / sum);
      this.reset();
    }

    reset() {
      this.history.fill(0);
      this.offset = 0;
      this.phase = 0;
      this.previous = 0;
    }

    process(samples) {
      if (this.sourceRate === rate) return samples;
      const result = new Int16Array(Math.floor((this.phase + samples.length * rate) / this.sourceRate));
      let written = 0;
      for (const sample of samples) {
        this.history[this.offset] = sample;
        this.phase += rate;
        if (this.phase >= this.sourceRate || this.phase + rate >= this.sourceRate) {
          let filtered = 0;
          let index = this.offset;
          for (const coefficient of this.kernel) {
            filtered += coefficient * this.history[index];
            index = (index + taps - 1) % taps;
          }
          if (this.phase >= this.sourceRate) {
            const fraction = (this.phase - this.sourceRate) / rate;
            const value = filtered * (1 - fraction) + this.previous * fraction;
            result[written++] = Math.max(-32768, Math.min(32767, Math.round(value)));
            this.phase -= this.sourceRate;
          }
          this.previous = filtered;
        }
        this.offset = (this.offset + 1) % taps;
      }
      return result;
    }
  }

  root.OmniTelephoneAudio = {
    rate, codecOf, CaptureResampler,
    encode: (pcm, codec) => Uint8Array.from(pcm, (sample) => encodeSample(sample, codec)),
    decode,
  };
})(globalThis);
