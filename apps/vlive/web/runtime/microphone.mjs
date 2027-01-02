// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { SAMPLE_RATE } from '../lib/protocol.mjs';
import { speakerGate } from './speaker_gate.mjs';

// What the browser calls it when there is no microphone to be had, and what to do then.
export const NO_MICROPHONE = {
  NotAllowedError:
    'The microphone is not allowed. Allow the microphone in the settings of this website, at the left of its address, and press Start again.',
  NotFoundError: 'No microphone was found. Connect one and press Start again.',
};

// The user's microphone. `onSound` gets its sound 32 ms at a time. (microphone.mjs is the page on which the extension asks
// for it.)
export class Microphone {
  #media = null;
  #audio = null;
  #closed = false;

  constructor({ inSidePanel, onSound, onLost }) {
    Object.assign(this, { inSidePanel, onSound, onLost });
  }

  // Throws if this page can't have one at all.
  async check() {
    if (!navigator.mediaDevices) throw new Error('the microphone needs https or localhost.');
    if (this.inSidePanel) await this.#allowInTab();
  }

  // The side panel of an extension can't ask for the microphone itself.
  async #allowInTab() {
    const { state } = await navigator.permissions.query({ name: 'microphone' });
    if (state === 'granted') return;
    await chrome.tabs.create({ url: 'microphone.html' });
    throw new Error('allow the microphone in the new tab, then come back and press Start again.');
  }

  async open() {
    this.#media = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    if (this.#closed) return this.close();
    this.#media.getAudioTracks()[0].onended = this.onLost;
    this.#audio = new AudioContext({ sampleRate: SAMPLE_RATE });
    await this.#audio.audioWorklet.addModule('mic_worklet.mjs');
    if (this.#closed) return;
    const capture = new AudioWorkletNode(this.#audio, 'mic-capture');
    capture.port.onmessage = ({ data }) => this.onSound(speakerGate.processFrame(data));
    this.#audio.createMediaStreamSource(this.#media).connect(capture).connect(this.#audio.destination);
  }

  close() {
    this.#closed = true;
    for (const track of this.#media?.getTracks() ?? []) track.stop();
    if (this.#audio?.state !== 'closed') this.#audio?.close();
  }
}
