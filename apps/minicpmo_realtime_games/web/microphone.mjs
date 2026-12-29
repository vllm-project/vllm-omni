// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

export class Microphone {
  async open(onSamples, onEnded) {
    if (!navigator.mediaDevices?.getUserMedia) throw Error('请通过 localhost 或 HTTPS 使用麦克风');
    const context = this.context = new AudioContext({sampleRate: 16000});
    await context.resume();
    await context.audioWorklet.addModule(new URL('./mic.js', import.meta.url));
    if (this.closed) return;
    const stream = await navigator.mediaDevices.getUserMedia({audio: {
      channelCount: 1, echoCancellation: true, noiseSuppression: true,
    }});
    if (this.closed) {
      stream.getTracks().forEach(track => track.stop());
      return;
    }
    this.stream = stream;
    stream.getAudioTracks()[0].onended = onEnded;
    const node = this.node = new AudioWorkletNode(context, 'mono-pcm');
    node.port.onmessage = event => onSamples(event.data);
    context.createMediaStreamSource(stream).connect(node).connect(context.destination);
  }

  pause(paused) {
    this.stream?.getTracks().forEach(track => { track.enabled = !paused; });
  }

  close() {
    this.closed = true;
    if (this.node) {
      this.node.port.onmessage = null;
      this.node.disconnect();
    }
    this.stream?.getTracks().forEach(track => track.stop());
    this.context?.close();
  }
}
