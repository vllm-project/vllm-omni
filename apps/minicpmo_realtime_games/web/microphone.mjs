// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

function volume(samples) {
  return Math.sqrt(samples.reduce((sum, x) => sum + x * x, 0) / samples.length);
}

export function hasVoice(samples) {
  return volume(samples) > 180;
}

export class Microphone {
  async open(onSamples, onEnded, meter) {
    if (!navigator.mediaDevices?.getUserMedia) throw Error('请通过 localhost 或 HTTPS 使用麦克风');
    if (!window.AudioContext || !window.AudioWorkletNode) throw Error('浏览器不支持麦克风采集，请使用新版浏览器');
    const context = this.context = new AudioContext({sampleRate: 16000});
    await context.resume();
    if (this.closed) return;
    await context.audioWorklet.addModule(new URL('./mic.js', import.meta.url));
    if (this.closed) return;
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({audio: {
        channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true,
      }});
    } catch (error) {
      if (error.name === 'NotFoundError') throw Error('未找到麦克风，请连接设备后重试。');
      if (error.name === 'NotReadableError') throw Error('无法读取麦克风，请检查系统权限和设备占用。');
      throw error;
    }
    if (this.closed) {
      stream.getTracks().forEach(track => track.stop());
      return;
    }
    this.stream = stream;
    const track = stream.getAudioTracks()[0];
    track.onended = onEnded;
    if (meter) {
      this.meter = meter;
      track.onmute = track.onunmute = () => {
        meter.value = 0;
        meter.toggleAttribute('data-muted', track.muted);
      }
      track.onmute();
    }
    const node = this.node = new AudioWorkletNode(context, 'mono-pcm');
    node.port.onmessage = event => {
      if (meter) meter.value = Math.min(1, Math.sqrt(volume(event.data) / 6000));
      onSamples(event.data);
    };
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
    if (this.meter) {
      this.meter.value = 0;
      this.meter.removeAttribute('data-muted');
    }
    this.stream?.getTracks().forEach(track => {
      track.onended = track.onmute = track.onunmute = null;
      track.stop();
    });
    this.context?.close();
  }
}
