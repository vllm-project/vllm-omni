(function (root) {
  'use strict';
  const profiles = root.OmniRealtimeProfiles;
  profiles['fish-realtime'] = () => ({
    title: 'Fish Realtime1-Mini Voice',
    eyebrow: 'Decoupled Control-Plane Full-Duplex (ATD || Thinker -> TTS)',
    policy: 'Neural ATD turn control • eager draft • interruptible',
    description:
      'Speak naturally in Chinese or English. Fish ATD detects turn ends, backchannels, '
      + 'and interruptions every 320 ms while Thinker and TTS stream full-duplex audio.',
    waiting: 'Listening (ATD)',
    camera: false,
    playbackAck: true,
    clientCommit: false,
    halfDuplex: false,
    deduplicateTranscript: true,
    closeSession: true,
    reconnectEachTurn: false,
    inputSampleRate: 16000,
    readyEvent: 'session.updated',
    instructions: true,
    sendIntervalMs: 320,
    presets: {
      chinese_voice_chat:
        '你是一个自然、聪明、反应灵敏的全双工语音助手。请用简洁自然的口语直接回答用户，'
        + '避免长篇大论和 Markdown 符号，适合直接朗读。',
      english_voice_chat:
        'You are a natural, responsive full-duplex voice assistant. Reply concisely in '
        + 'conversational spoken language without markdown formatting.',
    },
    url(config, location) {
      const url = profiles.url(config, location);
      url.searchParams.set('duplex', '1');
      url.searchParams.set('model', config.model || 'fishaudio/realtime1-mini-thinker');
      return url.toString();
    },
    initialMessages(config, instructions) {
      const session = {
        modalities: ['audio', 'text'],
        overlap_policy: 'barge_in_on_speech',
        audio: {
          input: { format: { type: 'audio/pcm', rate: 16000 } },
          output: { format: { type: 'audio/pcm', rate: 24000 } },
        },
        extra_body: { auto_response: true },
      };
      if (instructions) session.instructions = instructions;
      return [{ type: 'session.update', session }];
    },
    append(audio) {
      return {
        type: 'input_audio_buffer.append',
        audio,
        format: 'pcm16',
        sample_rate_hz: 16000,
      };
    },
    commitMessages: () => [],
    ack(responseId, playedMs) {
      return {
        type: 'playback.ack',
        response_id: responseId,
        item_id: `item_${responseId}`,
        played_ms: playedMs,
        committed_ms: playedMs,
      };
    },
    mapEvent(event) {
      if (event.type === 'output_audio_buffer.cleared'
          || event.type === 'input_audio_buffer.speech_started'
          || (event.type === 'response.done' && event.response?.status === 'cancelled')) {
        return { kind: 'interrupt', responseId: event.response_id || event.response?.id || null };
      }
      if (event.type === 'playback.acknowledged') {
        return { kind: 'ack', committedMs: (event.event || event).committed_ms || 0 };
      }
      if (event.type === 'response.output_text.delta') {
        return { kind: 'text', role: 'assistant', channel: 'text', text: event.delta || '' };
      }
      if (event.type === 'response.output_text.done') {
        return { kind: 'text-final', role: 'assistant', channel: 'text', text: event.text || '' };
      }
      if (event.type === 'turn_controller.event') {
        return { kind: 'ignore' };
      }
      return profiles.event(event);
    },
    connectionHint: 'Check that the Fish Realtime1-Mini duplex server is running and reachable.',
  });
})(globalThis);
