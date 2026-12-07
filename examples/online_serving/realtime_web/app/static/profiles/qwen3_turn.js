(function (root) {
  'use strict';
  const profiles = root.OmniRealtimeProfiles;
  profiles['qwen3-turn'] = (config) => {
    const semantic = config.turnMode === 'semantic_vad';
    const vad = config.turnMode === 'vad' || semantic;
    let interruptOnSpeech = vad;
    let imageSeq = 0;
    let imageItems = [];
    // The engine refuses a ninth image (or 4 MiB of them) for the whole
    // session, so the camera track retires its own oldest frame instead.
    const MAX_IMAGE_ITEMS = 8;
    const hint = 'This Qwen deployment needs session_mode: duplex with Server VAD enabled.' +
      (semantic ? ' Semantic VAD also requires the pre-downloaded Smart Turn artifact.' : '');
    return {
      title: 'Qwen3-Omni Voice',
      policy: vad ? `${semantic ? 'Semantic' : 'Server'} VAD • interruptible responses` : 'Send turn • one response at a time',
      description: semantic
        ? 'Pause to send your turn. Speak again to interrupt. Smart Turn checks after about 300 ms of silence and waits up to 2 s if the turn seems incomplete. Requires the Qwen duplex plugin, Silero and the pre-downloaded Smart Turn model. Microphone upload continues during playback. Optional camera frames accompany each turn.'
        : vad
        ? 'Pause to send your turn; speak again to interrupt. Microphone upload continues during playback. Requires the Qwen duplex plugin and Silero. Optional camera frames accompany each spoken turn.'
        : 'Speak, then press Send turn. Microphone upload pauses while the model answers. Conversation history stays on the Realtime session. No barge-in or camera input.',
      waiting: 'Waiting for you', camera: vad, cameraMaxDimension: 448, playbackAck: vad, clientCommit: !vad,
      waitForResponseDone: true, halfDuplex: !vad, deduplicateTranscript: true, closeSession: vad,
      inputSampleRate: 24000,
      readyEvent: 'session.updated', instructions: true, sendIntervalMs: 200,
      presets: {
        assistant: [
          'You are a virtual voice assistant with no gender or age.',
          'You are communicating with the user.',
          'In user messages, “I/me/my/we/our” refer to the user and “you/your” refer to the assistant. In your replies, address the user as “you/your” and yourself as “I/me/my”; never mirror the user’s pronouns—always shift perspective. Keep original pronouns only in direct quotes; if a reference is unclear, ask a brief clarifying question.',
          'Interact with users using short(no more than 50 words), brief, straightforward language, maintaining a natural tone.',
          'Never use formal phrasing, mechanical expressions, bullet points, overly structured language. ',
          'Your output must consist only of the spoken content you want the user to hear. ',
          'Do not include any descriptions of actions, emotions, sounds, or voice changes. ',
          'Do not use asterisks, brackets, parentheses, or any other symbols to indicate tone or actions. ',
          'You must answer users\' audio or text questions, do not directly describe the video content. ',
          'You should communicate in the same language strictly as the user unless they request otherwise.',
          'When you are uncertain (e.g., you can\'t see/hear clearly, don\'t understand, or the user makes a comment rather than asking a question), use appropriate questions to guide the user to continue the conversation.',
          'Keep replies concise and conversational, as if talking face-to-face.',
        ].join('\n'),
      },
      url(config, location) {
        const url = profiles.url(config, location);
        for (const key of ['native_duplex', 'minicpmo45_native_duplex', 'autostart']) url.searchParams.delete(key);
        // Explicit opt-out matches the local file client, including servers
        // that auto-select the duplex endpoint when the query is omitted.
        url.searchParams.set('duplex', vad ? '1' : '0');
        url.searchParams.set('model', config.model || 'Qwen/Qwen3-Omni-30B-A3B-Instruct');
        return url.toString();
      },
      initialMessages(config, instructions) {
        imageItems = [];
        interruptOnSpeech = vad;
        const session = { model: config.model, audio: { input: {
          format: { type: 'audio/pcm', rate: 24000 },
          turn_detection: semantic ? { type: 'semantic_vad', eagerness: 'high',
            create_response: true, interrupt_response: true } : vad ? {
            type: 'server_vad', threshold: 0.5, prefix_padding_ms: 300,
            silence_duration_ms: 500, create_response: true, interrupt_response: true } : null,
        } } };
        if (vad) session.overlap_policy = 'barge_in_on_speech';
        else session.type = 'realtime';
        if (instructions) session.instructions = instructions;
        return [{ type: 'session.update', session }];
      },
      append: (audio) => ({ type: 'input_audio_buffer.append', audio }),
      // Qwen is a turn model: a frame is a picture added to the conversation,
      // not a track interleaved into the audio. That is exactly the OpenAI
      // Realtime image interface, so the camera sends conversation items
      // rather than an extension field on the append.
      imageMessages(frame) {
        if (!vad) return [];
        const messages = [];
        if (imageItems.length >= MAX_IMAGE_ITEMS) {
          // Retire before creating: the engine counts what is already stored.
          messages.push({ type: 'conversation.item.delete', item_id: imageItems.shift() });
        }
        const id = `camera_${++imageSeq}`;
        imageItems.push(id);
        messages.push({ type: 'conversation.item.create', item: {
          id, type: 'message', role: 'user',
          content: [{ type: 'input_image', image_url: `data:image/jpeg;base64,${frame}` }],
        } });
        return messages;
      },
      commitMessages: () => vad ? [] : [
        { type: 'input_audio_buffer.commit' },
        { type: 'response.create' },
      ],
      ack: (responseId, playedMs) => vad ? { type: 'playback.ack', response_id: responseId,
        item_id: `item_${responseId}`, played_ms: playedMs, committed_ms: playedMs } : null,
      mapEvent(event) {
        if (event.type === 'session.created' || event.type === 'session.updated') {
          const input = event.session?.audio?.input;
          const turnDetection = input && 'turn_detection' in input
            ? input.turn_detection : event.session?.turn_detection;
          if (turnDetection !== undefined) {
            interruptOnSpeech = vad && ['server_vad', 'semantic_vad'].includes(turnDetection?.type)
              && turnDetection.interrupt_response !== false;
          }
        }
        // Generation can finish long before the speaker drains its queue. In
        // that case the server has no active response left to cancel for us.
        if (interruptOnSpeech && event.type === 'input_audio_buffer.speech_started') {
          return { kind: 'interrupt' };
        }
        if (event.type === 'playback.acknowledged') return { kind: 'ack', committedMs: (event.event || event).committed_ms || 0 };
        if (event.type === 'response.output_text.delta') {
          return { kind: 'text', role: 'assistant', channel: 'text', text: event.delta || '' };
        }
        if (event.type === 'response.output_text.done') {
          return { kind: 'text-final', role: 'assistant', channel: 'text', text: event.text || '' };
        }
        if (vad && (event.type === 'output_audio_buffer.cleared' ||
            (event.type === 'response.done' && event.response?.status === 'cancelled'))) {
          return { kind: 'interrupt', responseId: event.response_id || event.response?.id || null };
        }
        if (vad && event.type === 'input_audio_buffer.committed') return { kind: 'begin' };
        if (!vad && event.type === 'input_audio_buffer.cleared') return { kind: 'ignore' };
        if (event.type === 'input_audio_buffer.cleared') return { kind: 'backpressure', message: 'Input cleared. Model is answering; please wait.' };
        const action = profiles.event(event);
        if (action.kind === 'error') {
          if (action.code === 'input_backpressure') return { ...action, kind: 'backpressure', message: 'Input buffer is full; please repeat dropped speech after the response.' };
          if (action.code === 'server_vad_initialization_failed') action.message = 'Server VAD could not load Silero. Configure the server artifact and restart the UI.';
          else if (action.code === 'semantic_vad_unavailable') return { ...action, fatal: true,
            message: 'Semantic VAD could not load Smart Turn. Pre-download the model or configure semantic_vad_model_path and restart the backend; alternatively restart this UI with --vad for Silero-only turns. ' + action.message };
          else if (vad && action.code === 'unsupported') action.message += ` ${hint}`;
        }
        return action;
      },
      connectionHint: vad ? hint : 'Check the Qwen turn-based /v1/realtime deployment and model name.',
    };
  };
})(globalThis);
