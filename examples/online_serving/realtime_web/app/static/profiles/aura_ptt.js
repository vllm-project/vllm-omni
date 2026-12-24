(function (root) {
  'use strict';
  const profiles = root.OmniRealtimeProfiles;

  function assistantItemText(item) {
    if (!item || item.role !== 'assistant' || !Array.isArray(item.content)) return '';
    const parts = [];
    for (const part of item.content) {
      if (!part) continue;
      if (typeof part.transcript === 'string' && part.transcript.trim()) parts.push(part.transcript.trim());
      else if (typeof part.text === 'string' && part.text.trim()) parts.push(part.text.trim());
    }
    return parts.join('');
  }

  profiles['aura-ptt'] = (config = {}) => {
    const semantic = config.turnMode === 'semantic_vad';
    const vad = config.turnMode === 'vad' || semantic;
    const hint = 'Check the AURA duplex serve (run_duplex_smoke_serve.sh) and --ws-backend port.';
    const vadHint = hint + ' --vad needs Silero ONNX in the backend cache or at duplex_session.server_vad_model_path.';
    const semanticHint = hint + ' --semantic-vad also needs Smart Turn ONNX in the backend cache or at duplex_session.semantic_vad_model_path.';
    return {
    title: 'AURA Realtime',
    eyebrow: semantic ? 'Semantic VAD duplex' : vad ? 'Server VAD duplex' : 'Push-to-talk duplex',
    policy: semantic ? 'Speak and pause • semantic commit' : vad ? 'Speak and pause • server commits' : 'Hold to talk • release to commit',
    description: semantic
      ? 'Pause to send your turn; speak again to interrupt. Complete turns wait about 1.2 s before the semantic check; incomplete turns may wait up to 4 s. Between utterances the camera still submits, so the model can speak first (same vision-follow as PTT, video-only so it does not fight VAD). Requires Silero and the pre-downloaded Smart Turn artifact.'
      : vad
      ? 'Starting a session streams microphone audio and camera frames. Pause for about 500 ms to send a turn. Speak again to interrupt. The model can also respond to the camera between turns. For push-to-talk, relaunch the UI with --manual.'
      : 'Hold to talk, release to send. Camera stays on whether you speak or not. Holding the button stops local playback.',
    waiting: vad ? 'Waiting for you' : 'Ready',
    camera: true,
    cameraMaxDimension: 448,
    // Display only. Shared CSS puts .camera-preview-large on its own row.
    // Other profiles keep the 96×72 preview in index.html.
    cameraPreviewLarge: true,
    playbackAck: true,
    clientCommit: false,
    pushToTalk: !vad,
    stickyCamera: true,
    requireVideoFrames: vad,
    autoCamera: vad,
    // OmniInteract / Native AURA clock: 2 fps. Other profiles omit this and stay at 1 s.
    cameraIntervalMs: 500,
    // Idle camera observations: frame-only append (is_speech false, no PCM)
    // then an explicit commit. VAD must not see a silent PCM pad as a turn.
    visionFollowWhileSpeaking: true,
    // Pitch-preserving time-stretch. 1 keeps the shared worklet's 1:1 copy.
    playbackSpeed: 1,
    // First codec packet is 8 frames (0.64s). Wait for a second packet unless
    // the turn already finished inside the first one (drain starts immediately).
    holdPlaybackUntilSecondChunk: !vad,
    // Grounding boxes are 0–1000 on the frame the model saw. The page draws
    // them; Talker never receives the tokens.
    presentAssistantText(text) {
      const raw = typeof text === 'string' ? text : '';
      const boxes = [];
      const withoutSpans = raw.replace(/<\|box_start\|>([\s\S]*?)<\|box_end\|>/g, (_, body) => {
        const nums = String(body).replace(/[()]/g, '').match(/-?\d+(?:\.\d+)?/g);
        if (!nums || nums.length !== 4) return '';
        const values = nums.map(Number);
        if (values.some(value => !Number.isFinite(value))) return '';
        let [x1, y1, x2, y2] = values.map(value => Math.max(0, Math.min(1000, value)));
        if (x2 < x1) [x1, x2] = [x2, x1];
        if (y2 < y1) [y1, y2] = [y2, y1];
        if (x2 - x1 < 1 || y2 - y1 < 1) return '';
        boxes.push([x1, y1, x2, y2]);
        return '';
      });
      const open = withoutSpans.indexOf('<|box');
      return {
        displayText: (open === -1 ? withoutSpans : withoutSpans.slice(0, open)).trim(),
        boxes,
      };
    },
    deduplicateTranscript: true,
    // Match Qwen3 --vad: mic stays open during TTS (halfDuplex false).
    halfDuplex: false,
    waitForResponseDone: vad,
    closeSession: true,
    reconnectEachTurn: false,
    readyEvent: 'session.updated',
    instructions: true,
    sendIntervalMs: 200,
    presets: {
      omni: 'You are a real-time multimodal AI companion in a live video conversation with the user. You are receiving a live video stream where the final frame is the present moment. Decide whether a response is needed based on the user\'s message or the visual context. If a response is needed, output `<|respond|>` followed immediately by the response content. If no response is needed, output exactly `<|silent|>` to signify silence.',
    },
    url(config, location) {
      const url = profiles.url(config, location);
      url.searchParams.set('duplex', '1');
      if (vad) url.searchParams.set('autostart', '0');
      url.searchParams.set('model', config.model || 'aurateam/AURA');
      return url.toString();
    },
    initialMessages(config, instructions) {
      const session = {
        modalities: ['audio', 'text'],
        // auto_response=true is MiniCPM-style continuous decode. Combined with
        // server_vad it suppresses VAD commits (_maybe_commit_vad_turn).
        extra_body: { auto_response: !vad },
      };
      if (vad) {
        if (config.model) session.model = config.model;
        session.audio = {
          input: {
            format: { type: 'audio/pcm', rate: 16000 },
            turn_detection: semantic
              ? {
                  type: 'semantic_vad',
                  eagerness: 'auto',
                  create_response: true,
                  interrupt_response: true,
                }
              : {
                  type: 'server_vad',
                  threshold: 0.5,
                  prefix_padding_ms: 300,
                  silence_duration_ms: 500,
                  create_response: true,
                  interrupt_response: true,
                },
          },
        };
        session.overlap_policy = 'barge_in_on_speech';
      }
      if (instructions) session.instructions = instructions;
      return [{ type: 'session.update', session }];
    },
    append(audio, frame, opts) {
      const event = {
        type: 'input_audio_buffer.append',
        audio,
        format: 'pcm16',
        sample_rate_hz: 16000,
      };
      // VAD owns speech; a sticky is_speech=true makes every chunk look like
      // barge-in overlap while TTS is still playing.
      if (!vad) event.is_speech = !opts || opts.isSpeech !== false;
      const frames = Array.isArray(frame) ? frame.filter(Boolean) : (frame ? [frame] : []);
      if (frames.length) event.video_frames = frames;
      return event;
    },
    visionFollowAppend(frames) {
      const event = {
        type: 'input_audio_buffer.append',
        format: 'pcm16',
        sample_rate_hz: 16000,
        is_speech: false,
      };
      const list = Array.isArray(frames) ? frames.filter(Boolean) : (frames ? [frames] : []);
      if (list.length) event.video_frames = list;
      return event;
    },
    commitMessages: (opts) => {
      if (!vad || (opts && opts.visionFollow)) {
        const message = { type: 'input_audio_buffer.commit', create_response: true };
        if (opts && opts.visionFollow) message.is_speech = false;
        return [message];
      }
      return [];
    },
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
      if (vad && event.type === 'input_audio_buffer.speech_started') return { kind: 'interrupt', userSpeech: true };
      if (vad && event.type === 'input_audio_buffer.speech_stopped') return { kind: 'vadIdle' };
      if (vad && event.type === 'input_audio_buffer.cleared') return { kind: 'vadIdle' };
      if (vad && (event.type === 'output_audio_buffer.cleared' ||
          (event.type === 'response.done' && event.response?.status === 'cancelled'))) {
        return { kind: 'interrupt', responseId: event.response_id || event.response?.id || null };
      }
      if (vad && event.type === 'input_audio_buffer.committed') {
        if (event.event?.no_response === true) return { kind: 'commit-settled', eventId: event.event.realtime_event_id };
        if (event.event?.overlap_deferred === true) return { kind: 'ignore' };
        return { kind: 'begin' };
      }
      if (event.type === 'response.listen') return { kind: 'listen' };
      // A call-only response: the UI server runs the tool and sends the
      // result + response.create, so this done must not reopen vision-follow.
      const output = event.type === 'response.done' && Array.isArray(event.response?.output) ? event.response.output : [];
      const call = output.find(item => item && item.type === 'function_call');
      if (call) return { ...profiles.event(event), toolCall: call.name || 'tool' };
      if (event.type === 'playback.acknowledged') {
        return { kind: 'ack', committedMs: (event.event || event).committed_ms || 0 };
      }
      const itemText = assistantItemText(event.item);
      if (itemText && (event.type === 'conversation.item.done' || event.type === 'conversation.item.added')) {
        return {
          kind: 'text-final',
          role: 'assistant',
          channel: 'audio',
          text: itemText,
          responseId: event.response_id || event.item.id || null,
        };
      }
      if (event.type === 'response.output_text.delta' && event.delta) {
        return {
          kind: 'text',
          role: 'assistant',
          channel: 'text',
          text: event.delta,
          responseId: event.response_id || event.response?.id || null,
        };
      }
      if (event.type === 'response.output_text.done' && (event.text || event.transcript)) {
        return {
          kind: 'text-final',
          role: 'assistant',
          channel: 'text',
          text: event.text || event.transcript,
          responseId: event.response_id || event.response?.id || null,
        };
      }
      const action = profiles.event(event);
      if (action.kind === 'error' && action.code === 'server_vad_unavailable') {
        action.message = 'Server VAD could not load Silero. Set duplex_session.server_vad_model_path and restart vllm serve, or relaunch this UI with --manual for push-to-talk.';
      } else if (action.kind === 'error' && action.code === 'semantic_vad_unavailable') {
        return {
          ...action,
          fatal: true,
          message: 'Semantic VAD could not load Smart Turn. Set duplex_session.semantic_vad_model_path and restart vllm serve; or restart this UI with --vad for Silero-only turns. ' + action.message,
        };
      }
      return action;
    },
    connectionHint: semantic ? semanticHint : vad ? vadHint : hint,
  };
  };
})(globalThis);
