(() => {
  const element = id => document.getElementById(id);
  const connectionLabel = element('connection');
  const liveLabel = element('live');
  const backlog = element('backlog');
  const language = element('language');
  const subtitles = element('subtitles');
  const captionEmpty = element('caption-empty');
  const clearCaptions = element('clear-captions');
  const start = element('start');
  const stop = element('stop');
  const speakerStatus = element('speaker-status');
  const modelLabel = element('model');
  const modelStatus = element('model-status');
  const activeModels = element('active-models');
  const applyModels = element('apply-models');
  const modelFields = {
    whisper: {select: element('whisper'), hint: element('whisper-hint')},
    nllb: {select: element('nllb'), hint: element('nllb-hint')},
  };
  const history = [];
  const modelLabels = {idle: 'Not loaded', loading: 'Loading', ready: 'Ready', error: 'Loading failed'};
  let socket;
  let status;
  let catalog;
  let modelRequestPending = false;
  let modelRequestError = '';
  let stream;
  let context;
  let processor;
  let source;
  let flushAudio;
  let recording = false;
  let micRequestPending = false;

  function connected() {
    return socket?.readyState === WebSocket.OPEN && Boolean(status);
  }

  function appendCaption(item) {
    const caption = document.createElement('article');
    caption.className = 'caption';

    const originalLabel = document.createElement('p');
    originalLabel.className = 'caption-label';
    originalLabel.textContent = 'Original · Tamil';
    const original = document.createElement('p');
    original.className = 'caption-original';
    original.lang = 'ta';
    original.textContent = item.tamil;

    const translationLabel = document.createElement('p');
    translationLabel.className = 'caption-label';
    translationLabel.textContent = 'Translation';
    const translation = document.createElement('p');
    translation.className = 'caption-translation';
    translation.lang = language.value;
    translation.textContent = item.translations[language.value] ?? 'Translation unavailable for this segment in the selected language.';

    caption.append(originalLabel, original, translationLabel, translation);
    subtitles.append(caption);
    captionEmpty.hidden = true;
    clearCaptions.disabled = false;
    subtitles.scrollTop = subtitles.scrollHeight;
  }

  function clearCaptionHistory() {
    history.length = 0;
    subtitles.replaceChildren();
    captionEmpty.hidden = false;
    clearCaptions.disabled = true;
  }

  clearCaptions.onclick = clearCaptionHistory;

  const savedLanguage = localStorage.getItem('language');
  if (['de', 'en', 'es'].includes(savedLanguage)) language.value = savedLanguage;
  language.onchange = () => {
    localStorage.setItem('language', language.value);
    if (socket?.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify({type: 'set_language', language: language.value}));
    }
    subtitles.replaceChildren();
    history.forEach(appendCaption);
  };

  function configureModels(message) {
    catalog = message.catalog;
    const selection = message.model_target ?? message.active_models ?? message.defaults;
    for (const [kind, {select}] of Object.entries(modelFields)) {
      select.replaceChildren();
      for (const [id, model] of Object.entries(catalog[kind])) {
        select.add(new Option(model.label, id));
      }
      select.value = selection[kind];
    }
  }

  function modelPair(selection) {
    return [catalog.whisper[selection.whisper].label, catalog.nllb[selection.nllb].label].join(' + ');
  }

  function renderStatus() {
    const online = connected();
    const loading = status?.model === 'loading';
    const active = status?.active_models;
    const speakerBusy = status?.speaker;
    const audioBusy = speakerBusy || status?.processing || status?.queue > 0;
    const ready = online && active && !loading;
    const canChange = online && !loading && !audioBusy && !modelRequestPending && !micRequestPending && !recording;

    connectionLabel.textContent = online ? 'Connected' : 'Connecting';
    connectionLabel.classList.toggle('active', online);
    liveLabel.textContent = online && speakerBusy ? 'Live' : 'Waiting for speech';
    liveLabel.classList.toggle('active', Boolean(online && speakerBusy));
    if (!online) {
      backlog.textContent = 'Waiting for connection';
    } else if (status.queue) {
      backlog.textContent = status.queue === 1 ? '1 segment queued' : `${status.queue} segments queued`;
    } else if (status.processing) {
      backlog.textContent = 'Translating';
    } else {
      backlog.textContent = ready ? 'Ready for captions' : 'Waiting for models';
    }

    start.disabled = !ready || Boolean(speakerBusy) || micRequestPending || modelRequestPending;
    modelLabel.textContent = online ? modelLabels[status.model] : 'Waiting for connection';
    modelLabel.classList.toggle('active', Boolean(ready));
    modelLabel.classList.toggle('error', Boolean(online && status.model === 'error'));

    const currentSelection = Object.fromEntries(
      Object.entries(modelFields).map(([kind, {select, hint}]) => {
        select.disabled = !canChange;
        hint.textContent = catalog?.[kind]?.[select.value]?.hint ?? '';
        return [kind, select.value];
      }),
    );
    const matchesActive = active && active.whisper === currentSelection.whisper && active.nllb === currentSelection.nllb;
    applyModels.disabled = !canChange || (matchesActive && status.model !== 'error');
    applyModels.textContent = loading ? 'Loading models …' : active && !matchesActive ? 'Switch models' : 'Load models';
    activeModels.hidden = !active || !online;
    if (active && online) activeModels.textContent = `Active: ${modelPair(active)}`;

    modelStatus.classList.toggle('error', Boolean(modelRequestError || (online && status.model === 'error')));
    if (modelRequestError) {
      modelStatus.textContent = modelRequestError;
    } else if (online && loading) {
      modelStatus.textContent = `${modelPair(status.model_target)} is loading. Models are downloaded on first use.`;
    } else if (online && status.model === 'error') {
      const fallback = active ? ' The previous selection remains active.' : '';
      modelStatus.textContent = `${modelPair(status.model_target)} failed to load. See the server console for details.${fallback}`;
    } else if (online && audioBusy) {
      modelStatus.textContent = 'You can switch models after the last caption.';
    } else {
      modelStatus.textContent = 'This selection applies to all viewers.';
    }
  }

  function showMicStatus(message, isError = false) {
    speakerStatus.textContent = message;
    speakerStatus.classList.toggle('error', isError);
  }

  function closeMic() {
    recording = false;
    micRequestPending = false;
    flushAudio = null;
    if (processor) {
      processor.onaudioprocess = null;
      processor.disconnect();
      processor = null;
    }
    if (source) {
      source.disconnect();
      source = null;
    }
    if (stream) {
      stream.getTracks().forEach(track => track.stop());
      stream = null;
    }
    if (context) {
      context.close().catch(() => {});
      context = null;
    }
    start.hidden = false;
    stop.hidden = true;
  }

  function connect() {
    const scheme = location.protocol === 'https:' ? 'wss' : 'ws';
    socket = new WebSocket(`${scheme}://${location.host}/ws`);
    socket.onopen = () => {
      socket.send(JSON.stringify({type: 'set_language', language: language.value}));
    };
    socket.onclose = () => {
      const hadMicrophone = recording || micRequestPending;
      status = undefined;
      modelRequestPending = false;
      modelRequestError = '';
      closeMic();
      if (hadMicrophone) showMicStatus('Connection lost. Restart the microphone after reconnecting.', true);
      renderStatus();
      setTimeout(connect, 2000);
    };
    socket.onmessage = event => {
      const message = JSON.parse(event.data);
      switch (message.type) {
        case 'status':
          if (message.catalog) configureModels(message);
          status = message;
          renderStatus();
          break;
        case 'models_result':
          modelRequestPending = false;
          modelRequestError = message.ok ? '' : message.message;
          renderStatus();
          break;
        case 'notice':
          showMicStatus(message.message, true);
          break;
        case 'clear':
          clearCaptionHistory();
          break;
        case 'subtitle':
          if (history.length === 50) {
            history.shift();
            subtitles.firstElementChild.remove();
          }
          history.push(message);
          appendCaption(message);
          break;
        case 'start_result':
          micRequestPending = false;
          if (message.ok) {
            try {
              startCapture();
            } catch (error) {
              socket.send(JSON.stringify({type: 'stop'}));
              closeMic();
              showMicStatus(`Could not start microphone: ${error.message}`, true);
            }
          } else {
            closeMic();
            showMicStatus(message.message, true);
          }
          renderStatus();
          break;
      }
    };
  }

  applyModels.onclick = () => {
    modelRequestPending = true;
    modelRequestError = '';
    socket.send(JSON.stringify({
      type: 'set_models',
      whisper: modelFields.whisper.select.value,
      nllb: modelFields.nllb.select.value,
    }));
    renderStatus();
  };

  for (const {select} of Object.values(modelFields)) {
    select.onchange = () => {
      modelRequestError = '';
      renderStatus();
    };
  }

  function startCapture() {
    const sampleRate = context.sampleRate;
    if (sampleRate < 16000) throw new Error('Audio sample rate is too low.');
    source = context.createMediaStreamSource(stream);
    processor = context.createScriptProcessor(4096, 1, 1);
    let sum = 0;
    let count = 0;
    let phase = 0;
    let pcm = [];
    flushAudio = () => {
      if (!pcm.length || socket.readyState !== WebSocket.OPEN) return;
      if (socket.bufferedAmount < 160000) {
        socket.send(new Int16Array(pcm).buffer);
      } else {
        showMicStatus('Network too slow. Audio is being dropped.', true);
      }
      pcm = [];
    };
    processor.onaudioprocess = event => {
      const input = event.inputBuffer.getChannelData(0);
      for (const sample of input) {
        sum += sample;
        count++;
        phase += 16000;
        if (phase >= sampleRate) {
          phase -= sampleRate;
          const value = Math.max(-1, Math.min(1, sum / count));
          pcm.push(value < 0 ? value * 32768 : value * 32767);
          sum = 0;
          count = 0;
        }
      }
      if (pcm.length >= 4000) flushAudio();
    };
    source.connect(processor);
    processor.connect(context.destination);
    recording = true;
    start.hidden = true;
    stop.hidden = false;
    showMicStatus('Microphone active. Speak in Tamil.');
  }

  start.onclick = async () => {
    if (!navigator.mediaDevices?.getUserMedia) {
      showMicStatus('Microphone access requires HTTPS. Open the secure address.', true);
      return;
    }
    const currentSocket = socket;
    micRequestPending = true;
    renderStatus();
    try {
      const granted = await navigator.mediaDevices.getUserMedia({
        audio: {channelCount: 1, echoCancellation: true, noiseSuppression: true},
      });
      if (currentSocket.readyState !== WebSocket.OPEN) {
        granted.getTracks().forEach(track => track.stop());
        return;
      }
      stream = granted;
      context = new (window.AudioContext || window.webkitAudioContext)();
      await context.resume();
      if (currentSocket.readyState !== WebSocket.OPEN) return;
      currentSocket.send(JSON.stringify({type: 'start'}));
    } catch (error) {
      if (currentSocket !== socket || currentSocket.readyState !== WebSocket.OPEN) return;
      closeMic();
      showMicStatus(`Microphone unavailable: ${error.message}`, true);
      renderStatus();
    }
  };

  stop.onclick = () => {
    flushAudio?.();
    if (connected()) socket.send(JSON.stringify({type: 'stop'}));
    closeMic();
    showMicStatus('Microphone stopped.');
    renderStatus();
  };
  window.addEventListener('pagehide', () => {
    if (connected() && recording) socket.send(JSON.stringify({type: 'stop'}));
    closeMic();
  });
  connect();
})();
