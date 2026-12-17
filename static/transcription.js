(() => {
  const fileInput = document.getElementById('audio-file');
  const dropzone = document.getElementById('dropzone');
  const fileInfo = document.getElementById('file-info');
  const fileName = document.getElementById('file-name');
  const fileSize = document.getElementById('file-size');
  const removeFile = document.getElementById('remove-file');
  const audioPreview = document.getElementById('audio-preview');
  const audioPlayer = document.getElementById('audio-player');
  const audioError = document.getElementById('audio-error');
  const asrModel = document.getElementById('asr-model');
  const transcribe = document.getElementById('transcribe');
  const status = document.getElementById('upload-status');
  const result = document.getElementById('result');
  const resultEmpty = document.getElementById('result-empty');
  const resultMeta = document.getElementById('result-meta');
  const download = document.getElementById('download');
  let selectedFile = null;
  let audioUrl = null;
  let resultName = 'transkript';
  let busy = false;

  function showStatus(message, error = false) {
    status.textContent = message;
    status.classList.toggle('error', error);
  }

  function clearResult() {
    result.textContent = '';
    result.hidden = true;
    resultEmpty.hidden = false;
    resultMeta.textContent = 'Waiting for a recording';
    download.disabled = true;
  }

  function selectFile(file) {
    if (busy || !file) return;
    if (file.size > 500 * 1024 * 1024 || !file.size) {
      showStatus('Choose a file between 1 byte and 500 MB.', true);
      return;
    }
    clearAudio();
    selectedFile = file;
    audioUrl = URL.createObjectURL(file);
    audioPlayer.src = audioUrl;
    audioPreview.hidden = false;
    fileName.textContent = file.name;
    fileSize.textContent = `${(file.size / 1024 / 1024).toFixed(1)} MB`;
    fileInfo.hidden = false;
    transcribe.disabled = false;
    showStatus('');
    clearResult();
  }

  function clearAudio() {
    audioPlayer.pause();
    audioPlayer.removeAttribute('src');
    audioPlayer.load();
    if (audioUrl) URL.revokeObjectURL(audioUrl);
    audioUrl = null;
    audioPreview.hidden = true;
    audioError.hidden = true;
  }

  audioPlayer.onerror = () => {
    if (audioUrl) audioError.hidden = false;
  };
  fileInput.onchange = () => selectFile(fileInput.files[0]);
  for (const event of ['dragenter', 'dragover']) {
    dropzone.addEventListener(event, e => { e.preventDefault(); if (!busy) dropzone.classList.add('dragging'); });
  }
  for (const event of ['dragleave', 'drop']) {
    dropzone.addEventListener(event, e => { e.preventDefault(); dropzone.classList.remove('dragging'); });
  }
  dropzone.addEventListener('drop', e => selectFile(e.dataTransfer.files[0]));
  removeFile.onclick = () => {
    clearAudio();
    selectedFile = null;
    fileInput.value = '';
    fileInfo.hidden = true;
    transcribe.disabled = true;
    showStatus('');
    clearResult();
  };

  transcribe.onclick = async () => {
    if (!selectedFile || busy) return;
    busy = true;
    transcribe.disabled = true;
    removeFile.disabled = true;
    fileInput.disabled = true;
    asrModel.disabled = true;
    clearResult();
    showStatus('Processing audio. The model loads on first use.');
    try {
      const response = await fetch('/api/transcribe', {method: 'POST', headers: {'Content-Type': 'application/octet-stream', 'X-ASR-Model': asrModel.value}, body: selectedFile});
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Transcription failed.');
      result.textContent = data.text;
      result.hidden = !data.text;
      resultEmpty.hidden = Boolean(data.text);
      resultMeta.textContent = data.text ? 'Transcription complete' : 'No text detected';
      resultName = selectedFile.name.replace(/\.[^.]+$/, '') || 'transkript';
      download.disabled = !data.text;
      showStatus(data.text ? 'Your transcript is ready.' : 'No text detected in this file.');
    } catch (error) {
      showStatus(error.message || 'Could not connect to the server.', true);
    } finally {
      busy = false;
      transcribe.disabled = !selectedFile;
      removeFile.disabled = false;
      fileInput.disabled = false;
      asrModel.disabled = false;
    }
  };

  download.onclick = () => {
    const url = URL.createObjectURL(new Blob([result.textContent], {type: 'text/plain;charset=utf-8'}));
    const link = document.createElement('a');
    link.href = url;
    link.download = `${resultName}.txt`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
})();
