"""CPU inference worker for the trained Tamil CTC checkpoint."""
import json
import sys
from contextlib import redirect_stdout

with redirect_stdout(sys.stderr):
    import numpy as np
    import torch
    from nemo.collections.asr.models import ASRModel

with redirect_stdout(sys.stderr):
    model = ASRModel.restore_from('/model/best.nemo', map_location=torch.device('cpu')).to('cpu').eval()
tokenizer = model.tokenizer.tokenizers_dict['ta']
blank = len(tokenizer.vocab)
print(json.dumps({'ready': True}), flush=True)

for line in sys.stdin:
    try:
        audio = torch.from_numpy(np.asarray(json.loads(line)['audio'], dtype=np.float32)).unsqueeze(0)
        lengths = torch.tensor([audio.shape[-1]])
        with torch.inference_mode(), redirect_stdout(sys.stderr):
            encoded, lengths = model(input_signal=audio, input_signal_length=lengths)
            log_probs = model.ctc_decoder(encoder_output=encoded, language_ids=['ta'])
        frames = log_probs[0, :int(lengths[0])].argmax(-1).tolist()
        ids = [token for i, token in enumerate(frames) if token != blank and (i == 0 or token != frames[i - 1])]
        print(json.dumps({'text': tokenizer.ids_to_text(ids)}, ensure_ascii=False), flush=True)
    except Exception as exc:
        print(json.dumps({'error': str(exc)}), flush=True)
