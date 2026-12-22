"""Word times for a decoded Tamil CTC token path."""
import numpy as np


def word_starts(scores, ids, tokenizer, samples):
    """Align the selected beam path to CTC frames, allowing blank-separated repeats."""
    if not ids:
        return []
    blank = scores.shape[1] - 1
    labels = np.full(2 * len(ids) + 1, blank)
    labels[1::2] = ids
    skip = np.zeros(len(labels), dtype=bool)
    skip[2:] = (labels[2:] != blank) & (labels[2:] != labels[:-2])
    cost = np.full(len(labels), -np.inf)
    cost[0] = 0
    trace = np.empty((len(scores), len(labels)), dtype=np.uint8)
    for i, frame in enumerate(scores):
        choices = np.stack((cost, np.roll(cost, 1), np.roll(cost, 2)))
        choices[1, 0] = -np.inf
        choices[2, ~skip] = -np.inf
        trace[i] = choices.argmax(0)
        cost = choices.max(0) + frame[labels]
    state = len(labels) - 2 + int(cost[-1] > cost[-2])
    if not np.isfinite(cost[state]):
        return []
    positions = [0] * len(ids)
    for frame in reversed(range(len(scores))):
        if state % 2:
            positions[state // 2] = frame
        state -= int(trace[frame, state])
    starts = []
    for i, frame in enumerate(positions):
        if len(tokenizer.ids_to_text(ids[:i + 1]).split()) > len(starts):
            starts.append(round(frame * samples / (16000 * len(scores)), 3))
    return starts if len(starts) == len(tokenizer.ids_to_text(ids).split()) else []
