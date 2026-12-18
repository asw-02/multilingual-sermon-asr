"""Recording-local voice clusters. No persistent identity or enrolled speakers."""
import numpy as np


def profiles(spans, scores, vectors, rate, limit=8):
    """Find dense cosine neighbourhoods in brief clear speech, then infer language priors."""
    if vectors is None:
        return None
    length = np.array([(b-a)/rate for a,b in spans])
    eligible = (length >= 1.8) & (length <= 4.5) & (scores.max(1) > .55)
    available = np.flatnonzero(eligible)
    centers, priors = [], []
    while len(available) >= 3 and len(centers) < limit:
        # Bound quadratic seed selection even on three-hour recordings.
        sample = available[::max(1, (len(available)+511)//512)]
        pool = vectors[sample]
        seed = pool[((pool @ pool.T) > .66).sum(1).argmax()]
        for _ in range(3):
            members = available[vectors[available] @ seed > .66]
            if len(members) < 3:
                break
            mean = vectors[members].mean(0)
            seed = mean / max(np.linalg.norm(mean), 1e-8)
        if len(members) < 3:
            break
        centers.append(seed)
        votes = scores[members].sum(0)
        priors.append(int(votes.argmax()) if votes.max() >= .80 * votes.sum() else None)
        available = available[vectors[available] @ seed < .48]
    return (np.stack(centers), priors) if len(centers) >= 2 else None


def evidence(vectors, profiles, spans, scores, rate):
    centers, priors = profiles
    sims = vectors @ centers.T
    best = sims.argmax(1)
    margin = sims.max(1) - np.partition(sims, -2, axis=1)[:, -2]
    speakers = []
    affinity = np.zeros((len(vectors), 2))
    for i, j in enumerate(best):
        clear = sims[i,j] > .27 and margin[i] > .11
        # A clipped syllable adjoining a clear matching voice can have a small
        # margin. Require both the neighbouring voice and weak language evidence.
        a,b = spans[i]
        if not clear and b-a < rate and margin[i] > .06 and sims[i,j] > .27 and max(scores[i]) < .4:
            for k in (i-1,i+1):
                if 0 <= k < len(spans) and best[k]==j and margin[k]>.24:
                    gap = a-spans[k][1] if k<i else spans[k][0]-b
                    if gap <= .08*rate:
                        clear = True
                        break
        speakers.append(chr(65+int(j)) if clear else None)
        if clear and priors[j] is not None:
            lang = priors[j]
            affinity[i,lang] = sims[i,j]
            affinity[i,1-lang] = sims[i,j] - max(.13,margin[i])
    return speakers, affinity


def changes(audio, spans, windows, features, centers, rate):
    """Require local support for switches and place them in quiet valleys."""
    tracks = [[] for _ in spans]
    for (i,a,b),sim in zip(windows,features @ centers.T):
        first,second = sim.argsort()[-2:][::-1]
        if sim[first] >= .29 and sim[first]-sim[second] >= .10:
            tracks[i].append(((a+b)//2,first,sim))
    output = []
    for (a,b),track in zip(spans,tracks):
        cuts = [a]
        for k,((t,j,p),(u,h,q)) in enumerate(zip(track,track[1:])):
            if j == h or u-t > 2.2*rate:
                continue
            if k and track[k-1][1] != j:
                continue
            if k+2 < len(track) and track[k+2][1] != h:
                continue
            left,right = p[j]-p[h],q[h]-q[j]
            guess = t + round((u-t)*float(left/(left+right)))
            lo = max(cuts[-1]+round(.65*rate),guess-round(.47*rate))
            hi = min(b-round(.65*rate),guess+round(.47*rate))
            if hi <= lo:
                continue
            samples = np.arange(lo,hi,rate//100)
            pad = round(.03*rate)
            power = np.array([np.mean(audio[s-pad:s+pad]**2) for s in samples])
            cost = np.log(power+1e-8) + ((samples-guess)/(.31*rate))**2
            cuts.append(int(samples[cost.argmin()]))
        output.extend(zip(cuts, cuts[1:]+[b]))
    return output
