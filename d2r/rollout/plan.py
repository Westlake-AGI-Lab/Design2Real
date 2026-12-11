"""Cut only on the native 17 RGB / 5 latent clock; copy seven clean latents on each return."""
import numpy as np
from d2r.h3_runtime.full_length import full_length_geometry


class Plan:
    history = 7
    lock_frames = 22

    def __init__(self, frames, window, owner=None, props=()):
        if window not in (56,90) or frames < 56:
            raise ValueError('Choose a 56- or 90-frame window and at least 56 output frames')
        self.frames = frames
        self.real = self.physical = window
        self.stride = window-self.lock_frames
        starts = [0]
        while starts[-1]+window < frames:
            starts.append(starts[-1]+self.stride)
        self.changes = []
        visits = []
        if owner is not None:
            for label in props:
                seen = (owner[:frames]==label).any((1,2))
                seen[0] = False
                spans = np.flatnonzero(np.diff(np.r_[False,seen,False])).reshape(-1,2)
                if len(spans)>=2:
                    visits.append((int(spans[0,0]),int(spans[1,0]),int(label)))
        for first, returned, label in sorted(visits,key=lambda item:item[1]):
            if any(first < start+self.lock_frames <= returned for start in starts[1:]):
                continue
            new = ((returned-self.lock_frames)//17)*17
            if frames>window and new>0 and first < new+self.lock_frames <= returned:
                starts = sorted(set(starts+[new]))
                self.changes.append(dict(label=label,first=first,returned=returned,inserted_start=new))
        self.starts = starts
        self.count = len(starts)
        self.z = full_length_geometry(window).decode_latents
        # Retain the final full native window, including the terminal hold. Trim only decoded RGB.
        self.total = self.zstart(self.count-1)+self.z

    def start(self,i): return self.starts[i]
    def advance(self,i): return self.start(i+1)-self.start(i) if i+1<self.count else self.stride
    def retained(self,i): return self.advance(i)//17*5+self.history if i+1<self.count else self.z
    def zstart(self,i): return self.start(i)//17*5
    def index_of(self,start): return self.starts.index(start)
    def frame_indices(self,i): return [min(self.frames-1,self.start(i)+j) for j in range(self.real)]
    def fresh(self,i):
        end = self.start(i+1)+self.lock_frames if i+1<self.count else self.frames
        return self.start(i)+(self.lock_frames if i else 0),end
