from pathlib import Path
import subprocess
import torch
from PIL import Image

@torch.inference_mode()
def write_window_rgb(vae,generated,destination,anchor=None,*,anchor_frame=34,expected_frames=56,save_frames=None):
    """Same channel and pixel postprocess as H3 decode_write, lossless 8-bit RGB for crops."""
    from d2r.h3_runtime.stream_decode import decoded_chunks
    temporary=destination.with_name(destination.stem+'.partial.mkv')
    proc=subprocess.Popen(['ffmpeg','-nostdin','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
        '-s','1024x768','-r','24','-i','-','-an','-c:v','ffv1','-level','3','-slicecrc','1','-threads','3',
        '-pix_fmt','bgr0',str(temporary)],stdin=subprocess.PIPE)
    mean=torch.tensor((.485,.456,.406)).view(3,1,1)
    std=torch.tensor((.229,.224,.225)).view(3,1,1)
    f=0
    try:
        for pixels in decoded_chunks(vae,generated,device=torch.device('cuda:0')):
            for t in pixels[0].unbind(1):
                rgb=((t.float()*std+mean).clamp(0,1)*255).round().byte().permute(1,2,0).contiguous().numpy()
                assert rgb.shape==(768,1024,3)
                if anchor is not None and f==anchor_frame: Image.fromarray(rgb).save(anchor)
                if save_frames is None or f<save_frames: proc.stdin.write(rgb.tobytes())
                f+=1
    finally:
        proc.stdin.close()
        status=proc.wait()
    if status or f!=expected_frames: raise RuntimeError(f'Window RGB decode failed: {f} frames; ffmpeg exit {status}')
    temporary.replace(destination)
