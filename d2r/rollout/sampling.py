"""H3 Euler sampling with a clean, locked generated-history prefix."""
import torch

from d2r.conditioning.runtime import noises, prepare_silence
from d2r.h3_runtime.flow import make_shifted_schedule
from d2r.h3_runtime.layout import patchify_video, unpatchify_video
from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3SetTimestepsStep

@torch.no_grad()
def sample_window(model, c, silence, *, seed, history, nfe, callback=None, device='cuda:0', sp=False, target_noise=None, opening=False):
    if c.binding_enabled or c.semantic_spans or not c.native_reference_spacetime_gate:
        raise ValueError("Expected Design2Real joint regional conditioning")
    from d2r.h3_runtime.geometry import pixel_frames_to_latent_frames
    if c.rgb_frames not in (56,90) or c.shape!=(1,24,pixel_frames_to_latent_frames(c.rgb_frames),48,64):
        raise ValueError(f'Unexpected window {c.shape} {c.rgb_frames}')
    native_photo = c.values['photo']
    prefix = native_photo if history is None else history
    history_size = 7
    if prefix.shape!=(1,24,history_size if history is not None else 1,48,64):
        raise ValueError('Clean history length differs from the selected window clock')
    prefix = prefix.to(device=device,dtype=torch.float32)
    if history is not None and not opening:
        # Qwen uses the decoded generated anchor. Keep the VAE reference anchor and the
        # denoised target on the exact inherited latent, as in the original rollout.
        photo_ref = c.refs[0]
        c.refs[0] = (photo_ref[0], history[:,:,:1].contiguous(), *photo_ref[2:])
    ref_noise, audio_noise, current = noises(c,seed)
    if target_noise is not None:
        if target_noise.shape!=current.shape or target_noise.dtype!=current.dtype:
            raise ValueError('Target noise and the real packed target must have the same shape and dtype')
        current=target_noise.clone()
    current=current.to(device)
    silence=prepare_silence(silence,c).to(device)
    audio_noise=audio_noise.to(device)
    reference_rows = torch.cat([patchify_video(.999*r[1].to(device)+.001*n.to(device))
                                for r,n in zip(c.refs,ref_noise,strict=True)],1)
    layout = {k:v.to(device) for k,v in c.layout.items()}
    text = c.prompt_embeds.to(device)
    assert prefix.shape[2] in (1,history_size)
    lock_rows = c.layout['video_indices'][c.nc:c.nc+int(prefix.shape[2])*768]
    vs,aus=make_shifted_schedule(nfe+1,shift=12.), make_shifted_schedule(nfe+1,shift=3.)
    if nfe not in (8,50) or len(vs.timesteps)!=nfe or len(aus.timesteps)!=nfe: raise RuntimeError('Invalid Euler schedule')
    for i,(vt,at) in enumerate(zip(vs.timesteps,aus.timesteps,strict=True)):
        current[:,:,:prefix.shape[2]]=prefix
        times, inverse = MiniMaxH3SetTimestepsStep.build_row_timesteps(
            c.layout['video_indices'],c.layout['audio_indices'],c.nc,0,len(c.layout['text_indices']),
            float(vt),float(at),.999,1.)
        row_times=times[inverse].clone()
        row_times[lock_rows]=1.
        times,inverse=torch.unique(row_times, sorted=True,return_inverse=True)
        prediction,_=model(hidden_states=torch.cat((reference_rows,patchify_video(current)),1),
            audio_hidden_states=float(at)*silence+(1.-float(at))*audio_noise,
            encoder_hidden_states=text,timestep=times.to(device),timestep_indices=inverse.to(device),
            **layout,attention_mask=c.mask,fused_prope=None,packed_sequence_parallel=sp,return_dict=False)
        velocity=unpatchify_video(prediction[:,c.nc:],*c.shape[2:],channels=24).float()
        if not torch.isfinite(velocity).all(): raise FloatingPointError('Non-finite H3 velocity')
        current=current+(float(vs.sigmas[i])-float(vs.sigmas[i+1]))*velocity
        current[:,:,:prefix.shape[2]]=prefix
        if callback: callback(i+1)
    if not torch.equal(prefix,current[:,:,:prefix.shape[2]]): raise RuntimeError('History changed')
    return current.cpu().contiguous()
