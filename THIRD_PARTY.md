# Third-party software and model files

## Runtime source

The H3 runtime in `d2r/h3_runtime` uses the [SolarWM H3 backend](https://github.com/Junchao-cs/SolarWM/tree/2fe1ea9aca072f787bbba07ee9380b0e1ea7563b/src/solarwm/backends/minimax_h3), under [Apache 2.0](LICENSE). See [NOTICE](NOTICE) for the relevant attributions.

- The initial import included `anyflow_conditioning.py`, `camera.py`, `distributed.py`, `flow.py`, `full_length.py`, `geometry.py`, `layout.py` and `stream_decode.py`.
- Design2Real adapted `model.py` and `diffusers_compat.py`, extracted the loader from `optional.py` into `loaders.py`, and adapted the video writer from `full_inference.py` into `video_writer.py`.
- The released inference path uses proxy video for camera control. It disables SolarWM's optional fused PRoPE attention.

[Code World Model](https://github.com/buaacyw/code-world-model/tree/17fa82ba2fb8168aa0d30fc51a1d1d0ebbc9180b) informed the geometry representation. Design2Real's renderer adds the front-face signal in DUVF.

## Files and dependencies

`d2r/assets/h3_silence.safetensors` contains two pre-encoded artificial silence tensors, `silence` and `silence_158f`. The file SHA-256 is `9cf65b6ff439ef57d38f95abef1077e2da647113ddb175fc9813679eedd9ec9d`.

Model weights are obtained separately. The source-code license applies to the code. Consult the terms for the [H3 base and its outputs](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/42ed227ee7df40d41602854ae760620d6eb651fe/LICENSE), the [Design2Real adapter](https://huggingface.co/Chenxis27/Design2Real), and the [Larry accelerator](https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora). H3 restricts where its works and outputs may be used or displayed. Public use of H3-generated material requires clear and prominent disclosure that it is machine-generated. Check the applicable terms before downloading, reusing or sharing the files or generating outputs.

Diffusers, Transformers, PEFT, PyTorch and other installed dependencies retain their respective licenses.
