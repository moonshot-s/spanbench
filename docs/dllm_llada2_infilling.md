# Infilling support in the SpanBench adapter

SpanBench leaves known text on both sides of each gap in place. Its fixed-length adapter uses the MDLM infilling path in the optional [dLLM package](https://github.com/ZHZisZZ/dllm). The adapter in `spanbench/runners/models.py` explicitly rejects LLaDA-2.x model names before it loads a checkpoint. The guard reflects the version examined for this study. It makes no claim about support in later releases.

The sampler must read the text after each gap and leave it intact. A prefix-only sampler cannot do this. For a new adapter, check which tokens it can see and change at each step.

The Dream-Coder experiments used the checkpoint's own sampler.
