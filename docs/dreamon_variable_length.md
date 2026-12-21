# Variable-length infilling with DreamOn

The DreamOn comparison uses the [DreamOn-v0-7B checkpoint](https://huggingface.co/Dream-org/DreamOn-v0-7B). Changing the number of input masks in Dream-Coder is a separate experiment.

In `spanbench/runners/models.py`, `DreamOnInfiller` accepts one example at a time and checks that the mask positions form one continuous run. The sampler uses the first mask and the mask count to determine its working region. A second run of masks separated by known text would invalidate this calculation. The adapter passes the token IDs without a fixed attention mask because the sequence can grow or shrink during generation. The forward hook counts actual model calls.

See the checkpoint's [generation implementation](https://huggingface.co/Dream-org/DreamOn-v0-7B/blob/main/generation_utils.py) and the original paper's [research repository](https://github.com/DreamLM/DreamOn). Score the adapter only on examples with one contiguous gap.
