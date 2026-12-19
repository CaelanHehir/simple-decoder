# Benchmark & Ablation Study
Simple decoder was the first project I worked on in my journey to understanding LLMs. It was difficult, but I made a valiant effort, learned a lot, and ended up with a functional finished product. That said, after coming back to it months later I felt the need to improve some things, so here we are.

This file will cover the observations I made regarding performance, and what I did to improve it.


## Setup
- **Model:** `Qwen/Qwen3-0.6B`
- **Dataset:** `data/input/function_calling_tests.json` (11 prompts, 5 functions)
- **Metric:** End-to-end generation time across all 11 prompts (excludes model loading)
- **Device:** CUDA - NVIDIA GeForce RTX 2060 6GB (`float16`, CUDA 12.2) / Intel Core i7-10750H


## Initial Observations
For the original school project, we were required to use a provided `llm_sdk` wrapper around Hugging Face `transformers`. While it kept the interface simple, a quick look through the code raised two main concerns:
- **No KV cache:** To predict the next token, the model computes internal Key and Value vectors for every token in the sequence so it can attend to past context. Because the wrapper wasn't caching these vectors (`past_key_values`), it had to re-run the entire context through the model from scratch on every single step, instead of only processing the newest token.
- **Tensor conversion:** On every generation step, the SDK was converting the tensor of logits for every token in the model's vocabulary (around 150k elements) into a list, before looping over said list to convert each element to a float (they were already stored as floats). I then needed to loop through this list again to mask unwanted logits in the constrained decoding process.

There were also some issues with my own code, although admittedly they did not seem too problematic to me first glance:
- **Unnecessary work:** For deterministic parts of the JSON structure (`{"prompt": ..., "name": ` and `, "parameters": `), the loop still had the model generate the content token-by-token instead of autocompleting with the fixed tokens manually.
- **Lax constraints:** Despite the sheer size of the evil state machine I created, it still failed to constrain parameter values to the chosen function's schema.
- **Incomplete context:** Function descriptions from the input file were not being fed into the model, and prompts were being sent as raw text rather than using the model's chat template.

Safe to say, there was some work to be done.


### Hypotheses
My astute observations led me to the following theories:
1. Implementing KV caching should solve most of the performance issues, as it will stop the model from having to rerun the same calculations over and over.
2. Masking logits on the tensor directly instead of converting it to a `list[float]` should also have a noticeable effect on performance.
3. Reworking the constrained decoding system itself may offer minor performance improvements.


## Ablation Results

### GPU (`NVIDIA RTX 2060`)
| Step | Change | Total Time | Avg / Prompt | Speedup | Valid JSON | Function choice | Content accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | Baseline | 57.4s | 5.2s | 1.0x | 11/11 | 11/11 | 10/11 |
| 1 | KV caching | 53.7s | 4.8s | 1.07x | 11/11 | 11/11 | 10/11 |
| 2 | PyTorch tensor masking | 44.8s | 4.08s | 1.28x | 11/11 | 11/11 | 10/11 |
| 3 | Schema-driven decoder | 11.6s | 1.05s | 4.96x | 11/11 | 11/11 | 10/11 |

### CPU (`Intel i7-10750H`)
| Step | Change | Total Time | Avg / Prompt | Speedup | Valid JSON | Function choice | Content accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | Baseline | 17m 31s | 95.5s | 1.0x | 11/11 | 11/11 | 10/11 |
| 1 | KV caching | 92.5s | 8.4s | 11.36x | 11/11 | 11/11 | 10/11 |
| 2 | PyTorch tensor masking | 80.0s | 7.27s | 13.15x | 11/11 | 11/11 | 10/11 |
| 3 | Schema-driven decoder | 39.9s | 3.63s | 26.30x | 11/11 | 11/11 | 10/11 |

The output files can be viewed here: [before](benchmark_results/baseline/function_calls.json) / [after](benchmark_results/improved/function_calls.json)


## Notes
The following notes will be based on the results found while running the project on the GPU with `device=cuda`.

### Step 0 - Baseline
- **11/11** valid JSON, **11/11** correct function names and parameter keys.
- **1 semantic miss** on prompt 10 (*"Replace all vowels in 'Programming is fun' with asterisks"*): generated `"regex": ".*[aeiouAEIOU].*"` and `"replacement": "asterisks"` instead of `[aeiouAEIOU]` and `"*"`.

### Step 1 - KV Caching
- Identical output to baseline.
- Only a **1.07x** speedup (`-3.65s`). This showed that logit calculation was not the primary bottleneck on my hardware.

### Step 2 - PyTorch Tensor Masking & `argmax`
- Identical output
- **1.28x** speedup compared to the baseline (`57.4s` -> `44.8s`).
- I was expecting a bigger improvement at this stage, so I ran a few tests. Profiling the model directly revealed something interesting: with a 250 token context, it took **129.6ms** to generate the next one, but even when the context was only a single token, token generation still took **~78–86ms**. Essentially, the bottleneck was not related to processing the context, but in fact had more to do with the amount of forward passes being made to the model.

### Step 3 - Schema-Driven Decoder
- Replaced the flat state machine with `Simple_Decoder`: single-pass prefill for fixed JSON chunks, fast-forwarding once a single function candidate remains, schema-enforced parameter keys/types (with BPE merged closing-quote and JSON-escape handling), function descriptions, and Qwen3's native chat template (`enable_thinking=False`).
- **11/11** valid JSON natively (the previous version sometimes output `\` instead of `\\`, which I sneakily fixed using a regex in the json loader), **11/11** function choice. Prompt 10's regex improved from `.*[aeiouAEIOU].*` to `([aeiouAEIOU])` (it still output `"asterisk"` instead of `"*"` though).


## Conclusions
I was quite surprised with the results of this study. I went into it quite convinced that the KV cache was the main problem (and I suppose it was when running the model from a CPU), but in the end, reducing the amount of forward passes to the model was what actually improved performance the most.

Working on this taught me a lot, not only about working with LLMs, but also about properly benchmarking and comparing results while conducting an ablation study. 10/10, would ablate my work again.
