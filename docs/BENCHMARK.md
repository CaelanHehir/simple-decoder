# Benchmark & Ablation Study
Simple decoder was the first project I worked on in my journey to understanding LLMs. It was difficult, but I made a valiant effort, learned a lot, and ended up with a functional finished product. That said, after coming back to it months later I felt the need to improve some things, so here we are.

This file will cover the observations I made regarding performance, and what I did to improve it.


## Setup
- **Model:** `Qwen/Qwen3-0.6B`
- **Dataset:** `data/input/function_calling_tests.json` (11 prompts, 5 functions)
- **Metric:** End-to-end generation time across all 11 prompts (excludes model loading)
- **Device:** CUDA - NVIDIA GeForce RTX 2060 6GB (`float16`, CUDA 12.2) / Intel Core i7-10750H (WSL2 Ubuntu)


## Observations
For the original school project, we were required to use a provided `llm_sdk` wrapper around Hugging Face `transformers`. While it kept the interface simple, a quick look through the code raised two main concerns:
- **No KV cache:** To predict the next token, the model computes internal Key and Value vectors for every token in the sequence so it can attend to past context. Because the wrapper wasn't caching these vectors (`past_key_values`), it had to re-run the entire context through the model from scratch on every single step, instead of only processing the newest token.
- **Tensor conversion:** On every generation step, the SDK was converting the tensor of logits for every token in the model's vocabulary (around 150k elements) into a list, before looping over the list to convert each element to a float (they were already stored as floats). I then needed to loop through this list again to mask unwanted logits in the constrained decoding process.

There were also some issues with my own code:
- **Unnecessary work:** For deterministic parts of the JSON structure (`{"prompt": ..., "name": ` and `, "parameters": `), the loop still had the model generate the content token-by-token instead of autocompleting with the fixed tokens manually.
- **Lax constraints:** Despite the sheer size of the evil state machine I created, it still failed to constrain parameter values to the chosen function's schema.
- **Incomplete context:** Function descriptions from the input file were not being fed into the model, and prompts were being sent as raw text rather than using the model's chat template.

Safe to say, there was some work to be done.


## Ablation Results
| Step | Change | Total Time | Avg / Prompt | Speedup | Valid JSON | Function choice | Content accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | Baseline (`llm_sdk`, no KV cache, Python logit masking) | 57.42s | 5.22s | 1.0x | 11/11 | 11/11 | 10/11 |
| 1 | KV caching | 53.77s | 4.89s | 1.07x | 11/11 | 11/11 | 10/11 |
| 2 | PyTorch tensor masking | 44.85s | 4.08s | 1.28x | 11/11 | 11/11 | 10/11 |
| 3 | Schema-driven decoder | - | - | - | - | - | - |


## Notes

### Step 0 - Baseline
- Output saved in [data/output/function_calls.json](./benchmark_results/baseline/function_calls.json).
- **11/11** valid JSON, **11/11** correct function names and parameter keys.
- **1 semantic miss** on prompt 10 (*"Replace all vowels in 'Programming is fun' with asterisks"*): generated `"regex": ".*[aeiouAEIOU].*"` and `"replacement": "asterisks"` instead of `[aeiouAEIOU]` and `"*"`.

### Step 1 - KV Caching
- Identical output to baseline (`11/11` valid JSON, `11/11` function choice, `10/11` content accuracy).
- Only a **1.07x** speedup (`-3.65s`), showing that on an RTX 2060 the GPU forward pass was not the primary bottleneck — nearly all of the runtime was being spent in pure-Python logit conversion, masking, and `max()` loops.

### Step 2 - PyTorch Tensor Masking & `argmax`
- Identical output (`11/11` valid JSON, `11/11` function choice, `10/11` content accuracy), cutting **8.92s** (`53.77s` → `44.85s`, **1.28x** vs baseline).
- Profiling the model directly revealed the next bottleneck: a 250-token prefill takes only **129.6ms**, whereas single-token decode takes **~78–86ms per forward pass** due to per-step Python/WSL2 CUDA kernel-launch overhead across 28 layers. This makes reducing the total number of forward passes (Step 3) the biggest remaining speedup.
