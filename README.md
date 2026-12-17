# Simple Decoder
Constrained decoding pipeline for forcing a small local LLM (`Qwen/Qwen3-0.6B`) to emit valid JSON function calls at the token level. Logit masking enforces the JSON template, as well as valid function names & parameters.

## Quickstart
**Prerequisites:** Python 3.12 and `uv`.

```bash
make install
make run
```

This runs the program with the default flags. You can use `make run-interactive` to open an interactive CLI where you can easily adjust flags (function_definitions, input, output, verbose), before running the response generation. For linting, `make lint` is available to check formatting and types (flake8 + mypy).

---

## Introduction
Arthur C. Clarke once said that any sufficiently advanced technology is indistinguishable from magic, and while he may not have lived to see the day that our society would be overrun over by incomprehensible machine entities, I am witnessing it happen in real time and can confirm that he was on to something.

These days, people all over the world are using AI for their day to day tasks, growing more and more dependant on this new technology. Some even believe they've built an emotional or romantic connection with ChatGPT, which, to those who know anything about Language Models, clearly shows the disconnect between how the technology actually works, and how the average person perceives it.

Despite how it may seem, LLMs do not run on rainbows and fairy dust, but rather on probabilities, and throughout this project we learn how to influence these probabilities to constrain the model to a specific output.




## Description
Simple Decoder is about influencing probabilities, but what does this mean in practice? Fret not, because after spending a few days bashing my head against my computer screen, I have found the answer.

**Large Language Models** do not understand words, despite what the name might suggest. Instead, they convert words and symbols into **tokens**. A **token** is simply a number that corresponds to a word, or a part of a word, or a symbol, or multiple symbols. For example:
```bash
Input: "Hello!"

Hell -> Token 135256
o -> Token 514
! -> Token 0

After tokenization: 135256, 514, 0
```

When you "send a message" to ChatGPT, it gets added to the end of its *context*, and the whole thing is converted into tokens. Then, it goes through the list of current tokens, and calculates a score for every token in its dictionary based on how likely it is to follow the current *context*. This score is called a **logit**. The model will then choose from the highest scoring tokens, and add one to the current context. For example, if we have the context "`Hello, my`", the model might decide that the most likely word to follow this context is "`name`", so it will be added to the end, resulting in "`Hello, my name`". This process will then be repeated until it detects that a full response is generated.
```bash
Step 1:
Context: "Hello, my"
Most probable token: "name"

Step 2:
Context: "Hello, my name"
Most probable token: "is"

...

Step 9:
Context: "Hello, my name is John, nice to meet you!"
```

That's all well and good, but problems arise when you want the model to follow a specific format. Let's say you want to give the model dish names, and you want it to only output ingredients for the given dishes:
```bash
Input: "Crepe"
Desired output: "Flour, eggs, milk, butter"
```

In practice, the model will usually add unwanted fluff to its response. Instead of simply giving the list of ingredients, a possible output could be: 
```bash
Input: "Crepe"
Desired output: "Flour, eggs, milk, butter"
Model output: "The ingredients needed to make a crepe are: Flour, eggs, milk, and butter. First, whisk eggs and milk in a large mixing bowl. Add flower and melted butter, and continue mixing until the batter is smooth. Then pour the batter evenly into a lightly heated pan..."
```

As you can see, language models are like serial overachievers who always end up doing too much, so we need to intervene in the token generation process if we want it to follow specific rules. Right after where the model calculates the probabilities for the next token, we can look through them and see which tokens would be valid for our desired output, and which would not. We then modify the score for the unwanted tokens, setting them to - $\infty$. This way, the undesired tokens will never be chosen by the model, and we guarantee a valid output.

For this project, the desired format is a valid json object containing the given prompt, the name of a function to call, and what parameters to call it with, which should look something like this:
```json
{
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {"a": 2, "b": 3}
}
```

The function definitions are provided to the model, and its job is to choose the correct one based on the prompts we send it.




## Instructions
Running this project requires manipulating a lot of environment variables, but luckily for you I made sure to handle this in the Makefile.


### Make Install
The first step is to make sure you are in the root folder of the project. Once there, you can run `make install` (which runs `uv sync`). This will set up a virtual environment with all the dependencies installed.

If an error occurs, it is likely because you ran out of space on your machine because of `torch`, or because your computer does not have the correct version of Python installed.


### Make Lint
Now that the venv is set up, you can run "make lint" to verify the source code. More specifically, this target will run two linters: Flake8, and Mypy. Flake8 makes sure the code is formatted properly and has correct syntax, while Mypy is a type checker that verifies the type hints are consistent.

Hopefully no errors occur here as that would mean there are mistakes in the final version of the project... Fingers crossed.


### Make Run
Once that's done, we can get onto the fun part: running the program! Running `make run` executes the decoder directly with the default flags and writes the results to the output file.

If you'd prefer the interactive menu, run `make run-interactive` and follow the instructions within the program :)


### Make Clean
You can run "make clean" to delete the virtual environment, the caches, and any other redundant files or folders.


### Make Cache_clean
Finally, you can delete the cache created by huggingface using the cache_clean target.

```console
 % make cache_clean
Initiating cache cleanup operation...
Deleting .hf_cache

Cache cleanup complete!
```




## Project Details
As mentioned previously, the goal for this project is to constrain the model's output to a json format. To do so, there is a very fittingly named technique that we can use: **Constrained Decoding**.

### Algorithm Explanation
In simple terms, **Constrained Decoding** refers to the process of overseeing a language model's generation at the token level. In simpler terms, it involves looking at the current context, selecting a few tokens that could follow it while respecting our desired format, and forcing the model to choose from those selected tokens. In this section, we'll go over exactly how I achieved this.

First of all, we need to know what format the desired format should follow. Here are some examples:
```json
Prompt: What is the sum of 2 and 3?

Output:
{
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {"a": 2, "b": 3}
}

Prompt: Greet Shrek

Output:
{
    "prompt": "Greet Shrek",
    "name": "fn_greet",
    "parameters": {"name": "Shrek"}
}
```

Looking at these examples, we can see that a large section of the output is entirely deterministic, as it always contains the exact same pattern: `{"prompt": "<given prompt>", "name": "`. Going further, we can actually separate the output into 4 stages:
```console
Full output: {"prompt": "<given prompt>", "name": "<existing function name>", "parameters": {keys: values}}

START = {"prompt": "<given prompt>", "name": "
NAME_VALUE = <existing function name>"
PARAMETERS = , "parameters": {keys: values}
END = }
```

Using this, we can not only keep track of where we are in the generation, but it can also serve as a template for what can be generated during each stage.


#### Start
This is the easiest part. Since the prefix `{"prompt": "<given prompt>", "name": "` is completely deterministic, we feed it into the model in a single pass instead of generating it token-by-token. By doing this, we guarantee correct generation up until the name value while saving forward passes.

#### Name Value
This is where things get interesting. We want the model to choose from the existing function names, but we are not allowed to make this choice ourselves, as that would be cheating. What we can do though, is encode each of the function names, add each result to a list, and have the model choose the next tokens out of that list. Candidates that don't match the chosen token are filtered out so the model can't mix two function names together, and once only a single candidate remains, the rest of its tokens are fast-forwarded in one pass.

#### Parameter Keys & Values
Once the function is chosen, we know its exact parameter schema. For each parameter, we feed the deterministic key (e.g. `, "parameters": {"a": `) into the model in a single pass, then constrain the value based on its expected type (`string`, `number`, `integer`, or `boolean`) using token-level masking.

#### End
Once all parameters for the chosen function have been generated, the final JSON object is assembled, validated with Pydantic, and added to the results list. Once we have a response for each prompt, we write everything to our output file.



### Design Choices
I figured that giving the model some context for what it's meant to do would help produce the desired output, so I pass a system prompt containing the instructions and function schemas (including descriptions) using the model's native chat template (`enable_thinking=False`).

The decoding loop is handled by `Simple_Decoder` (`simple_decoder/generation.py`). At startup, it pre-categorizes the model's vocabulary into allowed token sets (digits, punctuation, valid JSON string chunks, and BPE closing-quote tokens) so masking at generation time is just indexing directly into the PyTorch logits tensor. It also reuses the model's KV cache (`past_key_values`) across steps to avoid recomputing the full context on every token.



### Performance Analysis
Throughout testing, the solution guarantees valid JSON output, correct function selection, and valid schema keys every time. Semantic accuracy on the 11-prompt test set is 10/11 (on prompt 10, the model picks the right function and regex but writes `"asterisk"` instead of `"*"`).

For full timings and the optimization breakdown (KV caching, tensor masking, and the schema-driven rewrite), see [docs/BENCHMARK.md](./docs/BENCHMARK.md).



### Challenges Faced
As it turns out, the logistics of this project made it quite difficult to work on.

Firstly, running the project under tight local storage constraints was a challenge. There are around 6GB of dependencies and model weights to install, so to keep things self-contained and easy to move to a temporary partition, I configured the Makefile to place the `huggingface` cache (`.hf_cache`) at the repository root instead of the system cache directory.

This way, I was able to install the dependencies and start working on the project, only to be met with a plight I didn't think I'd ever have to deal with as a proud member of the gen Z community: ***long loading times.***

Originally, running the model locally on CPU took over 17 minutes for the 11 test prompts, which made iterating extremely tedious. Coming back to the project later with KV caching, tensor-native masking, and single-pass prefills brought that down to ~40s on CPU (and ~11.6s on GPU)—details in [docs/BENCHMARK.md](./docs/BENCHMARK.md).

That aside, I also struggled with understanding what was required of me for this project, and how to go about implementing a solution. There was a lot of new information to absorb, so it took me a few days to even start working on it. That said, learning about how language models work was fun and rewarding, so it was worth the struggle.



### Testing Strategy
On top of end-to-end runs with default and custom function definitions, invalid input files, and unmatched prompts, the repo includes a `pytest` unit test suite (`make test`) using a lightweight mock model so the decoding logic, logit masking, escape handling, and JSON I/O can be verified without downloading model weights.



### Example Usage
Running `make run` generates responses directly, or `make run-interactive` opens a menu where you can adjust flags and view the output file from the terminal.

The output will look something like this:
```json
{
    "metadata": {
        "total_time_s": 11.575,
        "num_prompts": 11
    },
    "results": [
        {
            "prompt": "What is the sum of 2 and 3?",
            "name": "fn_add_numbers",
            "parameters": {
                "a": 2,
                "b": 3
            }
        },
        {
            "prompt": "Greet shrek",
            "name": "fn_greet",
            "parameters": {
                "name": "shrek"
            }
        },
        {
            "prompt": "Substitute the word 'cat' with 'dog' in 'The cat sat on the mat with another cat'",
            "name": "fn_substitute_string_with_regex",
            "parameters": {
                "source_string": "The cat sat on the mat with another cat",
                "regex": "cat",
                "replacement": "dog"
            }
        }
    ]
}
```



## Resources
[LLM Text Generation info](https://medium.com/@javaid.nabi/all-you-need-to-know-about-llm-text-generation-03b138e0ed19)

[Constrained Decoding explanation](https://www.aidancooper.co.uk/constrained-decoding/)

[Huggingface tutorial for refence](https://huggingface.co/docs/transformers/en/llm_tutorial)

### AI
Understanding what was required of me for this project and how to accomplish each task was more difficult than usual, so I used AI to help me break the project down into smaller, more achievable parts.
