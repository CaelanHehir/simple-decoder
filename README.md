# Simple Decoder

Constrained decoding pipeline for forcing a small local LLM (`Qwen/Qwen3-0.6B`) to emit valid JSON function calls at the token level. Logit masking enforces the JSON template and valid function names, while brace-depth tracking handles parameter values.

## Quickstart

**Prerequisites:** Python 3.12 and `uv`.

```bash
make install
make run
```

This opens an interactive CLI where you can generate function calls from the input prompts, adjust flags (`--functions_definition`, `--input`, `--output`, `--verbose`), and view the generated JSON output. Run `make lint` to check formatting and types (`flake8` + `mypy --strict`).

---

## Introduction
Arthur C. Clarke once said that any sufficiently advanced technology is indistinguishable from magic, and while he may not have lived to see the day that our society would be overrun over by incomprehensible machine entities, I am witnessing it happen in real time and can confirm that he was on to something.

These days, people all over the world are using AI for their day to day tasks, growing more and more dependant on this new technology. Some even believe they've built an emotional or romantic connection with ChatGPT, which, to those who know anything about Language Models, clearly shows the disconnect between how the technology actually works, and how the average person perceives it.

Despite how it may seem, LLMs do not run on rainbows and fairy dust, but rather on probabilities, and throughout this project we learn how to influence these probabilities to constrain the model to a specific output.




# Description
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




# Instructions
Running this project requires manipulating a lot of environment variables, but luckily for you I made sure to handle this in the Makefile.

### Make Install
The first step is to make sure you are in the root folder of the project. Once there, you can run the command "make install". This will set up a virtual environment with all the dependencies installed.

```console
 $ make install
Initializing project environment:
Creating virtual environment...
Virtual environment setup complete

Installing dependencies...
All dependencies successfully installed

Project can now be run safely!
```

If an error occurs, it is likely because you ran out of space on your machine, or because your computer does not have the correct version of Python installed.

### Make Lint
Now that the venv is set up, you can run "make lint" to verify the source code. More specifically, this target will run two linters: Flake8, and Mypy. Flake8 makes sure the code is formatted properly and has correct syntax, while Mypy is a type checker that verifies the type hints are consistent.

```console
 $ make lint
Verifying project source code:
Running flake8...
No norm errors found

Running mypy...
No typing errors found

Success: no errors found in source code!
```

Hopefully no errors occur here as that would mean there are mistakes in the final version of the project... Fingers crossed.

### Make Run
Once that's done, we can get onto the fun part: running the program! To do this, simply run the command "make run" and follow the instructions within the program :)

```console
 $ make run
```

Example output:
```console
=== Simple Decoder ===

Menu:
1. Generate responses
2. Modify flags
3. Read output file
0. Exit



Output generated successfully

> 1
```

### Make Clean
You can run "make clean" to delete the virtual environment, the caches, and any other redundant files or folders.

```console
 $ make clean
Initiating cleanup operation...
 - Removed directory 'src/__pycache__'
 - Removed directory '.venv'
 - Removed directory '.mypy_cache'

Cleanup complete!
```

### Make Cache_clean
Finally, you can delete the caches created by uv and huggingface using the cache_clean target.

```console
 % make cache_clean
Initiating cache cleanup operation...
Deleting .uv_cache, .hf_cache

Cache cleanup complete!
```




# Project Overview
As mentioned previously, the goal for this project is to constrain the model's output to a json format. To do so, there is a very fittingly named technique that we can use: **Constrained Decoding**.

## Algorithm Explanation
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

Looking at these examples, we can see that a large section of the output is entirely deterministic, as it always contains the exact same pattern: `{"prompt": "<given prompt>", "name": `. Going further, we can actually separate the output into 5 different stages:
```console
Full output: {"prompt": "<given prompt>", "name": "<existing function name>", "parameters": {keys: values}}

START: {"prompt": "<given prompt>", "name": 
NAME_VALUE = "<existing function name>"
PARAMETER_KEY = , "parameters":
PARAMETER_VALUE = {keys: values}
END = }
```

Using this, we can not only keep track of where we are in the generation, but it can also serve as a template for what can be generated during each stage.


### Start
This is the easiest part. All we need to do here is encode the prompt template and store it inside a structure, and force the model follow this template while generating. By doing this, we guarantee correct generation up until the name value.

### Name Value
This is where things get interesting. We want the model to choose from the existing function names, but we are not allowed to make this choice ourselves, as that would be cheating. What we can do though, is encode each of the function names, add each result to a list, and have the model choose the next tokens out of that list. I then added in a safeguard to make sure the model can't mix two different function names together, and it worked perfectly.

### Parameter Key
Here we do the exact same thing as we did in the Start stage. The content is predetermined, so we can store the encoded tokens and force the model to use them for this part.

### Parameter Value
We can't be too heavy handed for this part, as we are not allowed to pre-compute the correct content for the model. All I do here is guarantee an opening brace, and at least one intermediate token before a closing brace. The model is smart enough to follow the correct format by itself for this part, and guaranteeing 100% correct content goes beyond the scope of constrained decoding. In other words, it's not our problem.

### End
At this point we're almost done, and all that's left here is to make sure the closing brace has been added. The model will sometimes do this itself in the Parameter Value stage by adding two braces simultaneously, but if it didn't, we force the model to add it in here. Once that's done, we stop the generation loop and return the output

And that's it! For each prompt we follow these steps and add the result to a list. Once we have a response to each prompt, we simply write the whole thing to our output file.



## Design Choices
I figured that giving the model some context for what it's meant to do would help produce the desired output, so I wrote some instructions that I add onto each prompt before passing it into the generation algorithm. Essentially, it just tells the model to generate a JSON object and what it should contain.

To track generation progress, I use an Enum defining each different stage. This Enum is contained inside a class along with a long list of useful information:
```python
class Stage(Enum):
    TEMPLATE = 1
    NAME_VALUE = 2
    PARAMETERS_KEY = 3
    PARAMETERS_VALUE = 4
    DONE = 5


class Gen_State(BaseModel):
    stage: Stage = Stage.TEMPLATE
    context_ids: list[int]
    tokenized_functions: list[list[int]] = Field(default_factory=list)
    template_ids: list[int] = Field(default_factory=list)
    chosen_function_tokens: list[int] = Field(default_factory=list)
    chosen_function: str | None = None
    index: int = 0
    template_pos: int = 0
    name_pos: int = 0
    function_candidate_indexes: list[int] = Field(default_factory=list)
    param_key_pos: int = 0
    param_key_tokens: list[int] = Field(default_factory=list)
    param_value_pos: int = 0
    depth: int = 1
    in_string: bool = False
    escape: bool = False
```

While unsightly, it gets the job done... I also just couldn't be bothered to improve it further once I had a working end product so we're stuck with it now.



## Performance Analysis
Throughout the testing period, the final solution was able to guarantee a valid output every time. However, the content of the created JSON object was not always 100% correct. It sometimes uses integers when the given function requires a float (1 instead of 1.0), and occasionally makes up non-existant keys to add into the parameter values.

Luckily, verifying that the object's content is correct is beyond the scope of this project, and the accuracy for function selection and argument extraction is flawless, which is enough for this project.



## Challenges Faced
As it turns out, the logistics of this project made it quite difficult to work on.

Firstly, running the project under tight local storage constraints was a challenge. There are around 6GB of dependencies and model weights to install, so to keep things self-contained and easy to move to a temporary partition, I configured the Makefile to place the `uv` and `huggingface` caches at the repository root instead of the system cache directory.

This way, I was able to install the dependencies and start working on the project, only to be met with a plight I didn't think I'd ever have to deal with as a proud member of the gen Z community: ***long loading times.***

To my absolute dismay, and despite my attempts at optimization, running the model locally on CPU takes quite a long time, which made updating the project and running tests on its output extremely tedious. Unlike the previous issue, I was not able to find a solution to this.

That aside, I also struggled with understanding what was required of me for this project, and how to go about implementing a solution. There was a lot of new information to absorb, so it took me a few days to even start working on it. That said, learning about how language models work was fun and rewarding, so it was worth the struggle.



## Testing Strategy
There are not a hundred different ways to test the program here. I ran it with the default function definitions as well as custom function definitions, tried invalid input files, and prompts with no corresponding function. While the accuracy drops for some of these tests, the program never crashes.



## Example Usage
Launching the program leads to a menu where the user can choose to generate responses to the selected prompt file.
![Menu image](./data/screenshots/menu.png)

After launching the generation and waiting for the output, it will save the results to the output file. The user can open the file to see the responses, or view them directly from the terminal.
![Menu image](./data/screenshots/success.png)

The output will look something like this:
```json
[
    {
        "prompt": "What is the sum of 2 and 3?",
        "name": "fn_add_numbers",
        "parameters": {
            "a": 2,
            "b": 3
        }
    },
    {
        "prompt": "What is the sum of 265 and 345?",
        "name": "fn_add_numbers",
        "parameters": {
            "a": 265,
            "b": 345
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
        "prompt": "Greet john",
        "name": "fn_greet",
        "parameters": {
            "name": "john"
        }
    },
    [...]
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
```



# Resources
[LLM Text Generation info](medium.com/@javaid.nabi/all-you-need-to-know-about-llm-text-generation-03b138e0ed19)

[Constrained Decoding explanation](https://www.aidancooper.co.uk/constrained-decoding/)

[Huggingface tutorial for refence](https://huggingface.co/docs/transformers/en/llm_tutorial)

## AI
Understanding what was required of me for this project and how to accomplish each task was more difficult than usual, so I used AI to help me break the project down into smaller, more achievable parts.
