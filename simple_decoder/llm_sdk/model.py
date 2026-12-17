import torch
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, Cache,
    PreTrainedModel, PreTrainedTokenizerBase, logging,
)


logging.set_verbosity_error()  # type: ignore[no-untyped-call]


class Small_Language_Model:
    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-0.6B",
        *,
        device: str | None = None,
        dtype: torch.dtype | None = None,
        trust_remote_code: bool = True,
    ) -> None:
        self._model_name = model_name

        # Auto-select device with priority: mps > cuda > cpu
        if device is None:
            if torch.backends.mps.is_available():
                device = "mps"
            elif torch.cuda.is_available():
                device = "cuda"
            else:
                device = "cpu"
        self._device = torch.device(device)

        # Use float16 on GPUs to save VRAM
        if dtype is None:
            dtype = (torch.float16
                     if self._device.type in ("cuda", "mps")
                     else torch.float32)
        self._dtype = dtype

        # Load tokenizer & model
        self._tokenizer: PreTrainedTokenizerBase = (
            AutoTokenizer.from_pretrained(
                model_name, trust_remote_code=trust_remote_code))

        # Set padding token if it is not defined
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token_id = self._tokenizer.eos_token_id

        # Load the model weights into memory
        self._model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=self._dtype,
            trust_remote_code=trust_remote_code)
        torch.nn.Module.to(self._model, device=self._device)
        torch.nn.Module.eval(self._model)

        # Switch to inference-only mode
        for p in self._model.parameters():
            p.requires_grad = False

    def encode(self, text: str) -> torch.Tensor:
        """Tokenise *text* and return a 2-D tensor on the target device."""
        ids = self._tokenizer.encode(text, add_special_tokens=False)
        return torch.tensor([ids], device=self._device, dtype=torch.long)

    def decode(self, ids: torch.Tensor | list[int]) -> str:
        """Convert tensor or token list into readable text."""
        token_ids: list[int] = (ids.flatten().tolist()
                                if isinstance(ids, torch.Tensor)
                                else ids)
        return str(self._tokenizer.decode(token_ids, skip_special_tokens=True))

    def get_logits(self,
                   input_ids: list[int],
                   past_key_values: Cache | None
                   ) -> tuple[torch.Tensor, Cache]:
        input_tensor = torch.tensor([input_ids], device=self._device,
                                    dtype=torch.long)
        with torch.no_grad():
            out = self._model(input_ids=input_tensor,
                              past_key_values=past_key_values,
                              use_cache=True)
        # Get logits for the last token in the sequence for the batch
        return out.logits[0, -1], out.past_key_values

    def format_context(self, system_prompt: str, user_prompt: str) -> str:
        messages = [{"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}]
        formatted = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False)

        return str(formatted)

    def get_decoded_vocab(self) -> dict[int, str]:
        raw_vocab = self._tokenizer.get_vocab()
        special_ids = set(self._tokenizer.all_special_ids)

        vocab: dict[int, str] = {}
        for raw_token, token_id in raw_vocab.items():
            if token_id not in special_ids:
                vocab[token_id] = self._tokenizer.convert_tokens_to_string(
                    [raw_token])

        return vocab
