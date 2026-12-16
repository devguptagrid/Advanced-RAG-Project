"""Load a Hugging Face instruction model and generate text locally."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig


DEFAULT_GENERATION_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


class HuggingFaceTextGenerator:
    """Reuse a tokenizer and instruction model across generation requests."""

    def __init__(
        self,
        model_name: str = DEFAULT_GENERATION_MODEL,
        *,
        device: str = "cpu",
        local_files_only: bool = False,
    ) -> None:
        self._tokenizer = AutoTokenizer.from_pretrained(
            model_name, local_files_only=local_files_only
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype="auto", local_files_only=local_files_only
        ).to(device)
        self._model.eval()

    @torch.inference_mode()
    def generate(self, prompt: str, *, max_new_tokens: int = 128) -> str:
        """Return only the generated reply, without the input prompt."""
        if not prompt.strip():
            raise ValueError("Generation prompt must contain text.")
        if max_new_tokens < 1:
            raise ValueError("Maximum new tokens must be at least 1.")

        inputs = self._tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self._model.device)
        config = GenerationConfig(
            max_new_tokens=max_new_tokens,
            do_sample=False,
            # Override the checkpoint's sampling settings for greedy decoding.
            temperature=1.0,
            top_p=1.0,
            top_k=50,
            eos_token_id=self._model.generation_config.eos_token_id,
            pad_token_id=self._tokenizer.pad_token_id,
        )
        output = self._model.generate(**inputs, generation_config=config)
        reply = output[0, inputs["input_ids"].shape[1]:]
        return self._tokenizer.decode(reply, skip_special_tokens=True).strip()
