"""Shared local LLM wrapper with 4-bit Colab T4 support and token accounting."""

from __future__ import annotations

import gc
import inspect
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional

from src.config import ModelConfig


@dataclass
class LLMResponse:
    """Structured LLM generation result with cost/latency metrics."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float


class BaseLLM(ABC):
    """Abstract chat LLM interface shared by all engines."""

    @abstractmethod
    def chat(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> LLMResponse:
        """Generate a response from OpenAI-style chat messages."""

    def unload(self) -> None:
        """Optional hook to release GPU VRAM."""


class LocalQwenLLM(BaseLLM):
    """Local HuggingFace CausalLM (default: Qwen3-8B 4-bit NF4 for Colab T4; supports Qwen3.5)."""

    def __init__(self, config: ModelConfig):
        self.config = config
        self.tokenizer = None
        self.model = None
        self._load()

    def _load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        device = self.config.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.llm_model_name,
            trust_remote_code=True,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        load_kwargs = {
            "trust_remote_code": True,
        }
        if device == "cuda" and self.config.load_in_4bit:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
            load_kwargs["device_map"] = "auto"
        elif device == "cuda":
            load_kwargs["torch_dtype"] = torch.float16
            load_kwargs["device_map"] = "auto"
        else:
            load_kwargs["torch_dtype"] = torch.float32

        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.config.llm_model_name,
                **load_kwargs,
            )
        except ValueError:
            # Fallback for multimodal-native checkpoints such as Qwen3.5-9B
            from transformers import AutoModelForImageTextToText

            self.model = AutoModelForImageTextToText.from_pretrained(
                self.config.llm_model_name,
                **load_kwargs,
            )
        self.model.eval()

    def chat(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> LLMResponse:
        import torch

        t0 = time.perf_counter()
        template_kwargs = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        sig = inspect.signature(self.tokenizer.apply_chat_template)
        if "enable_thinking" in sig.parameters:
            template_kwargs["enable_thinking"] = self.config.enable_thinking

        prompt_text = self.tokenizer.apply_chat_template(messages, **template_kwargs)
        inputs = self.tokenizer(prompt_text, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        prompt_tokens = int(inputs["input_ids"].shape[1])

        max_toks = max_new_tokens or self.config.max_new_tokens
        temp = self.config.temperature if temperature is None else temperature
        do_sample = temp > 0.0

        gen_kwargs = {
            "max_new_tokens": max_toks,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = temp
            gen_kwargs["top_p"] = self.config.top_p

        with torch.no_grad():
            output_ids = self.model.generate(**inputs, **gen_kwargs)

        new_ids = output_ids[0][prompt_tokens:]
        completion_tokens = int(new_ids.shape[0])
        text = self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        # Strip <think>...</think> reasoning traces when present so structured parsers stay clean
        text = re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()
        latency_s = time.perf_counter() - t0

        return LLMResponse(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_s=latency_s,
        )

    def unload(self) -> None:
        import torch

        self.model = None
        self.tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class MockLLM(BaseLLM):
    """Deterministic lightweight LLM for local CPU testing without GPU weights."""

    def __init__(self) -> None:
        self.call_count = 0

    def chat(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> LLMResponse:
        self.call_count += 1
        user_msg = messages[-1]["content"] if messages else ""
        sys_msg = messages[0]["content"] if len(messages) > 1 else ""
        prompt_tokens = max(1, (len(user_msg) + len(sys_msg)) // 2)

        # Wiki compilation prompt
        if "Wiki" in sys_msg and "Markdown" in sys_msg:
            text = (
                "## 临床表现\n典型表现为腰腹部绞痛、血尿或排尿困难。\n\n"
                "## 诊断与鉴别\n结合超声、CT及尿常规明确诊断，注意与急性阑尾炎等鉴别。\n\n"
                "## 检查与治疗建议\n建议行泌尿系B超、尿常规检查；结石较小可多饮水保守排石，必要时体外碎石或手术。\n\n"
                "## 关联词条\n- [[泌尿系感染]]\n- [[前列腺增生]]"
            )
        # Wiki index navigation prompt
        elif "选择最相关" in user_msg or "Wiki目录" in user_msg:
            lines = [ln.strip() for ln in user_msg.splitlines() if ln.strip().startswith("- [")]
            picked = []
            for ln in lines[:2]:
                start = ln.find("(")
                end = ln.find(")")
                if start != -1 and end != -1:
                    picked.append(ln[start + 1 : end])
            text = "\n".join(picked) if picked else "diseases/urology.md"
        # Clinical answer generation prompt
        else:
            # Extract likely disease keyword from context for realistic test output
            disease = "泌尿系结石"
            for candidate in ("肾结石", "输尿管结石", "前列腺增生", "尿路感染", "膀胱癌", "肾囊肿"):
                if candidate in user_msg:
                    disease = candidate
                    break
            text = (
                f"【初步诊断】{disease}\n"
                f"【临床建议】建议完善尿常规、泌尿系超声或CT检查，根据结果在泌尿外科医生指导下规范治疗。\n"
                f"【依据与分析】结合患者主诉及参考临床证据[1]，高度考虑{disease}可能。"
            )

        return LLMResponse(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=max(1, len(text) // 2),
            latency_s=0.01,
        )
