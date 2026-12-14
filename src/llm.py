"""Load an open-weights LLM in 4-bit, generate greedily, free the GPU afterwards."""
import gc
import time

from . import config


class LLM:
    def __init__(self, key, hf_id=None):
        self.key = key
        self.hf_id = hf_id or config.MODELS[key]
        self.model = None
        self.tok = None

    def load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.float16,
                                 bnb_4bit_use_double_quant=True)
        self.tok = AutoTokenizer.from_pretrained(self.hf_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.hf_id, quantization_config=bnb, device_map="auto",
            torch_dtype=torch.float16, low_cpu_mem_usage=True)
        self.model.eval()
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = self.tok.eos_token_id
        return self

    def _chat_text(self, prompt):
        """Single user turn. Falls back to the Mistral [INST] format if no template."""
        try:
            if getattr(self.tok, "chat_template", None):
                return self.tok.apply_chat_template(
                    [{"role": "user", "content": prompt}], tokenize=False,
                    add_generation_prompt=True)
        except Exception:
            pass
        return f"<s>[INST] {prompt} [/INST]"

    def generate(self, prompt, max_new_tokens=config.MAX_NEW_TOKENS):
        import torch
        text = self._chat_text(prompt)
        inputs = self.tok(text, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        eos = [self.tok.eos_token_id]
        gen_eos = self.model.generation_config.eos_token_id   # the model's own stop tokens
        eos += gen_eos if isinstance(gen_eos, list) else ([gen_eos] if gen_eos is not None else [])
        eot = self.tok.convert_tokens_to_ids("<|eot_id|>")      # Llama-3 end-of-turn
        if isinstance(eot, int) and eot >= 0 and eot != self.tok.unk_token_id:
            eos.append(eot)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                      eos_token_id=eos, pad_token_id=self.tok.pad_token_id)
        secs = time.time() - t0
        new = out[0][inputs["input_ids"].shape[1]:]
        return {
            "text": self.tok.decode(new, skip_special_tokens=True).strip(),
            "seconds": round(secs, 2),
            "new_tokens": int(new.shape[0]),
            "prompt_tokens": int(inputs["input_ids"].shape[1]),
            "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        }

    def unload(self, purge_cache=False):
        import torch
        del self.model, self.tok
        self.model = self.tok = None
        gc.collect()
        torch.cuda.empty_cache()
        if purge_cache:                 # free Colab disk (~15 GB per 8B model)
            try:
                from huggingface_hub import scan_cache_dir
                info = scan_cache_dir()
                revs = [r.commit_hash for repo in info.repos if repo.repo_id == self.hf_id
                        for r in repo.revisions]
                if revs:
                    info.delete_revisions(*revs).execute()
            except Exception as e:
                print("cache purge skipped:", e)
