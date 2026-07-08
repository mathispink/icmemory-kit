# ICMemory-Kit

**Mechanistic interpretability for long-context memory experiments — on a single GPU for mid-size models.**

Many memory experiments share one shape: a **long encoding phase**, then
**many short retrieval phases**. ICMemory-Kit exploits that: encode
the long context **once**, reuse its prefix cache for every probe,
extraction, and causal intervention. Result: long-context (100k+ tokens)
interpretability on **8B–70B models, unquantized, on one H100/H200**.

📄 **Paper (ICML 2026):**
[Temporal Context Reinstatement Drives Episodic-Like Order Memory in Long-Context Language Models](https://openreview.net/forum?id=sycSMgogxM)

🗓 **Code release: August 2026** — ⭐ star or watch to get notified.
*(Preview: API subject to change.)*

---

## At a glance

- ♻️ **Prefix-cache reuse** across prompts — forward passes,
  generation, extraction, patching, continuation scoring
- 🧩 **Chunked prefill + configurable offloading** — 70B,
  long context, no quantization, single GPU
- 🎯 **Exact token spans** resolved from prompt substrings
- 🔬 **Span- & component-targeted extraction** of activations and
  attention (incl. pre-concat head representations)
- 🧪 **Targeted causal interventions** 
- ⚡ **Hugging Face + SDPA**, incl. **hybrid models**
  (Gemma4, Qwen3.5)

**vs. TransformerLens / nnsight / pyvene:** those are general-purpose;
ICMemory-Kit is built specifically for the *encode-once, query-many* regime: prefix
reuse is a first-class citizen, and it also runs hybrid models at
practical speed and memory on one GPU.

---

## 60-second tour

*Which attention heads retrieve the relevant past event when a model
answers an entity-state question about a long event log?*

```python
event_log = load_text("research_station_log.txt")

questions = [
    "Question: Where is the blue sample now?",
    "Question: Who last handled the red notebook?",
    "Question: Is the green vial in Cold Storage?",
]

prompts = [event_log + "\n\n" + q for q in questions]
```

**Resolve exact token spans** for each queried entity:

```python
from icmemory import (
    PromptSubstringSpec,
    resolve_prompt_substring_spans,
)

entities = ["blue sample", "red notebook", "green vial"]

spans = [
    resolve_prompt_substring_spans(
        prompt,
        tokenizer,
        [PromptSubstringSpec(e, occurrence="last")],
        boundary_mode="strict",
    )[0][0]
    for prompt, e in zip(prompts, entities)
]
```

**Prefill the log once, probe many times** — extracting attention and
representations at a targeted head during each suffix run:

```python
from icmemory import PrefixCacheManager

component = "14/attn/3"

with PrefixCacheManager(
    model,
    extract_attention=True,
    extract_representations=True,
    chunked_prefill=4096,
) as cache:
    # Cache the long shared event log ONCE.
    model(**tokenizer(
        event_log, return_tensors="pt"
    ).to(device))

    outputs = []
    for prompt, span in zip(prompts, spans):
        out = model(
            **tokenizer(
                prompt, return_tensors="pt"
            ).to(device),
            extract_attention=True,
            extract_attention_components=[component],
            extract_attention_spans=[span],
            attention_aggregate="mean",
            extract_representations=True,
            extract_representations_components=[
                component
            ],
            extract_representations_spans=[span],
            extract_representations_aggregate="mean",
        )
        outputs.append(out)
```

Now ask: does the head attend to the **most recent** mention or to
**stale** ones? Do representations cluster by **current state**? Is
**recency** linearly decodable?

**Then test causally** — patch or ablate the candidate head on
behavioral prompts, reusing the same cached prefix:

```python
from icmemory import patching

with PrefixCacheManager(model) as cache:
    model(**tokenizer(
        event_log, return_tensors="pt"
    ).to(device))

    baseline = model(**tokenizer(
        behavior_prompt, return_tensors="pt"
    ).to(device))

    with patching(
        model,
        spans=[target_span],
        components=[component],
        attn_mode="zeros",
        cache=cache.prefix_cache,
        audit=True,
    ):
        patched = model(**tokenizer(
            behavior_prompt, return_tensors="pt"
        ).to(device))
```

One workflow, one prefill: **spans → extraction → analysis →
causal test.**

---

<details>
<summary><b>Planned examples</b> (click to expand)</summary>

- splitting rendered chat prompts into shared prefixes and suffixes
- reusing prefix caches for forward passes and generation
- extracting activations and attention for exact token spans
- capturing pre-concat attention-head representations
- targeted causal interventions
- chunked prefill for very long contexts
- scoring packed continuations against a shared prefix cache
- extraction from hybrid sequence models

</details>

## Citation

```bibtex
@inproceedings{
pink2026temporal,
title={Temporal Context Reinstatement Drives Episodic-Like Order Memory in Long-Context Language Models},
author={Mathis Pink and Vy A. Vo and Qinyuan Wu and Jianing Mu and Javier S. Turek and Uri Hasson and Kenneth A. Norman and Sebastian Michelmann and Alexander Huth and Mariya Toneva},
booktitle={Forty-third International Conference on Machine Learning},
year={2026},
url={https://openreview.net/forum?id=sycSMgogxM}
}
```

## License

MIT
