<p align="center">
  <img src="assets/occ-full.png" width="300"/>
</p>

<p align="center">
  <a href="assets/score_vs_model_size.png"><img src="assets/score_vs_model_size.png" width="840" alt="Average benchmark score versus total model parameters and versus reasoning and answer tokens per response."/></a>
</p>

<p align="center">
  🤗 <a href="https://huggingface.co/collections/occ-ai/occ-rag-6a1985edcff89db09aef719c"><b>Hugging Face</b></a> &nbsp;|&nbsp;
  <a href="https://huggingface.co/occ-ai/OCC-RAG-2B"><b>OCC-RAG-2B</b></a> &nbsp;|&nbsp;
  <a href="https://huggingface.co/occ-ai/OCC-RAG-2B-GGUF"><b>GGUF</b></a> &nbsp;|&nbsp;
  📄 <a href="https://arxiv.org/abs/2606.00683"><b>Technical Report</b></a> &nbsp;|&nbsp;
  ☁️ <a href="https://cloud.ru/products/evolution-ml-inference"><b>Cloud</b></a>
</p>

# OCC-RAG: Optimal Cognitive Core for Faithful Question Answering

**OCC-RAG** is a family of small language models specialized for **faithful, context-grounded question answering**. Given a question and a set of sources, the model produces a structured reasoning trace with explicit source citations, decides whether the context supports an answer, and either answers from the context or abstains.

**OCC-RAG-2B** builds on OCC’s Qwen3.5-2B-Unloop. It returns a JSON object with the answer and the IDs of the passages that support it. Across seven tasks covering multi-hop reasoning, financial QA and faithfulness to context, it averages **65.2**, ahead of Qwen3.5-4B (61.1) and Qwen3.5-9B (61.4), and close to Qwen3.8-27B (66.1).

## News

- **2026-11** — OCC-RAG-2B adds structured JSON answers and citations over retrieved documents. [Model card](https://huggingface.co/occ-ai/OCC-RAG-2B) · [GGUF files](https://huggingface.co/occ-ai/OCC-RAG-2B-GGUF#files)
- **2026-10** — Our paper, “Trust the Context, Not the Weights: Faithful Multi-Hop QA via Synthetic Mid-Training,” was accepted to the EMNLP 2026 System Demonstrations track and is now published in the [conference proceedings](https://aclanthology.org/2026.emnlp-demos.47/).
- **2026-06-09** — GGUF versions of both OCC-RAG models are now available on Hugging Face for local inference with llama.cpp. [OCC-RAG-0.6B-GGUF](https://huggingface.co/occ-ai/OCC-RAG-0.6B-GGUF) · [OCC-RAG-1.7B-GGUF](https://huggingface.co/occ-ai/OCC-RAG-1.7B-GGUF)
- **2026-06-05** — ONNX versions of both OCC-RAG models are now available on Hugging Face for in-browser inference with Transformers.js and WebGPU. [OCC-RAG-0.6B-ONNX](https://huggingface.co/occ-ai/OCC-RAG-0.6B-ONNX) · [OCC-RAG-1.7B-ONNX](https://huggingface.co/occ-ai/OCC-RAG-1.7B-ONNX)
- **2026-06-03** — We release **OCC-RAG-0.6B** and **OCC-RAG-1.7B**, our first models for faithful question answering over documents. Both are now available on [Hugging Face](https://huggingface.co/collections/occ-ai/occ-rag).

## Key Features

- **Faithful by design** — OCC-RAG-2B follows the supplied passages even when they contradict a familiar fact.
- **Citations you can use** — Each answer includes a short answer, a fuller explanation and one-based source IDs. When evidence is missing, the model can return `UNANSWERABLE` with an empty source list.
- **Compact reasoning** — OCC-RAG-2B averages **468 tokens** for reasoning and answer combined across the seven tasks below. Qwen3.5-2B in thinking mode averages **4,281**.

## Model Zoo

| Model | HuggingFace | Params | Base |
|---|---|---|---|
| **OCC-RAG-2B** | [Model card](https://huggingface.co/occ-ai/OCC-RAG-2B) · [GGUF](https://huggingface.co/occ-ai/OCC-RAG-2B-GGUF) | 2B | [occ-ai/Qwen3.5-2B-Unloop](https://huggingface.co/occ-ai/Qwen3.5-2B-Unloop) |
| OCC-RAG-0.6B | [🤗 occ-ai/OCC-RAG-0.6B](https://huggingface.co/occ-ai/OCC-RAG-0.6B) | 0.6B | [Qwen/Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) |
| OCC-RAG-1.7B | [🤗 occ-ai/OCC-RAG-1.7B](https://huggingface.co/occ-ai/OCC-RAG-1.7B) | 1.7B | [Qwen/Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base) |

## Performance

### OCC-RAG-2B

The table averages seven tasks. The score plot above uses the technical report’s eight-task comparison, which also includes HotpotQA.

<div align="center">

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Benchmark</th>
      <th>OCC&#8209;RAG</th><th colspan="3">Qwen3.5</th><th>Qwen3.6</th><th>Qwen3.8</th>
    </tr>
    <tr>
      <th>2B</th><th>2B</th><th>4B</th><th>9B</th><th>35B&#8209;A3B</th><th>27B</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><strong>MuSiQue</strong><br>Answerable</td>
      <td align="center">52.9</td><td align="center">41.0</td><td align="center">55.2</td><td align="center">54.0</td><td align="center"><strong>64.3</strong></td><td align="center"><ins>62.7</ins></td>
    </tr>
    <tr>
      <td align="left"><strong>ConFiQA · QA</strong><br>Single-hop · one counterfactual</td>
      <td align="center"><strong>71.0</strong></td><td align="center">67.7</td><td align="center">65.1</td><td align="center">65.6</td><td align="center">67.9</td><td align="center"><ins>70.4</ins></td>
    </tr>
    <tr>
      <td align="left"><strong>ConFiQA · MR</strong><br>Multi-hop · one counterfactual</td>
      <td align="center">60.6</td><td align="center">52.3</td><td align="center">53.6</td><td align="center">54.7</td><td align="center"><ins>60.8</ins></td><td align="center"><strong>63.6</strong></td>
    </tr>
    <tr>
      <td align="left"><strong>ConFiQA · MC</strong><br>Multi-hop · multiple counterfactuals</td>
      <td align="center">58.2</td><td align="center">48.9</td><td align="center">52.1</td><td align="center">53.6</td><td align="center"><ins>61.4</ins></td><td align="center"><strong>62.6</strong></td>
    </tr>
    <tr>
      <td align="left"><strong>FinQA</strong><br>T²-RAGBench · numerical QA</td>
      <td align="center"><ins>65.2</ins></td><td align="center">55.3</td><td align="center">63.9</td><td align="center">63.9</td><td align="center">65.1</td><td align="center"><strong>65.5</strong></td>
    </tr>
    <tr>
      <td align="left"><strong>ConvFinQA</strong><br>T²-RAGBench · first turn</td>
      <td align="center"><strong>84.2</strong></td><td align="center">76.9</td><td align="center">80.5</td><td align="center">80.6</td><td align="center">82.1</td><td align="center"><ins>82.6</ins></td>
    </tr>
    <tr>
      <td align="left"><strong>TAT-QA</strong><br>Tables and text</td>
      <td align="center"><strong>64.5</strong></td><td align="center">51.7</td><td align="center">57.1</td><td align="center"><ins>57.5</ins></td><td align="center">56.5</td><td align="center">54.9</td>
    </tr>
    <tr>
      <td align="left"><strong>Average score</strong><br>7 tasks · equal weights</td>
      <td align="center">65.2</td><td align="center">56.2</td><td align="center">61.1</td><td align="center">61.4</td><td align="center"><ins>65.4</ins></td><td align="center"><strong>66.1</strong></td>
    </tr>
    <tr>
      <td align="left"><strong>Average reasoning<br>and answer length</strong><br>Tokens per response</td>
      <td align="center"><strong>468</strong></td><td align="center">4,281</td><td align="center">3,039</td><td align="center">3,208</td><td align="center">1,760</td><td align="center"><ins>919</ins></td>
    </tr>
  </tbody>
</table>

</div>

MuSiQue uses inclusion accuracy and ConFiQA uses exact match, both over all questions including refusals. For the FinQA and ConvFinQA subsets of T²-RAGBench, we supply the gold report page and use an LLM judge to score the answer. TAT-QA uses official F1. Scores are percentages.

## Search your own documents

The [retrieval-corpus demo](retrieval-corpus/README.md) shows how to use OCC models in a retrieval-augmented generation (RAG) system.
Build a local index of your documents and ask a question in the browser. The demo retrieves relevant passages and passes them to OCC-RAG-2B, which answers with source citations.

## Quick Start

### Run OCC-RAG-2B

Pass the question as a user message and the passages as `documents`. The chat template assigns source IDs in order, starting at 1. OCC-RAG-2B supports thinking mode only. The template opens the thinking block, and the model closes it before generating JSON. Use greedy decoding (`do_sample=False` in Transformers or `temperature=0.0` in vLLM).

#### Transformers

Load the model and pass the question and documents directly to the tokenizer.

```python
import json

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

model_path = "occ-ai/OCC-RAG-2B"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForImageTextToText.from_pretrained(
    model_path, dtype="auto", device_map="auto"
).eval()

messages = [{"role": "user", "content": "In which year did the archive open to the public?"}]
documents = [
    {"text": "The archive was founded in 1987 as a private collection."},
    {"text": "The archive opened its doors to the public in 1994."},
]
inputs = tokenizer.apply_chat_template(
    messages, documents=documents, add_generation_prompt=True,
    tokenize=True, return_dict=True, return_tensors="pt",
).to(model.device)
with torch.inference_mode():
    output = model.generate(**inputs, max_new_tokens=8192, do_sample=False, use_cache=True)

tokens = output[0, inputs.input_ids.shape[1]:].tolist()
if tokenizer.eos_token_id in tokens:
    tokens = tokens[:tokens.index(tokenizer.eos_token_id)]
completion = tokenizer.decode(tokens, skip_special_tokens=False)
answer = json.loads(completion.rsplit("</think>", 1)[-1].strip())
print(answer["answer"], answer["sources"])
```

For the archive example, the first passage gives the founding year and the second gives the opening year. The expected JSON answer is shown below.

```json
{
  "status": "ANSWERABLE",
  "sources": [2],
  "answer": "1994",
  "full_answer": "The archive opened to the public in 1994."
}
```

<details>
<summary>Serve OCC-RAG-2B with vLLM and a JSON schema</summary>

Start the server with the Qwen reasoning parser to separate the reasoning block from the final JSON.

```bash
vllm serve occ-ai/OCC-RAG-2B --reasoning-parser qwen3
```

Send `documents` as a request field and use `response_format` to constrain the final answer to the schema. [vLLM structured outputs](https://docs.vllm.ai/en/stable/features/structured_outputs/#reasoning-outputs)

```python
from typing import Literal

from openai import OpenAI
from pydantic import BaseModel

class Answer(BaseModel):
    status: Literal["ANSWERABLE", "UNANSWERABLE"]
    sources: list[int]
    answer: str
    full_answer: str

question = "In which year did the archive open to the public?"
documents = [
    {"text": "The archive was founded in 1987 as a private collection."},
    {"text": "The archive opened its doors to the public in 1994."},
]

client = OpenAI(base_url="http://localhost:8000/v1", api_key="local")
response = client.chat.completions.create(
    model="occ-ai/OCC-RAG-2B",
    messages=[{"role": "user", "content": question}],
    extra_body={"documents": documents},
    response_format={
        "type": "json_schema",
        "json_schema": {"name": "answer", "schema": Answer.model_json_schema()},
    },
    temperature=0.0,
    max_tokens=8192,
)
choice = response.choices[0]
if choice.finish_reason != "stop" or not choice.message.content:
    raise ValueError("Incomplete answer")
result = Answer.model_validate_json(choice.message.content)
print(result.model_dump())
```

</details>

## Input and Output Format

OCC-RAG uses a **structured prompt format with special tokens**. The question is wrapped in `<|query_start|> … <|query_end|>` and each source in `<|source_start|><|source_id|>N … <|source_end|>`.

The [OCC-RAG-2B quick start](#run-occ-rag-2b) shows how to read `status`, `sources`, `answer` and `full_answer` from the JSON response.

## License

The code in this repository uses the [MIT License](LICENSE). OCC-RAG-2B weights and GGUF files use the [Apache License 2.0](https://huggingface.co/occ-ai/OCC-RAG-2B/blob/main/LICENSE).

## Contact Us

Questions, feedback, or collaboration ideas — reach out at [a.v.galichin@gmail.com](mailto:a.v.galichin@gmail.com).

## Citation

For OCC-RAG-2B, cite the model release.

```bibtex
@misc{occrag2b2026,
  title  = {{OCC-RAG-2B}},
  author = {{OCC AI}},
  month  = nov,
  year   = {2026},
  url    = {https://huggingface.co/occ-ai/OCC-RAG-2B}
}
```

For the first-generation models and their evaluation, cite the paper.

```bibtex
@inproceedings{savkin-etal-2026-trust,
    title = "Trust the Context, Not the Weights: Faithful Multi-Hop {QA} via Synthetic Mid-Training",
    author = "Savkin, Maksim  and
      Goncharov, Mikhail  and
      Gambashidze, Alexander  and
      Chepurova, Alla  and
      Tarasov, Dmitrii  and
      Ionov, Timur  and
      Andriianov, Nikita  and
      Pugacheva, Daria  and
      Oseledets, Ivan  and
      Konovalov, Vasily  and
      Galichin, Andrey V.",
    editor = "Agrawal, Sweta  and
      Abad, Alberto",
    booktitle = "Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing: System Demonstrations",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.emnlp-demos.47/",
    pages = "488--497",
    ISBN = "979-8-89176-461-3"
}
```
