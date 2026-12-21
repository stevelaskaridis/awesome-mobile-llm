# Awesome Mobile LLMs [![Awesome](https://awesome.re/badge.svg)](https://awesome.re)

> A curated list of LLMs and related studies targeted at mobile and embedded hardware

Last update: 19th December 2026

If your publication/work is not included - and you think it should - please open an issue or reach out directly to [@stevelaskaridis](https://github.com/stevelaskaridis).

Let's try to make this list as useful as possible to researchers, engineers and practitioners all around the world.

## Contents

- [Mobile-First LLMs](#mobile-first-llms)
- [Infrastructure / Deployment of LLMs on Device](#infrastructure--deployment-of-llms-on-device)
- [Benchmarking LLMs on Device](#benchmarking-llms-on-device)
- [Mobile-Specific Optimisations](#mobile-specific-optimisations)
- [Applications](#applications)
- [Multimodal LLMs](#multimodal-llms)
- [Surveys on Efficient LLMs](#surveys-on-efficient-llms)
- [Training LLMs on Device](#training-llms-on-device)
- [Mobile-Related Use-cases](#mobile-related-use-cases)
- [Benchmarks](#benchmarks)
- [Leaderboards](#leaderboards)
- [Books and Courses](#books-and-courses)
- [Industry Announcements](#industry-announcements)
- [Related Organized Workshops](#related-organized-workshops)
- [Related Awesome Repositories](#related-awesome-repositories)


## Mobile-First LLMs

The following table shows small models designed for on-device deployments, primarily with sub-3B variants, sorted by year, and within each year by release date, latest first. For models with larger total parameter counts, active or effective sizes are labeled explicitly.

| Name   | Year | Sizes               | Primary Group/Affiliation                               | Publication                                 | Code Repository                                  | HF Repository                                             |
| ---    | --- | ---                | ---                                             | ---                                           | ---                                              | ---                                                       |
| **2026** | | | | | | |
| VisionPsy2 | 2026 | 490M, 850M | Tether AI Research | [blog](https://huggingface.co/blog/qvac/visionpsy2-blog) | [code](https://github.com/tether-ai-research/qvac-visionpsy2) | [huggingface](https://huggingface.co/qvac/VisionPsy2-850M) |
| MobileLLM-R2 | 2026 | 2.5B | Meta | [paper](https://arxiv.org/abs/2611.39870), [website](https://facebookresearch.github.io/MobileLLM/R2/) | - | [huggingface](https://huggingface.co/facebook/MobileLLM-R2-2.5B) |
| Olmicro | 2026 | 275M, 450M, 810M, 1.4B, 2.7B | AllenAI | [paper](https://allenai.org/papers/olmicro), [blog](https://huggingface.co/blog/allenai/olmicro) | [code](https://github.com/allenai/olmicro) | [huggingface](https://huggingface.co/collections/allenai/olmicro) |
| Triolet | 2026 | 1.7B (ternary, 1.58-bit) | LISN, Université Paris-Saclay | [website](https://triolet.pages.lisn.upsaclay.fr/triolet-en.html) | - | [huggingface](https://huggingface.co/Zual/Triolet-1.7B) |
| Aion 1.0 Instruct | 2026 | 2.3B | Microsoft | [blog](https://devblogs.microsoft.com/foundry-on-windows/aion-instruct-local-ai-windows-gpu/) | [code](https://github.com/microsoft/Aion-Instruct-Preview-Sample) | [huggingface](https://huggingface.co/microsoft/Aion-1.0-Instruct-2.3B) |
| LFM3 | 2026 | 1.7B (base/text), 2B (vision, audio, omni, decision) | Liquid AI | [blog](https://www.liquid.ai/blog/lfm3) | - | [huggingface](https://huggingface.co/collections/LiquidAI/lfm3) |
| MiniCPM5 | 2026 | 1B, 2B | OpenBMB | - | [code](https://github.com/OpenBMB/MiniCPM) | [huggingface](https://huggingface.co/openbmb/MiniCPM5-2B) |
| MobileMoE | 2026 | 0.3B, 0.5B, 0.9B active (1.3B, 2.8B, 5.3B total) | Meta AI | [paper](https://arxiv.org/abs/2605.27358) | - | - |
| Apertus Mini | 2026 | 0.5B, 1.5B, 4B | Swiss AI (EPFL, ETH Zurich, CSCS) | [paper](https://arxiv.org/abs/2509.14233) | [code](https://github.com/swiss-ai/apertus-tech-report) | [huggingface](https://huggingface.co/collections/swiss-ai/apertus-mini) |
| Gemma 4 | 2026 | E2B, E4B, 26B | Google DeepMind | [website](https://deepmind.google/models/gemma/gemma-4/) | [code](https://github.com/google/gemma_pytorch) | [huggingface](https://huggingface.co/collections/google/gemma-4) |
| MobileLLM-Flash | 2026 | 350M, 650M, 1.4B | Meta | [paper](https://arxiv.org/abs/2603.15954) | - | - |
| Qwen-3.5 | 2026 | 0.8B, 2B, ... | Qwen Team | [blog](https://qwen.ai/blog?id=qwen3.5) | [code](https://github.com/QwenLM/Qwen3.5) | [huggingface](https://huggingface.co/collections/Qwen/qwen35) |
| LFM2.5 | 2026 | 350M, 1.2B, 1.5B, 1.6B, 2.6B | Liquid AI | [website](https://www.liquid.ai/blog/introducing-lfm2-5-the-next-generation-of-on-device-ai), [LFM2.5-2.6B blog](https://www.liquid.ai/blog/lfm2-5-2-6b) | - | [huggingface](https://huggingface.co/collections/LiquidAI/lfm25) |
| **2025** | | | | | | |
| FunctionGemma | 2025 | 270M | Google DeepMind | [blog](https://blog.google/innovation-and-ai/technology/developers-tools/functiongemma/) | - | [huggingface](https://huggingface.co/google/functiongemma-270m-it) |
| Ministral 3 | 2025 | 3B | Mistral AI | [paper](https://arxiv.org/abs/2601.08584) | - | [huggingface](https://huggingface.co/collections/mistralai/ministral-3) |
| Nemotron-Flash | 2025 | 1B, 3B | Nvidia | [paper](https://arxiv.org/abs/2511.18890), [NeurIPS'25](https://neurips.cc/virtual/2025/poster/118640) | - | [huggingface](https://huggingface.co/nvidia/Nemotron-Flash-3B-Instruct) |
| MobileLLM-R1.5 | 2025 | 140M, 360M, 950M | Meta | [paper](https://arxiv.org/abs/2509.24945) | [code](https://github.com/facebookresearch/MobileLLM-R1) | [huggingface](https://huggingface.co/facebook/MobileLLM-R1.5-950M) |
| Granite 4.0 Nano | 2025 | 350M, 1B (dense and hybrid variants) | IBM | [website](https://www.ibm.com/granite/docs/models/granite4-0) | - | [huggingface](https://huggingface.co/collections/ibm-granite/granite-40-nano-language-models) |
| MobileLLM-Pro | 2025 | 1B | Meta | [paper](https://arxiv.org/abs/2511.06719) | - | [huggingface](https://huggingface.co/facebook/MobileLLM-Pro) |
| Qwen3-VL | 2025 | 2B | Qwen Team | [paper](https://arxiv.org/abs/2511.21631) | [code](https://github.com/QwenLM/Qwen3-VL) | [huggingface](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) |
| MobileLLM-R1 | 2025 | 140M, 360M, 950M | Meta | [paper](https://arxiv.org/abs/2509.24945) | [code](https://github.com/facebookresearch/MobileLLM-R1) | [huggingface](https://huggingface.co/facebook/MobileLLM-R1-950M) |
| LFM2 | 2025 | 350M, 700M, 1.2B, 2.6B, 8.3B (1.5B active) | Liquid AI | [paper](https://arxiv.org/abs/2511.23404), [website](https://www.liquid.ai/research/lfm2-technical-report) | - | [huggingface](https://huggingface.co/collections/LiquidAI/lfm2) |
| SmolLM3 | 2025 | 3B | HuggingFace | [blog](https://huggingface.co/blog/smollm3) | [code](https://github.com/huggingface/transformers/tree/main/src/transformers/models/smollm3) | [huggingface](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-Base) |
| Gemma 3n | 2025 | E2B effective (5B total), E4B effective (8B total) | Google DeepMind | [developer guide](https://developers.googleblog.com/en/introducing-gemma-3n-developer-guide/) | - | [huggingface](https://huggingface.co/google/gemma-3n-E2B-it) |
| Falcon-H1 | 2025 | 0.5B, 1.5B, 1.5B-Deep, ... | Technology Innovation Institute | [paper](https://arxiv.org/abs/2507.22448) | - | [huggingface](https://huggingface.co/collections/tiiuae/falcon-h1) |
| Falcon-Edge | 2025 | 1B, 3B (1.58-bit) | Technology Innovation Institute | [blog](https://huggingface.co/blog/tiiuae/falcon-edge) | [code](https://github.com/tiiuae/onebitllms) | [huggingface](https://huggingface.co/collections/tiiuae/falcon-edge-series) |
| Phi-4-Mini-Reasoning | 2025 | 3.8B | Microsoft | [paper](https://arxiv.org/abs/2504.21233) | - | [huggingface](https://huggingface.co/microsoft/Phi-4-mini-reasoning) |
| Qwen-3 | 2025 | 0.6B, 1.7B, ... | Qwen Team | [paper](https://arxiv.org/abs/2505.09388) | [code](https://github.com/QwenLM/Qwen3) | [huggingface](https://huggingface.co/Qwen/Qwen3-1.7B) |
| Gemma 3 | 2025 | 270M, 1B, 4B, ... | Google DeepMind | [paper](https://storage.googleapis.com/deepmind-media/gemma/Gemma3Report.pdf), [270M blog](https://developers.googleblog.com/introducing-gemma-3-270m/) | [code](https://github.com/google/gemma_pytorch) | [huggingface](https://huggingface.co/google/gemma-3-270m-it) |
| SmolVLM2 | 2025 | 256M, 500M, 2.2B | Hugging Face | [blog](https://huggingface.co/blog/smolvlm2) | [code](https://github.com/huggingface/smollm/tree/main/vision/smolvlm2) | [huggingface](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct) |
| Pareto-Q | 2025 | 125M, 350M, 600M, 1B, 1.5B, 3B | Meta | [paper](https://arxiv.org/abs/2502.02631) | [code](https://github.com/facebookresearch/ParetoQ) | [huggingface](https://huggingface.co/facebook/MobileLLM-ParetoQ-1.5B-1.58-bit) |
| **2024** | | | | | | |
| BlueLM-V | 2024 | 2.7B | CUHK, Vivo AI Lab | [paper](https://arxiv.org/abs/2411.10640) | [code](https://github.com/vivo-ai-lab/BlueLM) | - |
| PhoneLM | 2024 | 0.5B, 1.5B | BUPT | [paper](https://arxiv.org/abs/2411.05046) | [code](https://github.com/UbiquitousLearning/PhoneLM) | [huggingface](https://huggingface.co/mllmTeam/PhoneLM-0.5B) |
| AMD-Llama-135m | 2024 | 135M | AMD | [blog](https://community.amd.com/t5/ai/amd-unveils-its-first-small-language-model-amd-135m/ba-p/711368) | [code](https://github.com/AMD-AIG-AIMA/AMD-LLM) | [huggingface](https://huggingface.co/amd/AMD-Llama-135m) |
| SmolLM2 | 2024 | 135M, 360M, 1.7B | Huggingface | - | [code](https://github.com/huggingface/smollm) |[huggingface](https://huggingface.co/collections/HuggingFaceTB/smollm2-6723884218bcda64b34d7db9) |
| Ministral | 2024 | 3B, ... | Mistral | [blog](https://mistral.ai/news/ministraux/) | - | [huggingface](https://huggingface.co/mistralai/Ministral-8B-Instruct-2410) |
| Llama 3.2 | 2024 | 1B, 3B | Meta | [blog](https://ai.meta.com/blog/llama-3-2-connect-2024-vision-edge-mobile-devices/) | [code](https://github.com/meta-llama/llama-models) | [huggingface](https://huggingface.co/meta-llama/Llama-3.2-1B) |
| OLMoE | 2024 | 7B (1B active) | AllenAI | [paper](https://arxiv.org/abs/2409.02060) | [code](https://github.com/allenai/OLMoE) | [huggingface](https://hf.co/allenai/OLMoE-1B-7B-0924) |
| Spectra | 2024 | 99M - 3.9B | NolanoAI | [paper](https://arxiv.org/abs/2407.12327) | [code](https://github.com/NolanoOrg/SpectraSuite) | [huggingface](https://huggingface.co/collections/SpectraSuite/trilms-unpacked-668d5f62afe0f4036925b1d2) |
| Gemma 2 | 2024 | 2B, ... | Google | [paper](https://arxiv.org/abs/2408.00118) [blog](https://developers.googleblog.com/en/smaller-safer-more-transparent-advancing-responsible-ai-with-gemma/) | [code](https://github.com/google/gemma_pytorch) | [huggingface](https://huggingface.co/google/gemma-2-2b-it) |
| Apple Intelligence Foundation LMs | 2024 | 3B | Apple | [paper](https://machinelearning.apple.com/research/apple-intelligence-foundation-language-models) | - | - |
| SmolLM | 2024 | 135M, 360M, 1.7B | Huggingface | [blog](https://huggingface.co/blog/smollm) | - | [huggingface](https://huggingface.co/HuggingFaceTB/SmolLM-135M) |
| Fox | 2024 | 1.6B | TensorOpera | [blog](https://blog.tensoropera.ai/tensoropera-unveils-fox-foundation-model-a-pioneering-open-source-slm-leading-the-way-against-tech-giants/) | - | [huggingface](https://huggingface.co/tensoropera/Fox-1-1.6B) |
| Qwen2.5 | 2024 | 0.5B, 1.5B, 3B, ... | Qwen Team | [blog](https://qwenlm.github.io/blog/qwen2.5/) | [code](https://github.com/QwenLM/Qwen2.5) | [huggingface](https://huggingface.co/collections/Qwen/qwen25) |
| Qwen2 | 2024 | 500M, 1.5B, ... | Qwen Team | [paper](https://arxiv.org/abs/2309.16609) | [code](https://github.com/QwenLM/Qwen2) | [huggingface](https://huggingface.co/Qwen/Qwen2-0.5B) |
| OpenELM | 2024 | 270M, 450M, 1.08B, 3.04B | Apple | [paper](https://arxiv.org/abs/2404.14619)  | [code](https://github.com/apple/corenet) | [huggingface](https://huggingface.co/apple/OpenELM) |
| DCLM | 2024 | 400M, 1B, ... | Univerisy of Washington, Apple, Toyota Research Institute, ... | [paper](https://arxiv.org/abs/2406.11794) | [code](https://github.com/mlfoundations/dclm) | [huggingface](https://huggingface.co/TRI-ML/DCLM-1B) |
| Phi-3 | 2024 | 3.8B | Microsoft | [whitepaper](https://arxiv.org/abs/2404.14219) | [code](https://github.com/microsoft/Phi-3CookBook) | [huggingface](https://huggingface.co/microsoft/Phi-3-mini-128k-instruct) |
| BitNet-b1.58 | 2024 | 1.3B, 3B, ... | Microsoft | [paper](https://arxiv.org/abs/2402.17764) | [code](https://github.com/microsoft/BitNet) | [huggingface](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T) |
| OLMo | 2024 | 1B, ... | AllenAI | [paper](https://arxiv.org/abs/2402.00838) | [code](https://github.com/allenai/OLMo) | [huggingface](https://huggingface.co/allenai/OLMo-7B) |
| Mobile LLMs | 2024 | 125M, 250M | Meta                                      | [paper](https://arxiv.org/abs/2402.14905), [ICML'24](https://proceedings.mlr.press/v235/liu24bx.html)   | [code](https://github.com/facebookresearch/MobileLLM)                           | -                                                           |
| Gemma | 2024 | 2B, ...             | Google                                          | [paper](https://storage.googleapis.com/deepmind-media/gemma/gemma-report.pdf), [website](https://ai.google.dev/gemma)      | [code](https://github.com/google-deepmind/gemma), [gemma.cpp](https://github.com/google/gemma.cpp) | [huggingface](https://huggingface.co/google/gemma-2b) |
| MobiLlama | 2024 | 0.5B, 1B        | MBZUAI | [paper](https://arxiv.org/abs/2402.16840)   | [code](https://github.com/mbzuai-oryx/MobiLlama) | [huggingface](https://huggingface.co/MBZUAI/MobiLlama-1B) |
| Stable LM 2 (Zephyr) | 2024 | 1.6B | Stability.ai | [paper](https://drive.google.com/file/d/1JYJHszhS8EFChTbNAf8xmqhKjogWRrQF/view) | - | [huggingface](https://huggingface.co/stabilityai/stablelm-2-1_6b) |
| TinyLlama | 2024 | 1.1B            | Singapore University of Technology and Design   | [paper](https://arxiv.org/abs/2401.02385)   | [code](https://github.com/jzhang38/TinyLlama)    | [huggingface](https://huggingface.co/TinyLlama)           |
| Gemini-Nano | 2024 | 1.8B, 3.25B  | Google                                          | [paper](https://arxiv.org/abs/2312.11805)      | - | - |
| **2023** | | | | | | |
| Stable LM (Zephyr) | 2023 | 3B           | Stability | [blog](https://stability.ai/news/stablelm-zephyr-3b-stability-llm) | [code](https://github.com/Stability-AI/StableLM) | [huggingface](https://huggingface.co/stabilityai/stablelm-zephyr-3b) |
| OpenLM | 2023 | 11M, 25M, 87M, 160M, 411M, 830M, 1B, 3B, ... | OpenLM team | - | [code](https://github.com/mlfoundations/open_lm/) | [huggingface](https://huggingface.co/mlfoundations/open_lm_1B) |
| Phi-2  | 2023 | 2.7B               | Microsoft                                       | [website](https://www.microsoft.com/en-us/research/blog/phi-2-the-surprising-power-of-small-language-models/)      | - | [huggingface](https://huggingface.co/microsoft/phi-2) |
| Phi-1.5 | 2023 | 1.3B             | Microsoft                                       | [paper](https://arxiv.org/abs/2309.05463)   | - | [huggingface](https://huggingface.co/microsoft/phi-1_5) |
| Phi-1  | 2023| 1.3B               | Microsoft                                       | [paper](https://arxiv.org/abs/2306.11644)   | - | [huggingface](https://huggingface.co/microsoft/phi-1) |
| RWKV | 2023 |  169M, 430M, 1.5B, 3B, ... | EleutherAI | [paper](https://arxiv.org/abs/2305.13048) | [code](https://github.com/BlinkDL/RWKV-LM) | [huggingface](https://huggingface.co/RWKV) |
| Cerebras-GPT | 2023 | 111M, 256M, 590M, 1.3B, 2.7B ... | Cerebras | [paper](https://arxiv.org/abs/2304.03208) | [code](https://github.com/Cerebras/modelzoo) | [huggingface](https://huggingface.co/cerebras) |
| OPT | 2022 | 125M, 350M, 1.3B, 2.7B, ...          | Meta                                            | [paper](https://arxiv.org/abs/2205.01068)   | [code](https://github.com/facebookresearch/metaseq) | [huggingface](https://huggingface.co/facebook/opt-350m) |
| LaMini-LM | 2023 | 61M, 77M, 111M, 124M, 223M, 248M, 256M, 590M, 774M, 738M, 783M, 1.3B, 1.5B, ... | MBZUAI | [paper](https://arxiv.org/abs/2304.14402.pdf) | [code](https://arxiv.org/abs/2304.14402.pdf) | [huggingface](https://huggingface.co/MBZUAI/LaMini-T5-61M) |
| Pythia | 2023 | 70M, 160M, 410M, 1B, 1.4B, 2.8B, ...         | EleutherAI                                      | [paper](https://arxiv.org/abs/2304.01373)   | [code](https://github.com/EleutherAI/pythia)     | [huggingface](https://huggingface.co/EleutherAI/pythia-70m-deduped) |
| **2022** | | | | | | |
| Galactica | 2022 | 125M, 1.3B, ... | Meta | [paper](https://arxiv.org/abs/2211.09085) | [code](https://github.com/facebookresearch/metaseq/) | [huggingface](https://huggingface.co/facebook/galactica-125m) |
| BLOOM | 2022 | 560M, 1.1B, 1.7B, 3B, ... | BigScience | [paper](https://arxiv.org/abs/2211.05100) | [code](https://github.com/bigscience-workshop/bigscience/tree/master) | [huggingface](https://huggingface.co/docs/transformers/en/model_doc/bloom) |
| **2021** | | | | | | |
| XGLM | 2021 | 564M, 1.7B, 2.9B, ... | Meta | [paper](https://arxiv.org/abs/2112.10668) | [code](https://github.com/facebookresearch/fairseq/tree/main/examples/xglm) | [huggingface](https://huggingface.co/facebook/xglm-564M) |
| GPT-Neo| 2021 | 125M, 350M, 1.3B, 2.7B | EleutherAI                                  | -  | [code](https://github.com/EleutherAI/gpt-neo), [gpt-neox](https://github.com/EleutherAI/gpt-neox/)    | [huggingface](https://huggingface.co/EleutherAI/gpt-neo-125m) |
| **2020** | | | | | | |
| MobileBERT | 2020 | 15.1M, 25.3M | CMU, Google | [paper](https://arxiv.org/abs/2004.02984) | [code](https://github.com/huggingface/transformers/blob/main/src/transformers/models/mobilebert/modeling_mobilebert.py) | [huggingface](https://huggingface.co/google/mobilebert-uncased) |
| **2019** | | | | | | |
| BART | 2019 | 140M, 400M           | Meta                                            | [paper](https://arxiv.org/abs/1910.13461)   | [code](https://github.com/facebookresearch/fairseq/tree/main/examples/bart) | [huggingface](https://huggingface.co/facebook/bart-base) |
| DistilBERT | 2019 | 66M | HuggingFace | [paper](https://arxiv.org/abs/1910.01108.pdf) | [code](https://github.com/huggingface/transformers/tree/main/examples/research_projects/distillation) | [huggingface](https://huggingface.co/distilbert/distilbert-base-uncased) |
| T5 | 2019 | 60M, 220M, 770M, 3B, ... |  Google | [paper](https://arxiv.org/abs/1910.10683) | [code](https://github.com/google-research/text-to-text-transfer-transformer) | [huggingface](https://huggingface.co/google-t5/t5-small) |
| TinyBERT | 2019 | 14.5M | Huawei | [paper](https://arxiv.org/abs/1909.10351) | [code](https://github.com/huawei-noah/Pretrained-Language-Model/tree/master/TinyBERT) | [huggingface](https://huggingface.co/huawei-noah/TinyBERT_General_4L_312D) |
| Megatron-LM | 2019 | 336M, 1.3B, ... | Nvidia | [paper](https://arxiv.org/abs/1909.08053) | [code](https://github.com/NVIDIA/Megatron-LM) | - |


## Infrastructure / Deployment of LLMs on Device

This section showcases frameworks and contributions for supporting LLM inference on mobile and edge devices.

### Deployment Frameworks

#### On-Device Inference Frameworks

These frameworks are primarily used to run models directly on-device, inside mobile apps, edge deployments, or tightly integrated local runtimes.

- [llama.cpp](https://github.com/ggerganov/llama.cpp): Inference of Meta's LLaMA model (and others) in pure C/C++. Supports various platforms and builds on top of ggml (now gguf format).
    - [LLMFarm](https://github.com/guinmoon/LLMFarm): iOS frontend for llama.cpp
    - [LLM.swift](https://github.com/eastriverlee/LLM.swift): iOS frontend for llama.cpp
    - [Sherpa](https://github.com/Bip-Rep/sherpa): Android frontend for llama.cpp
    - [iAkashPaul/Portal](https://github.com/iakashpaul/portal): Wraps the example android app with tweaked UI, configs & additional model support
    - [dusty-nv's llama.cpp](https://github.com/dusty-nv/jetson-containers/tree/master/packages/llm/llama_cpp): Containers for Jetson deployment of llama.cpp
    - [Off Grid AI Mobile](https://github.com/off-grid-ai/OGAM): Open-source React Native app for on-device LLM chat, vision models (SmolVLM, LLaVA), and Stable Diffusion image generation on iOS & Android.
    - [Airgap](https://github.com/xmpuspus/airgap): Open-source React Native framework for on-device, offline-first customer support chatbots. Runs Gemma 4 E2B locally via llama.rn. Seven industry templates (telco, retail, healthcare, banking, education, insurance, airlines) ship in the repo.
    - [NobodyWho](https://github.com/nobodywho-ooo/nobodywho): Cross-platform on-device inference library built on llama.cpp, with bindings for Godot, Flutter, React Native, Swift, Kotlin and Python.
- [MLC-LLM](https://github.com/mlc-ai/mlc-llm): MLC LLM is a machine learning compiler and high-performance deployment engine for large language models. Supports various platforms and build on top of TVM.
    - [Android App](https://llm.mlc.ai/#android): MLC Android app
    - [iOS App](https://llm.mlc.ai/#ios): MLC iOS app
    - [dusty-nv's MLC](https://github.com/dusty-nv/jetson-containers/tree/master/packages/llm/mlc): Containers for Jetson deployment of MLC
- [PyTorch ExecuTorch](https://github.com/pytorch/executorch): Solution for enabling on-device inference capabilities across mobile and edge devices including wearables, embedded devices and microcontrollers.
    - [TorchChat](https://github.com/pytorch/torchchat): Codebase showcasing the ability to run large language models (LLMs) seamlessly across iOS and Android
- [Google MediaPipe](https://github.com/google/mediapipe): A suite of libraries and tools for you to quickly apply artificial intelligence (AI) and machine learning (ML) techniques in your applications. Support Android, iOS, Python and Web.
    - [MediaPipe LLM Inference API](https://developers.google.com/edge/mediapipe/solutions/genai/llm_inference): MediaPipe's task for running LLMs on-device on Android, iOS and Web. Now in maintenance-only mode, with new LLM features going to LiteRT-LM.
- [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM): Google AI Edge's open-source framework for running LLMs on-device on top of LiteRT (formerly TensorFlow Lite). Android, iOS, Web, desktop and IoT, with Kotlin, Swift, JavaScript, C++ and Python APIs; GPU/NPU acceleration, vision and audio input, function calling.
    - [GoogleAI-Edge Gallery](https://github.com/google-ai-edge/gallery): Experimental app that puts the power of cutting-edge Generative AI models directly into your hands, running entirely on your Android and iOS devices.
    - [Knotwork](https://github.com/alexeyw/knotwork): Open-source Android agent whose behaviour is a user-editable graph of typed nodes (on-device LLM, optional cloud LLM, tool calls, routing, evaluation). Built-in and MCP tools, triggers that start a pipeline in the background; by default, sensitive and destructive tool calls wait for the user's confirmation. Android 14+, on Google Play.
- [Apple MLX](https://github.com/ml-explore/mlx): MLX is an array framework for machine learning research on Apple silicon, brought to you by Apple machine learning research. Builds upon lazy evaluation and unified memory architecture.
    - [MLX Swift](https://github.com/ml-explore/mlx-swift): Swift API for MLX.
* [Apple Foundation Models SDK](https://github.com/apple/python-apple-fm-sdk): Python bindings for Apple's Foundation Models framework, providing access to the on-device foundation model at the core of Apple Intelligence on macOS.
- [HF Swift Transformers](https://github.com/huggingface/swift-transformers): Swift Package to implement a transformers-like API in Swift
- [Alibaba MNN](https://github.com/alibaba/MNN): MNN supports inference and training of deep learning models and for inference and training on-device.
- [OmniInfer](https://github.com/omnimind-ai/OmniInfer): Cross-platform local LLM/VLM inference engine with CLI and an OpenAI-compatible HTTP API, with easy demos through [OmniStudio](https://omnimind.com.cn/omnistudio) on Windows/macOS and [OpenOmniBot](https://github.com/omnimind-ai/OpenOmniBot) on Android.
- [llama2.c](https://github.com/karpathy/llama2.c) (More educational, see [here](https://github.com/Manuel030/llama2.c-android) for android port)
- [tinygrad](https://github.com/tinygrad/tinygrad): Simple neural network framework from tinycorp and [@geohot](https://github.com/geohot)
- [TinyChatEngine](https://github.com/mit-han-lab/TinyChatEngine): Targeted at Nvidia, Apple M1 and RPi, from Song Han's (MIT) [group](https://hanlab.mit.edu/team).
- [Llama Stack](https://github.com/meta-llama/llama-stack) ([swift](https://github.com/meta-llama/llama-stack-client-swift), [kotlin](https://github.com/meta-llama/llama-stack-client-kotlin)): These libraries are a set of SDKs that provide a simple and effective way to integrate AI capabilities into your iOS/Android app, whether it is local (on-device) or remote inference.
- [OLMoE.Swift](https://github.com/allenai/OLMoE.swift): Ai2 OLMoE is an AI chatbot powered by the OLMoE model. Unlike cloud-based AI assistants, OLMoE runs entirely on your device, ensuring complete privacy and offline accessibility—even in Flight Mode.
- [HuggingSnap](https://github.com/huggingface/HuggingSnap): HuggingSnap is an iOS app that lets users quickly learn more about the places and objects around them. HuggingSnap runs SmolVLM2, a compact open multimodal model that accepts arbitrary sequences of image, videos, and text inputs to produce text outputs.
- [Flower Intelligence](https://flower.ai/docs/intelligence/): Flower Intelligence is a cross-platform inference library that lets users seamlessly interact with Large-Language Models both locally and remotely in a secure and private way. The library was created by the Flower Labs team. It supports TypeScript, JavaScript and Swift backends.
- [ONNX Runtime](https://github.com/microsoft/onnxruntime): Cross-platform inference and training engine for ONNX models, with a Mobile package and execution providers (NNAPI, Core ML, XNNPACK, QNN) for on-device deployment on Android and iOS. See the [Mobile deployment guide](https://onnxruntime.ai/docs/tutorials/mobile/).
- [adreno-llms](https://github.com/a8nova/adreno-llms): C++/OpenCL inference for Qualcomm Adreno phone GPUs: LLMs, VLMs, speech to text, text to speech and music generation, running fully on-device on Android. Apache 2.0.

#### Local Network Model Serving

These frameworks are primarily used to host models on a laptop, desktop, or workstation and expose them over a local API to other devices on the same LAN.

- [LM Studio](https://lmstudio.ai/): Desktop application and local inference server for hosting models on your machine, with an OpenAI-compatible local API.
- [Ollama](https://ollama.com/): Local model runner and server for hosting and serving models through a simple CLI and HTTP API.
- [Lemonade](https://lemonade-server.ai/): Open-source local AI server for text, image, and speech workloads, designed to run privately on local PCs and compatible with OpenAI-style APIs.
- [llama.cpp](https://github.com/ggerganov/llama.cpp): Can also be used as a lightweight local inference server for hosting GGUF models via CLI and HTTP server modes.
- [LocalAI](https://localai.io/getting-started/index.html): Self-hosted local inference server and OpenAI-compatible REST API for running LLM, vision, image, and audio workloads on local or on-prem hardware.
- [Locally AI](https://locallyai.app/): Native Apple-platform app for running AI models fully offline on iPhone, iPad, and Mac, optimized for Apple Silicon and on-device privacy.
- [vLLM](https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html): High-throughput inference and serving engine that can expose OpenAI-compatible local APIs, better suited to stronger desktops and workstations.
- [SGLang](https://docs.sglang.io/get_started/install.html): High-performance model serving framework for local and distributed deployments, designed for low-latency and high-throughput inference.
    - [AX Engine SGLang](https://github.com/defai-digital/ax-engine-sglang): CUDA add-on that replays accepted DFlash2 draft prefixes for hybrid recurrent models. On a Jetson Thor serving Qwen3.8-27B NVFP4, the [matched four-request run](https://github.com/defai-digital/ax-engine-sglang/blob/16bc3411c3932c6b273f9ec220913659056cd0cd/results/sglang_v1_stock_vs_ax_thor_2026-12-10/REPORT.md) moved from 81.24 to 91.48 aggregate output tok/s, with 20/20 exact greedy outputs.


### Papers

#### 2026

- **[MobiCom'26]** ExoMem: OS-Governed Memory for Local Large-LLM Inference on Mobile Edge Devices
  <br>*Jun You, Kun Wang, Jiesong Chen, et al.*
  <br>[![Paper](https://img.shields.io/badge/Paper-Link-1f6feb?logo=readme&logoColor=white)](https://www.cs.cityu.edu.hk/~zhenjili/2026-MobiCom-ExoMem.pdf) [![DOI](https://img.shields.io/badge/Publication-DOI-555555?logo=doi&logoColor=white)](https://doi.org/10.1145/3795866.3844471)
- **[MobiCom'26]** mzCache: On-Device LLM Memory Management under Multitasking
  <br>*Hongseung Yu, Minsung Kim, Jongseok Park, Kyunghan Lee*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2609.01338)
- **[MobiSys'26]** SAIL: Redesigning Collaborative Language Inference with a Single Server-to-Mobile Handoff
  <br>*Gibum Park, Sanghyun Han, Yonghwa Cho, et al.*
  <br>[![DOI](https://img.shields.io/badge/Publication-DOI-555555?logo=doi&logoColor=white)](https://doi.org/10.1145/3745756.3809224)
- **[MobiSys'26]** KVSwap: Disk-aware KV Cache Offloading for Long-Context On-device Inference
  <br>*Huawei Zhang, Chunwei Xia, Zheng Wang*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2511.11907)
- **[SenSys'26]** An Efficient Context Management System for On-Device LLMaaS
  <br>*Wangsong Yin et al.*
  <br>[![DOI](https://img.shields.io/badge/DOI-Paper-555555?logo=doi&logoColor=white)](https://dl.acm.org/doi/full/10.1145/3774906.3800479)
- FlexServe: A Fast and Secure LLM Serving System for Mobile Devices with Flexible Resource Isolation
  <br>*Yinpeng Wu, Yitong Chen, Lixiang Wang, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2603.09046)

#### 2025

- **[MobiSys'25]** EdgeLoRA: An Efficient Multi-Tenant LLM Serving System on Edge Devices
  <br>*Zheyu Shen, Yexiao He, Ziyao Wang, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2507.01438) [![DOI](https://img.shields.io/badge/Publication-DOI-555555?logo=doi&logoColor=white)](https://doi.org/10.1145/3711875.3729141)
- Apple Intelligence Foundation Language Models: Tech Report 2025
  <br>*Ethan Li, Anders Boesen Lindbo Larsen, Chen Zhang, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2507.13575)
- **[ACM Queue]** Generative AI at the Edge: Challenges and Opportunities: The next phase in AI deployment
  <br>*Vijay Janapa Reddi*
  <br>[![DOI](https://img.shields.io/badge/DOI-Paper-555555?logo=doi&logoColor=white)](https://dl.acm.org/doi/abs/10.1145/3733702)

#### 2024

- PowerInfer-2: Fast Large Language Model Inference on a Smartphone
  <br>*Zhenliang Xue, Yixin Song, Zeyu Mi, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2406.06282) [![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github&logoColor=white)](https://github.com/SJTU-IPADS/PowerInfer)
- **[MobiCom'24]** Mobile Foundation Model as Firmware
  <br>*Jinliang Yuan, Chen Yang, Dongqi Cai, et al.*
  <br>[![Paper](https://img.shields.io/badge/Paper-Link-1f6feb?logo=readme&logoColor=white)](https://xumengwei.github.io/files/MobiCom24-MobileFM.pdf) [![DOI](https://img.shields.io/badge/Publication-DOI-555555?logo=doi&logoColor=white)](https://doi.org/10.1145/3636534.3649361) [![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github&logoColor=white)](https://github.com/UbiquitousLearning/MobileFM)
- Merino: Entropy-driven Design for Generative Language Models on IoT Devicess
  <br>*Youpeng Zhao, Ming Lin, Huadong Tang, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2403.07921)
- LLM as a System Service on Mobile Devices
  <br>*Wangsong Yin, Mengwei Xu, Yuanchun Li, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2403.11805)

#### 2023

- LinguaLinked: A Distributed Large Language Model Inference System for Mobile Devices
  <br>*Junchen Zhao, Yurun Song, Simeng Liu, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2312.00388)
- LLMCad: Fast and Scalable On-device Large Language Model Inference
  <br>*Daliang Xu, Wangsong Yin, Xin Jin, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2309.04255)
- EdgeMoE: Fast On-Device Inference of MoE-based Large Language Models
  <br>*Rongjie Yi, Liwei Guo, Shiyun Wei, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2308.14352)

#### 2022

- **[IEEE Pervasive Computing]** The Future of Consumer Edge-AI Computing
  <br>*Stefanos Laskaridis, Stylianos I. Venieris, Alexandros Kouris, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2210.10514) [![Talk](https://img.shields.io/badge/Talk-Video-FF0000?logo=youtube&logoColor=white)](https://www.youtube.com/watch?v=WyKxGKy_rnk)

## Benchmarking LLMs on Device

This section focuses on measurements and benchmarking efforts for assessing LLM performance when deployed on device.

### Papers

#### 2026

- Empowering Edge Agents: A Systematic Analysis of Edge-Cloud Collaboration in LLM Agent Execution
  <br>*Pengcheng Huang, Zhenghao Liu, Shixin Ren, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2610.17816) [![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github&logoColor=white)](https://github.com/OpenBMB/EC2-Bench)
- Is Your NPU Ready for LLMs? Dissecting the Hidden Efficiency Bottlenecks in Mobile LLM Inference
  <br>*Guanyu Cai, Ruiming Tian, Lang Yang, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2607.05475)
- LLM Inference at the Edge: Mobile, NPU, and GPU Performance Efficiency Trade-offs Under Sustained Load
  <br>*Pranay Tummalapalli, Sahil Arayakandy, Ritam Pal, Kautuk Kundan*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2603.23640)

#### 2025

- Intelligence Per Watt: Measuring Intelligence Efficiency of Local AI
  <br>*Jon Saad-Falcon, Avanika Narayan, Hakki Orhun Akengin, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2511.07885)
- P/D-Device: Disaggregated Large Language Model between Cloud and Devices
  <br>*Yibo Jin, Yixu Xu, Yue Chen, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2508.09035)
- Sometimes Painful but Promising: Feasibility and Trade-Offs of On-Device Language Model Inference
  <br>*Maximilian Abstreiter, Sasu Tarkoma, Roberto Morabito*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2503.09114) [![DOI](https://img.shields.io/badge/Publication-DOI-555555?logo=doi&logoColor=white)](https://dl.acm.org/doi/abs/10.1145/3788870)
- **[ICLR'25]** PalmBench: A Comprehensive Benchmark of Compressed Large Language Models on Mobile Platforms
  <br>*Yilong Li, Jingyu Liu, Hao Zhang, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2410.05315) [![Publication](https://img.shields.io/badge/Publication-Official-0a7f2e?logo=googlescholar&logoColor=white)](https://proceedings.iclr.cc/paper_files/paper/2025/hash/98eae0f76f52ca57f4f6f7f2f5f1784f-Abstract-Conference.html)
- **[SEC'25]** lm-Meter: Unveiling Runtime Inference Latency for On-Device Language Models
  <br>*Haoxin Wang, Xiaolong Tu, Hongyu Ke, et al.*
  <br>[![DOI](https://img.shields.io/badge/Publication-DOI-555555?logo=doi&logoColor=white)](https://dl.acm.org/doi/abs/10.1145/3769102.3770614)

#### 2024

- Large Language Model Performance Benchmarking on Mobile Platforms: A Thorough Evaluation
  <br>*Jie Xiao, Qianyi Huang, Xu Chen, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2410.03613) [![Publication](https://img.shields.io/badge/Publication-IEEE-00629b?logo=ieee&logoColor=white)](https://ieeexplore.ieee.org/abstract/document/11440122)
- **[EdgeFM @ MobiSys'24]** Large Language Models on Mobile Devices: Measurements, Analysis, and Insights
  <br>*Xiang Li, Zhenyan Lu, Dongqi Cai, et al.*
  <br>[![DOI](https://img.shields.io/badge/DOI-Paper-555555?logo=doi&logoColor=white)](https://dl.acm.org/doi/abs/10.1145/3662006.3662059?casa_token=lSWawSGkqzUAAAAA:QhHsJqnEw4i9v8dCGMtelbulm1PqwfbFW_28x4c64eTjuz4BKA76ag6s0NsnCZPm02UdMF68hd6F)
- MobileAIBench: Benchmarking LLMs and LMMs for On-Device Use Cases
  <br>*Rithesh Murthy, Liangwei Yang, Juntao Tan, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2406.10290)
- **[MobiCom'24]** MELTing point: Mobile Evaluation of Language Transformers
  <br>*Stefanos Laskaridis, Kleomenis Katevas, Lorenzo Minto, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2403.12844) [![DOI](https://img.shields.io/badge/Publication-DOI-555555?logo=doi&logoColor=white)](https://doi.org/10.1145/3636534.3690668) [![Talk](https://img.shields.io/badge/Talk-Video-FF0000?logo=youtube&logoColor=white)](https://www.youtube.com/watch?feature=shared&t=326&v=sohvvDFT3DU) [![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github&logoColor=white)](https://github.com/brave-experiments/MELT-public)

## Mobile-Specific Optimisations

This section focuses on techniques and optimisations that target mobile-specific deployment.

### Papers

#### 2026

- BlinkAgent: Rethinking On-Device VLM Inference for Low-Latency Mobile GUI Agents
  <br>*Chihun Choi, Jungyoon Shin, Hyosu Kim, Sunjae Lee, Sangeun Oh*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.26032)
- MixFold: Sub-4-Bit Mixed-Precision LLM Inference via Output-Channel Grouping on Mobile NPUs
  <br>*Vinnam Kim, Seong Hoon Seo, Junhan Kim, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2611.26976)
- **[ASPLOS'27]** BitLLM: Efficient Low-Bit, Conversion-Hiding LLM Decoding on Mobile GPUs
  <br>*Hangyu Zheng, Zhihao Shu, Kunxiong Zhu, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2611.00547)
- TileWeave: Heterogeneous Tiling for Sparse Prefill on Mobile SoCs
  <br>*Wentao Ni, Hong Cai, Mingu Lee, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2611.00408)
- Learning to Ask: Information Acquisition for SLM-LLM Collaboration, under a budget
  <br>*Yongjun Kim, Xiaoxiao Li, Jaeho Lee*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2610.01236)
- **[EMNLP'26]** Micro Language Models Enable Instant Responses
  <br>*Wen Cheng, Tuochao Chen, Karim Helwani, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2604.19642)
- **[CVPR'26]** Don't Waste Bits! Adaptive KV-Cache Quantization for Lightweight On-Device LLMs
  <br>*Sayed Pedram Haeri Boroujeni, Niloufar Mehrabi, Patrick Woods, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2604.04722) [![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github&logoColor=white)](https://github.com/SayedPedramHaeri/Dont-Waste-Bits)
- **[MobiCom'26]** LeanStream: A Speculate-and-Refine Streaming Framework for Efficient on-Device LLM Inference
  <br>*Renyuan Liu, Yuyang Leng, Kaiyan Liu, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2609.03079)
- **[MobiCom'26]** NPUGen: NPU as KV Generator for Stable Long-Context Mobile LLM Inference
  <br>*Kun Wang, Jiani Cao, Zhenjiang Li*
  <br>[![Conference](https://img.shields.io/badge/Conference-Program-1f6feb?logo=readme&logoColor=white)](https://www.sigmobile.org/mobicom/2026/accepted_papers_schedule.html)
- **[MobiSys'26]** Act Before It's Too Late: Power-Efficient LLM Inference on Mobile Device
  <br>*Haolin Chu, Jinxiao Fan, Jiabin Deng, et al.*
  <br>[![DOI](https://img.shields.io/badge/Publication-DOI-555555?logo=doi&logoColor=white)](https://doi.org/10.1145/3745756.3809208)
- **[ACL'26]** Unlocking the Edge deployment and ondevice acceleration of multi-LoRA enabled one-for-all foundational LLM
  <br>*Sravanth Kodavanti, Sowmya Vajrala, Srinivas Miriyala, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2604.18655)
- MobileMoE: Scaling On-Device Mixture of Experts
  <br>*Yanbei Chen et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2605.27358)
- Quant.npu: Enabling Efficient Mobile NPU Inference for on-device LLMs via Fully Static Quantization
  <br>*Jinghe Zhang et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2605.20295)
- **[MobiSys'26]** ShadowNPU: System and Algorithm Co-design for NPU-Centric On-Device LLM Inference
  <br>*Wangsong Yin, Daliang Xu, Mengwei Xu, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2508.16703) [![DOI](https://img.shields.io/badge/Publication-DOI-555555?logo=doi&logoColor=white)](https://dl.acm.org/doi/abs/10.1145/3745756.3809205)
- Efficient On-Device Diffusion LLM Inference with Mobile NPU
  <br>*Tuowei Wang, Yanfan Sun, Ju Ren*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2606.13740)

#### 2025

- **[NeurIPS'25]** Nemotron-Flash: Towards Latency-Optimal Hybrid Small Language Models
  <br>*Yonggan Fu, Xin Dong, Shizhe Diao, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2511.18890) [![Publication](https://img.shields.io/badge/Publication-Official-0a7f2e?logo=googlescholar&logoColor=white)](https://neurips.cc/virtual/2025/poster/118640)
- **[MobiCom '25]** Elastic On-Device LLM Service
  <br>*Wangsong Yin, Rongjie Yi, Daliang Xu, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2409.09071) [![DOI](https://img.shields.io/badge/Publication-DOI-555555?logo=doi&logoColor=white)](https://doi.org/10.1145/3680207.3765259)
- **[MobiCom '25]** Confidant: Customizing Transformer-based LLMs via Collaborative Training on Mobile Devices
  <br>*Yuhao Chen, Yuxuan Yan, Shuowei Ge, et al.*
  <br>[![DOI](https://img.shields.io/badge/DOI-Paper-555555?logo=doi&logoColor=white)](https://dl.acm.org/doi/10.1145/3680207.3723487)
- **[MobiCom '25]** D2MoE: Dual Routing and Dynamic Scheduling for Efficient On-Device MoE-based LLM Serving
  <br>*Haodong Wang, Qihua Zhou, Zicong Hong, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2504.15299) [![DOI](https://img.shields.io/badge/Publication-DOI-555555?logo=doi&logoColor=white)](https://doi.org/10.1145/3680207.3723493)
- **[CVPR'25 EDGE Workshop]** Scaling On-Device GPU Inference for Large Generative Models
  <br>*Jiuqiang Tang, Raman Sarokin, Ekaterina Ignasheva, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2505.00232) [![Publication](https://img.shields.io/badge/Publication-Official-0a7f2e?logo=googlescholar&logoColor=white)](https://openaccess.thecvf.com/content/CVPR2025W/EDGE/html/Tang_Scaling_On-Device_GPU_Inference_for_Large_Generative_Models_CVPRW_2025_paper.html)
- ROMA: a Read-Only-Memory-based Accelerator for QLoRA-based On-Device LLM
  <br>*Liang Li, Xingke Yang, Wen Wu, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2502.20421)
- **[ASPLOS'25]** Fast On-device LLM Inference with NPUs
  <br>*Daliang Xu, Hao Zhang, Liming Yang, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2407.05858) [![DOI](https://img.shields.io/badge/Publication-DOI-555555?logo=doi&logoColor=white)](https://doi.org/10.1145/3669940.3707239) [![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github&logoColor=white)](https://github.com/UbiquitousLearning/mllm)

#### 2024

- Mixture of Cache-Conditional Experts for Efficient Mobile Device Inference
  <br>*Andrii Skliar, Ties van Rozendaal, Romain Lepert, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2412.00099)
- PhoneLM: An Efficient and Capable Small Language Model Family through Principled Pre-training
  <br>*Rongjie Yi, Xiang Li, Weikai Xie, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2411.05046) [![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github&logoColor=white)](https://github.com/UbiquitousLearning/PhoneLM)
- MobileQuant: Mobile-friendly Quantization for On-device Language Models
  <br>*Fuwen Tan, Royson Lee, Łukasz Dudziak, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2408.13933) [![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github&logoColor=white)](https://github.com/saic-fi/MobileQuant)
- Gemma 2: Improving Open Language Models at a Practical Size
  <br>*Gemma Team, Morgane Riviere, Shreya Pathak, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2408.00118) [![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github&logoColor=white)](https://github.com/google/gemma_pytorch)
- Apple Intelligence Foundation Language Models
  <br>*Tom Gunter, Zirui Wang, Chong Wang, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2407.21075)
- EDGE-LLM: Enabling Efficient Large Language Model Adaptation on Edge Devices via Layerwise Unified Compression and Adaptive Layer Tuning and Voting
  <br>*Zhongzhi Yu, Zheng Wang, Yuhan Li, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2406.15758) [![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github&logoColor=white)](https://github.com/GATECH-EIC/Edge-LLM)
- Phi-3 Technical Report: A Highly Capable Language Model Locally on Your Phone
  <br>*Marah Abdin, Jyoti Aneja, Hany Awadalla, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2404.14219) [![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github&logoColor=white)](https://github.com/microsoft/Phi-3CookBook)
- Transformer-Lite: High-efficiency Deployment of Large Language Models on Mobile Phone GPUs
  <br>*Luchang Li, Sheng Qian, Jie Lu, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2403.20041)
- Gemma: Open Models Based on Gemini Research and Technology
  <br>*Gemma Team, Google DeepMind*
  <br>[![Paper](https://img.shields.io/badge/Paper-Link-1f6feb?logo=readme&logoColor=white)](https://storage.googleapis.com/deepmind-media/gemma/gemma-report.pdf) [![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github&logoColor=white)](https://github.com/google/gemma_pytorch)
- MobiLlama: Towards Accurate and Lightweight Fully Transparent GPT
  <br>*Omkar Thawakar, Ashmal Vayani, Salman Khan, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2402.16840) [![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github&logoColor=white)](https://github.com/mbzuai-oryx/MobiLlama)
- **[ICML'24]** MobileLLM: Optimizing Sub-billion Parameter Language Models for On-Device Use Cases
  <br>*Zechun Liu, Changsheng Zhao, Forrest Iandola, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2402.14905) [![Publication](https://img.shields.io/badge/Publication-Official-0a7f2e?logo=googlescholar&logoColor=white)](https://proceedings.mlr.press/v235/liu24bx.html) [![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github&logoColor=white)](https://github.com/facebookresearch/MobileLLM)
- **[ICML'24]** Rethinking Optimization and Architecture for Tiny Language Models
  <br>*Yehui Tang, Kai Han, Fangcheng Liu, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2402.02791) [![Publication](https://img.shields.io/badge/Publication-Official-0a7f2e?logo=googlescholar&logoColor=white)](https://proceedings.mlr.press/v235/tian24b.html) [![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github&logoColor=white)](https://github.com/YuchuanTian/RethinkTinyLM)
- TinyLlama: An Open-Source Small Language Model
  <br>*Peiyuan Zhang, Guangtao Zeng, Tianduo Wang, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2401.02385) [![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github&logoColor=white)](https://github.com/jzhang38/TinyLlama)

## Applications

### Papers

#### 2024

- Octopus v3: Technical Report for On-device Sub-billion Multimodal AI Agent
  <br>*Wei Chen, Zhiyuan Li*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2404.11459)
- Octopus v2: On-device language model for super agent
  <br>*Wei Chen, Zhiyuan Li*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2404.01744)
- Octopus: On-device language model for function calling of software APIs
  <br>*Wei Chen, Zhiyuan Li, Mingyuan Ma*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2404.01549) [![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Model-FF9D00?logo=huggingface&logoColor=white)](https://huggingface.co/NexaAIDev/Octopus-v1-gemma-7B)

#### 2023

- Revolutionizing Mobile Interaction: Enabling a 3 Billion Parameter GPT LLM on Mobile
  <br>*Samuel Carreira, Tomas Marques, Jose Ribeiro, Carlos Grilo*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2310.01434)
- Towards an On-device Agent for Text Rewriting
  <br>*Yun Zhu, Yinxiao Liu, Felix Stahlberg, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2308.11807)

## Multimodal LLMs

This section refers to multimodal LLMs, which integrate vision or other modalities in their tasks.

### Papers

#### 2026

- Enabling Real-Time Full-Duplex Omni-Modal Inference on Smartphones
  <br>*Hailong Zou, Kaiwen Lin, Maoliang Li, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.21977) [![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github&logoColor=white)](https://github.com/Hailong-Zou/llama.cpp-omni-smartphone)
- WePM: Hierarchical Conflict Reconciliation for Unified MLLMs
  <br>*Zhiqiang Yuan, Qiwei Yan, Liwei Yang, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2611.27365) [![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github&logoColor=white)](https://github.com/Tencent/WePocketModel)
- **[MobiSys'26]** VLMCache: Efficient On-Device Vision-Language Model Inference
  <br>*Yinyuan Zhang, Daliang Xu, Zhiyang Chen, et al.*
  <br>[![DOI](https://img.shields.io/badge/Publication-DOI-555555?logo=doi&logoColor=white)](https://doi.org/10.1145/3745756.3809243)
- Small Vision-Language Models are Smart Compressors for Long Video Understanding
  <br>*Junjie Fei et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2604.08120)

#### 2024

- **[CVPR 2024]** MobileCLIP: Fast Image-Text Models through Multi-Modal Reinforced Training
  <br>*Vasu, Pavan Kumar Anasosalu, Pouransari, Hadi, Faghri, Fartash, et al.*
  <br>[![CVF](https://img.shields.io/badge/CVF-Paper-0A66C2?logo=opencv&logoColor=white)](https://openaccess.thecvf.com/content/CVPR2024/html/Vasu_MobileCLIP_Fast_Image-Text_Models_through_Multi-Modal_Reinforced_Training_CVPR_2024_paper.html)
- TinyLLaVA: A Framework of Small-scale Large Multimodal Models
  <br>*Baichuan Zhou, Ying Hu, Xi Weng, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2402.14289) [![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github&logoColor=white)](https://github.com/DLCV-BUAA/TinyLLaVABench)
- MobileVLM V2: Faster and Stronger Baseline for Vision Language Model
  <br>*Xiangxiang Chu, Limeng Qiao, Xinyu Zhang, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2402.03766) [![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github&logoColor=white)](https://github.com/Meituan-AutoML/MobileVLM)

#### 2023

- MobileVLM : A Fast, Strong and Open Vision Language Assistant for Mobile Devices
  <br>*Xiangxiang Chu, Limeng Qiao, Xinyang Lin, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2312.16886) [![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github&logoColor=white)](https://github.com/Meituan-AutoML/MobileVLM)


## Surveys on Efficient LLMs

This section includes survey papers on LLM efficiency, a topic very much related to deploying in constrained devices.

### Papers

#### 2025

- GenAI at the Edge: Comprehensive Survey on Empowering Edge Devices
  <br>*Mozhgan Navardi, Romina Aalishah, Yuzhe Fu, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2502.15816) [![Publication](https://img.shields.io/badge/Publication-Official-0a7f2e?logo=googlescholar&logoColor=white)](https://ojs.aaai.org/index.php/AAAI-SS/article/view/35586)
- Demystifying Small Language Models for Edge Deployment
  <br>*Zhenyan Lu, Xiang Li, Dongqi Cai, et al.*
  <br>[![ACL](https://img.shields.io/badge/ACL-Paper-4B6BFB?logo=bookstack&logoColor=white)](https://aclanthology.org/2025.acl-long.718/) [![DOI](https://img.shields.io/badge/Publication-DOI-555555?logo=doi&logoColor=white)](https://doi.org/10.18653/v1/2025.acl-long.718)
- Small Language Models (SLMs) Can Still Pack a Punch: A survey
  <br>*Shreyas Subramanian, Vikram Elango, Mecit Gungor*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2501.05465)

#### 2024

- A Comprehensive Survey of Small Language Models in the Era of Large Language Models: Techniques, Enhancements, Applications, Collaboration with LLMs, and Trustworthiness
  <br>*Fali Wang, Zhiwei Zhang, Xianren Zhang, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2411.03350)
- Small Language Models: Survey, Measurements, and Insights
  <br>*Zhenyan Lu, Xiang Li, Dongqi Cai, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2409.15790)
- On-Device Language Models: A Comprehensive Review
  <br>*Jiajun Xu, Zhiyuan Li, Wei Chen, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2409.00088)
- A Survey of Resource-efficient LLM and Multimodal Foundation Models
  <br>*Mengwei Xu, Wangsong Yin, Dongqi Cai, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2401.08092.pdf)

#### 2023

- Efficient Large Language Models: A Survey
  <br>*Zhongwei Wan, Xin Wang, Che Liu, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2312.03863) [![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github&logoColor=white)](https://github.com/AIoT-MLSys-Lab/Efficient-LLMs-Survey)
- Towards Efficient Generative Large Language Model Serving: A Survey from Algorithms to Systems
  <br>*Xupeng Miao, Gabriele Oliaro, Zhihao Zhang, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2312.15234)
- A Survey on Model Compression for Large Language Models
  <br>*Xunyu Zhu, Jian Li, Yong Liu, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2308.07633)


## Training LLMs on Device

This section refers to papers attempting to train/fine-tune LLMs on device, in a standalone or federated manner.

### Papers

### 2026

- Mobile AI Factory: Building Specialized Language Models for Your Mobile Device
  <br>*Evan Li, Krishna Deshpande, Wen Cheng, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2611.13509) [![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github&logoColor=white)](https://github.com/evanly-gh/SLM_Factory)
- MobileSpec: Training Specialist LLMs on Your Phone: Forward-Only Optimization via Block-Spectral Coordinates
  <br>*Liyan Tan, Yequan Zhao, Ziyue Liu, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2611.04797)
- **[MobiCom'26, accepted]** Prism: Efficient Zeroth-Order Fine-Tuning for On-Device LLMs
  <br>*Yongjian Fu, Wenyu Qi, Yizhe Zhao, et al.*
  <br>[![Conference](https://img.shields.io/badge/Conference-Program-1f6feb?logo=readme&logoColor=white)](https://www.sigmobile.org/mobicom/2026/accepted_papers_schedule.html)
- **[MobiSys'26]** FBLayout: Optimizing Memory Layout for Efficient LLM Finetuning on Mobile GPUs
  <br>*Kahou Tam, Wei Niu, Yu Bao, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2607.21624) [![DOI](https://img.shields.io/badge/Publication-DOI-555555?logo=doi&logoColor=white)](https://dl.acm.org/doi/abs/10.1145/3745756.3809214)
- Online-SDFT: Fine-Tuning Small Language Models for Continual Learning On-Device with Self-Distillation
  <br>*I-Ju Lin, Zhang-Wei Hong*
  <br>[![Blog Post](https://img.shields.io/badge/Paper-Link-1f6feb?logo=readme&logoColor=white)](https://lin826.github.io/SLM-Online-SDFT/) [![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github&logoColor=white)](https://github.com/lin826/SLM-Online-SDFT)

### 2025

- **[MobiSys'25]** Never Start from Scratch: Expediting On-Device LLM Personalization via Explainable Model Selection
  <br>*Haoming Wang, Boyuan Yang, Xiangyu Yin, Wei Gao*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2504.13938) [![DOI](https://img.shields.io/badge/Publication-DOI-555555?logo=doi&logoColor=white)](https://doi.org/10.1145/3711875.3729132)
- Computational Bottlenecks of Training Small-scale Large Language Models
  <br>*Saleh Ashkboos, Iman Mirzadeh, Keivan Alizadeh, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2410.19456)
- **[ICML'25]** On-device collaborative language modeling via a mixture of generalists and specialists
  <br>*Dongyang Fan, Bettina Messmer, Nikita Doikov, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2409.13931) [![Publication](https://img.shields.io/badge/Publication-Official-0a7f2e?logo=googlescholar&logoColor=white)](https://proceedings.mlr.press/v267/fan25h.html)
- MobiLLM: Enabling LLM Fine-Tuning on the Mobile Device via Server Assisted Side Tuning
  <br>*Liang Li, Xingke Yang, Wen Wu, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2502.20421)

### 2024

- **[Privacy in Natural Language Processing @ ACL'24]** PocketLLM: Enabling On-Device Fine-Tuning for Personalized LLMs
  <br>*Dan Peng, Zhihui Fu*
  <br>[![ACL](https://img.shields.io/badge/ACL-Paper-4B6BFB?logo=bookstack&logoColor=white)](https://aclanthology.org/2024.privatenlp-1.10.pdf)

#### 2023

- **[MobiCom'23]** Federated Few-Shot Learning for Mobile NLP
  <br>*Dongqi Cai, Shangguang Wang, Yaozong Wu, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2212.05974) [![DOI](https://img.shields.io/badge/Publication-DOI-555555?logo=doi&logoColor=white)](https://doi.org/10.1145/3570361.3613277) [![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github&logoColor=white)](https://github.com/UbiquitousLearning/FeS)
- FwdLLM: Efficient FedLLM using Forward Gradient
  <br>*Mengwei Xu, Dongqi Cai, Yaozong Wu, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2308.13894) [![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github&logoColor=white)](https://github.com/UbiquitousLearning/FwdLLM)
- **[Electronics'24]** Forward Learning of Large Language Models by Consumer Devices
  <br>*Danilo Pietro Pau, Fabrizio Maria Aymone*
  <br>[![Paper](https://img.shields.io/badge/Paper-Link-1f6feb?logo=readme&logoColor=white)](https://www.mdpi.com/2079-9292/13/2/402)
- Federated Fine-Tuning of LLMs on the Very Edge: The Good, the Bad, the Ugly
  <br>*Herbert Woisetschläger, Alexander Isenko, Shiqiang Wang, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2310.03150.pdf)
- Federated Full-Parameter Tuning of Billion-Sized Language Models with Communication Cost under 18 Kilobytes
  <br>*Zhen Qin, Daoyuan Chen, Bingchen Qian, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2312.06353) [![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github&logoColor=white)](https://github.com/alibaba/FederatedScope/tree/FedKSeed)

## Mobile-Related Use-cases

This section includes paper that are mobile-related, but not necessarily run on device.

### Papers

#### 2026

- Xiaomi-GUI-0 Technical Report
  <br>*Wanxia Cao, Chengzhen Duan, Pei Fu, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2606.31410)
- MemGUI-Agent: An End-to-End Long-Horizon Mobile GUI Agent with Proactive Context Management
  <br>*Guangyi Liu, Gao Wu, Congxiao Liu, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2606.19926)
- Beyond the GUI Paradigm: Do Mobile Agents Need the Phone Screen?
  <br>*Li Gu, Zihuan Jiang, Linqiang Guo, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2606.19388)
- CAPED: Context-Aware Privacy Exposure Defense for Mobile GUI Agents
  <br>*Siyu Shen, Fenghao Xu, Wenrui Diao, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2606.12666)
- iOSWorld: A Benchmark for Personally Intelligent Phone Agents
  <br>*Lawrence Keunho Jang, Mareks Woodside, Geronimo Carom, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2606.09764)
- MementoGUI: Learning Agentic Multimodal Memory Control for Long-Horizon GUI Agents
  <br>*Ziyun Zeng, Hang Hua, Bocheng Zou, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2605.18652)
- How Mobile World Model Guides GUI Agents?
  <br>*Weikai Xu, Kun Huang, Yunren Feng, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2605.10347)
- Mem-W: Latent Memory-Native GUI Agents
  <br>*Guibin Zhang, Yaohui Ling, Fanci Meng, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2605.09317)
- ClawMobile: Rethinking Smartphone-Native Agentic Systems
  <br>*Lepeng Zhao, Zhenhua Zou, Shuo Li, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2602.22942)
- Mobile-Agent-v3.5: Multi-platform Fundamental GUI Agents
  <br>*Haiyang Xu, Xi Zhang, Haowei Liu, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2602.16855)
- Anonymization-Enhanced Privacy Protection for Mobile GUI Agents: Available but Invisible
  <br>*Hongchao Du, Shangyu Wu, Qiao Li, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2602.10139)
- MemGUI-Bench: Benchmarking Memory of Mobile GUI Agents in Dynamic Environments
  <br>*Guangyi Liu, Pengxiang Zhao, Yaozhen Liang, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2602.06075)

#### 2025

- Slm-mux: Orchestrating small language models for reasoning
  <br>*Chenyu Wang, Zishen Wan, Hao Kang, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2510.05077)
- Ferret-UI Lite: Lessons from Building Small On-Device GUI Agents
  <br>*Zhen Yang, Zi-Yi Dou, Di Feng, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2509.26539)
- **[NeurIPS'25]** OmniDraft: A Cross-vocabulary, Online Adaptive Drafter for On-device Speculative Decoding
  <br>*Ramchalam Kinattinkara Ramakrishnan, Zhaocong Yuan, Shaojie Zhuo, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2507.02659) [![Publication](https://img.shields.io/badge/Publication-Official-0a7f2e?logo=googlescholar&logoColor=white)](https://neurips.cc/virtual/2025/poster/118052)
- Making Small Language Models Efficient Reasoners: Intervention, Supervision, Reinforcement
  <br>*Xuechen Zhang, Zijian Huang, Chenshun Ni, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2505.07961)
- Small Language Models are the Future of Agentic AI
  <br>*Peter Belcak, Greg Heinrich, Shizhe Diao, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2506.02153)

#### 2024

- Mobile-Agent-v2: Mobile Device Operation Assistant with Effective Navigation via Multi-Agent Collaboration
  <br>*Junyang Wang, Haiyang Xu, Haitao Jia, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2406.01014) [![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github&logoColor=white)](https://github.com/X-PLUG/MobileAgent) [![Demo](https://img.shields.io/badge/Demo-Hugging%20Face-FF9D00?logo=huggingface&logoColor=white)](https://huggingface.co/spaces/junyangwang0410/Mobile-Agent)
- Ferret-UI: Grounded Mobile UI Understanding with Multimodal LLMs
  <br>*Keen You, Haotian Zhang, Eldon Schoop, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2404.05719)
- Mobile-Agent: Autonomous Multi-Modal Mobile Device Agent with Visual Perception
  <br>*Junyang Wang, Haiyang Xu, Jiabo Ye, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2401.16158) [![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github&logoColor=white)](https://github.com/X-PLUG/MobileAgent)
- **[MobiCom'24]** MobileGPT: Augmenting LLM with Human-like App Memory for Mobile Task Automation
  <br>*Sunjae Lee, Junyoung Choi, Jungjae Lee, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2312.03003) [![DOI](https://img.shields.io/badge/Publication-DOI-555555?logo=doi&logoColor=white)](https://doi.org/10.1145/3636534.3690682)
- **[MobiCom'24]** AutoDroid: LLM-powered Task Automation in Android
  <br>*Hao Wen, Yuanchun Li, Guohong Liu, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2308.15272) [![DOI](https://img.shields.io/badge/Publication-DOI-555555?logo=doi&logoColor=white)](https://doi.org/10.1145/3636534.3649379) [![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github&logoColor=white)](https://github.com/MobileLLM/AutoDroid)

#### 2023

- [NeurIPS'23] AndroidInTheWild: A Large-Scale Dataset For Android Device Control
  <br>*Christopher Rawles, Alice Li, Daniel Rodriguez, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2307.10088) [![Publication](https://img.shields.io/badge/Publication-Official-0a7f2e?logo=googlescholar&logoColor=white)](https://proceedings.neurips.cc/paper_files/paper/2023/hash/bbbb6308b402fe909c39dd29950c32e0-Abstract-Datasets_and_Benchmarks.html) [![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github&logoColor=white)](https://github.com/google-research/google-research/tree/master/android_in_the_wild)
- GPT-4V in Wonderland: Large Multimodal Models for Zero-Shot Smartphone GUI Navigation
  <br>*An Yan, Zhengyuan Yang, Wanrong Zhu, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2311.07562) [![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github&logoColor=white)](https://github.com/zzxslp/MM-Navigator)

#### Older

- [ACL'20] Mapping Natural Language Instructions to Mobile UI Action Sequences
  <br>*Yang Li, Jiacong He, Xin Zhou, et al.*
  <br>[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2005.03776) [![Publication](https://img.shields.io/badge/Publication-Official-0a7f2e?logo=googlescholar&logoColor=white)](https://aclanthology.org/2020.acl-main.729/)

## Benchmarks

* [ExoLabs Benchmarks](https://benchmarks.exolabs.net/)
* [Qualcomm AI Hub](https://aihub.qualcomm.com/mobile/models)

## Leaderboards

* [HF Open LLM Leaderboard](https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard)
* [FlowerTune LLM Leaderboard](https://flower.ai/benchmarks/llm-leaderboard/)
* [MLPerf Inference: Mobile Benchmark Suite](https://mlcommons.org/benchmarks/inference-mobile/) (includes [on-device LLM tests in v6.0](https://mlcommons.org/2026/06/mlperf-mobile-v6/))
* [Pipette - On-Device Foundation Model Benchmarks](https://pipette.liquid.ai/)
* [DeviceMark - On-Device LLM Leaderboard](https://devicemark.github.io/) (iPhone)

## Books and Courses

* [MIT 6.5940: TinyML and Efficient AI Computing (Fall 2026)](https://hanlab.mit.edu/course)
* [Introduction to On-Device AI](https://www.deeplearning.ai/courses/introduction-to-on-device-ai) by DeepLearning.AI and Qualcomm
* [AI at the Edge: Solving Real-World Problems with Embedded Machine Learning](https://www.oreilly.com/library/view/ai-at-the/9781098120191/titlepage01.html) by Daniel Situnayake and Jenny Plunkett
* [Edge AI Engineering](https://mjrovai.github.io/EdgeML_Made_Ease_ebook/) by Marcelo Rovai
* [Machine Learning Systems: Principles and Practices of Engineering Artificially Intelligent Systems](https://mlsysbook.ai/) by Vijay Janapa Reddi

## Industry Announcements

* [Apple - Third Generation of Apple Foundation Models (2026)](https://machinelearning.apple.com/research/introducing-third-generation-of-apple-foundation-models)
* [Apple - Updates to On-Device and Server Foundation Language Models (2025)](https://machinelearning.apple.com/research/apple-foundation-models-2025-updates)
* [WWDC'24 - Apple Foundation Models](https://machinelearning.apple.com/research/introducing-apple-foundation-models)
* [PyTorch - ExecuTorch 1.0](https://pytorch.org/blog/introducing-executorch-1-0/)
* [Google AI Edge - Small Language Models, Multimodality, RAG, and Function Calling](https://developers.googleblog.com/google-ai-edge-small-language-models-multimodality-rag-function-calling/)
* [Google - LLMs On-Device with MediaPipe and TFLite](https://developers.googleblog.com/en/large-language-models-on-device-with-mediapipe-and-tensorflow-lite/)
* [Qualcomm - The future of AI is Hybrid](https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/Whitepaper-The-future-of-AI-is-hybrid-Part-1-Unlocking-the-generative-AI-future-with-on-device-and-hybrid-AI.pdf)
* [ARM - Generative AI on mobile](https://community.arm.com/arm-community-blogs/b/ai-and-ml-blog/posts/generative-ai-on-mobile-on-arm-cpu)

## Related Organized Workshops

* [SLM-Agents @ NeurIPS'26](https://slmw2026.github.io/): 1st Workshop on SLMs for Agentic Systems
* [Resource-Aware Agentic AI @ NeurIPS'26](https://resource-aware-workshop.github.io/): Workshop on Resource-Aware Agentic AI
* [CoDA @ NeurIPS'26](https://coda-neurips2026.github.io/): Closed-Loop Co-Design for Efficient Agentic AI
* [On-Device Intelligence @ NeurIPS'26](https://odi2026.github.io/): Foundation Models under Real-World Constraints
* [AdaptFM @ ICML'26](https://adaptfm.gitlab.io/): Resource-Adaptive Foundation Model Inference
* [ECV @ CVPR'26](https://ecv-workshop.github.io/): 9th Workshop on Efficient Deep Learning for Computer Vision
* [EDGE @ CVPR'26](https://cvpr26-edge.github.io/): Efficient and On-Device Generation
* [Efficient Reasoning @ NeurIPS'25](https://efficient-reasoning.github.io/): 1st Workshop on Efficient Reasoning
* [EdgeFM @ MobiCom'25](https://edgefm.github.io/2025/index.html): Edge and Mobile Foundation Models
* [Binary Networks @ ICCV'25](https://binarynetworks.io/): Binary and Extreme Quantization for Computer Vision
* [TTODLer-FM @ ICML'25](https://ttodlerfm.gitlab.io/): Tiny Titans: The next wave of On-Device Learning for Foundational Models (TTODLer-FM)
* [ES-FoMO @ ICML'25](https://es-fomo.com/): Efficient Systems for Foundation Models
* [EDGE @ CVPR'25](https://cvpr25-edge.github.io/): 2nd Workshop on Efficient and On-Device Generation
* [SLLM @ ICLR'25](https://sites.google.com/view/sllm-iclr-2025): Workshop on Sparsity in LLMs: Deep Dive into Mixture of Experts, Quantization, Hardware, and Inference
* [MCDC @ ICLR'25](https://sites.google.com/view/mcdc2025/): Workshop on Modularity for Collaborative, Decentralized, and Continual Deep Learning
* [SCOPE @ ICLR'25](https://scope-workshop.github.io/): Scalable Optimization for Efficient and Adaptive Foundation Models
* [ENLSP-IV @ NeurIPS'24](https://neurips2024-enlsp.github.io/): 4th Workshop on Efficient Natural Language and Speech Processing
* [Adaptive Foundation Models @ NeurIPS'24](https://adaptive-foundation-models.org/)

## Related Awesome Repositories

If you want to read more about related topics, here are some tangential awesome repositories to visit:

* [NexaAI/Awesome-LLMs-on-device](https://github.com/NexaAI/Awesome-LLMs-on-device) on LLMs on Device
* [FairyFali/SLMs-Survey](https://github.com/FairyFali/SLMs-Survey) on Small Language Models
* [Hannibal046/Awesome-LLM](https://github.com/Hannibal046/Awesome-LLM) on Large Language Models
* [KennethanCeyer/awesome-llm](https://github.com/KennethanCeyer/awesome-llm) on  Large Language Models
* [HuangOwen/Awesome-LLM-Compression](https://github.com/HuangOwen/Awesome-LLM-Compression) on Large Language Model Compression
* [csarron/awesome-emdl](https://github.com/csarron/awesome-emdl) on Embedded and Mobile Deep Learning


## Contribute

Contributions welcome! Read the [contribution guidelines](contributing.md) first.
