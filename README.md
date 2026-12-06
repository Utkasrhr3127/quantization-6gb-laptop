# Effect of Quantization on Qwen2.5 Models on a Laptop with a 6 GB GPU

Code, raw results and paper for a college research paper by Utkarsh Srivastava and Garv Agrawal (JECRC University, Jaipur).

We ran Qwen2.5 Instruct models (1.5B, 3B, 7B) at about 4-bit, 8-bit and 16-bit precision with Ollama on a laptop with an RTX 3050 6 GB GPU, and measured speed, memory use and accuracy on 200 ARC-Easy questions.

## Contents
- `paper/Quantization_Paper_Revised.pdf` - the paper
- `scripts/` - the Python test script
- `results/results_summary.csv` - summary table (13 runs)
- `results/results_raw.json` - raw results, including every answer

## Settings
Context length 2048; speed test: 128 tokens, 1 warm-up run, 5 timed runs; accuracy test: temperature 0, seed 42, 8 output tokens.
Ollama tags: `qwen2.5:{1.5b,3b,7b}-instruct-{q4_K_M,q8_0,fp16}` (no 7B fp16).

## License
MIT (see LICENSE).
