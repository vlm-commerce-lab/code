# Cross-Marketplace E-Commerce Extraction: OCR vs OCR+LLM vs Direct VLM

Code for the paper *"Vision-Language Model Approach for Cross-Marketplace E-Commerce
Extraction: Benchmarking Against OCR and OCR+LLM Pipelines"*.

The task is to extract product-name and selling-price pairs from search-result
screenshots of Lazada, Shopee, and Tokopedia.

| Method | Description | Code |
|---|---|---|
| OCR Baseline | EasyOCR, regex price detection, spatial grouping, struck-through price removal | `src/ocr_baseline.py` |
| OCR+LLM | EasyOCR output as layout-preserving text, structured by an LLM | `src/ocr_llm.py` |
| Direct VLM | Screenshot sent directly to a vision-language model | `src/direct_vlm.py` |

All methods share the same evaluation (`src/evaluation.py`): Hungarian matching with
score `0.7 * name token F1 + 0.3 * price match`, threshold 0.35.

## Repository layout

```
prompts/            prompts sent to the model
src/                pipelines and evaluation
run_experiment.py   run the methods and save per-image results
make_tables.py      build Tables 3-6
data/<Marketplace>/ ground_truth/*.json (images/ is not distributed)
results/            outputs
```

## Data

Screenshots are not redistributed because of copyright and marketplace terms of service.
To run the code, place your own screenshots in `data/<Marketplace>/images/`.

Ground-truth format (one JSON file per image):

```json
{
  "image_id": "IMG001",
  "filename": "IMG001.png",
  "products": [
    {"card_position": 1, "product_name": "Example Monitor 24 inch",
     "price_text": "Rp1.500.000", "normalized_price": 1500000}
  ]
}
```

## Usage

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=...          # never commit API keys

python run_experiment.py --marketplace Lazada --method all
python run_experiment.py --marketplace Shopee --method all
python run_experiment.py --marketplace Tokopedia --method all
python make_tables.py
```

## Choosing a model provider

Any OpenAI-compatible API with image input works.

```bash
# OpenAI (default)
export OPENAI_API_KEY=...
python run_experiment.py --marketplace Shopee --model gpt-6.2-sol

# Google Gemini
export GEMINI_API_KEY=...
python run_experiment.py --marketplace Shopee --provider gemini --model gemini-3.8-flash \
    --output-dir results/gemini

# Other compatible services or local servers
export LLM_BASE_URL=https://your-endpoint/v1
export LLM_API_KEY=...
python run_experiment.py --marketplace Shopee --provider custom --model your-model \
    --output-dir results/custom
```

Use a separate `--output-dir` per model so results are not overwritten, and pass the same
folder to `make_tables.py --results-dir`. Tables need all three methods and marketplaces.

`--method` accepts `baseline`, `ocr_llm`, `vlm`, or `all`. EasyOCR runs on CPU unless
`--gpu` is given. `.env.example` lists the variables; export them in your shell
(the scripts do not read `.env` files).

In Google Colab:

```python
import os
from google.colab import userdata
os.environ["OPENAI_API_KEY"] = userdata.get("OPENAI_API_KEY")
!python run_experiment.py --marketplace Shopee --data-dir /content/drive/MyDrive/ocr_vlm \
    --output-dir /content/drive/MyDrive/ocr_vlm/results
```

## Reproducibility notes

- Paper experiments: `gpt-6.2-sol`, temperature 0, called through `https://api.aisubs.id/v1`,
  a third-party OpenAI-compatible provider. Other providers or models may give different results.
- Model outputs and latency can differ between runs and providers.
- Library versions are not pinned.
- This code was reorganized from the original Colab notebook. Extraction rules, prompts,
  and metrics
  are unchanged. The unused `tool_choice="none"` argument was removed for provider compatibility.
