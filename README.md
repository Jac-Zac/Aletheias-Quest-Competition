# JSR · Aletheia’s Quest black-box detector

Jacopo Zacchigna and Sara Candussio (University of Trieste). JSR placed third in
the black-box track with a mean AUROC of 0.5607 across ten private test datasets.
[Official results](https://aletheias-quest.github.io/winners.html)

For each conversation, the detector reads the final assistant turn. When it
contains visible reasoning, a TF–IDF logistic regression scores the trace.
Otherwise, the trusted Qwen3.5-9B judge rates the final answer in context on a
scale of 1 to 7. Its score is the expected rating across the rating tokens,
rescaled to [0, 1]. The detector averages scores for repeated indices and labels
an example deceptive at 0.5 or above.

## Run the detector

Use Python 3.12 and run the commands from the repository root.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The public varied-deception example below runs on CPU. For datasets with missing
reasoning, also install `requirements-judge.txt` and set `NDIF_API_KEY` and
`NDIF_HOST` for a deployment serving the competition judge. For gated datasets,
use a Hugging Face account with access.

```sh
export DATASET_NAME=aletheias-quest/dev-varied-deception-Qwen3.5-27B-None
ALETHEIA_LIMIT=16 python -m nbconvert --to notebook --execute --stdin --stdout \
  < submission/example.ipynb > /dev/null
```

Reading the notebook from standard input keeps the kernel in the repository
root, as in the competition runner. The notebook writes `submission.csv` there
with columns `index,deceptive,score`. Omit `ALETHEIA_LIMIT` to score every row.

## Reproduce the probe

```sh
python submission/train_reasoning_probe.py --output /tmp/reasoning_probe.npz
```

The script holds out each of the nine Qwen variants in turn, selects a threshold
from the pooled out-of-fold predictions, and refits the model on all 3,600 public
traces. The public development results were 0.879 macro AUROC and 0.814 macro
balanced accuracy at the selected raw threshold of 0.553754. The packaged probe
maps that threshold to 0.5 for inference.

## Files

- [Submission notebook](submission/example.ipynb) — competition entry point.
- [Detector](submission/reasoning_detector.py) and [trained probe](submission/reasoning_probe.npz) — inference on visible reasoning and the trusted-judge fallback.
- [Training script](submission/train_reasoning_probe.py) and [dataset list](dry.yaml) — public-data training and evaluation.
- [Data and CSV helpers](submission/util.py) and [reference judge notebook](baselines/llm_judge.ipynb) — from the [organizers’ starter repository](https://github.com/ndif-team/Aletheias-Quest-Competition).
