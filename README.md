# Arabic Fact-Checking Agent (claim → evidence → verdict → explanation)

NLP final project, AASTMT College of AI (Dr. Hany Hanafy, Eng. Belal Sameh), Fall 2026.

## What is in this folder

| Path | What it is |
|---|---|
| `Arabic_Fact_Checking_Agent.ipynb` | **Main submission notebook.** It is documented with Markdown and has all outputs saved. Run it top to bottom. |
| `afc/` | The project package. The notebook writes each module with `%%writefile`, so the notebook is the single source of truth. |
| `app.py` | Gradio web demo (verdict, cited evidence and agent trace). |
| `scripts/pretrain_mlm.py` | Stage 0: trains the WordPiece tokenizer and MLM-pre-trains AraMiniBERT. The notebook calls the same functions if the checkpoint is missing. |
| `artifacts/` | Trained weights, FAISS index, passages, configuration and result tables. |
| `figures/` | All plots produced by the notebook. |
| `data/raw/` | AraStance, ANS and ASTD (public research datasets; see the licence notes in the notebook). **Not stored in the repo**: run `bash scripts/get_data.sh` to download them. |
| `demo_video/` | Recording of the Gradio demo app (`demo_app_recording.mp4`). |

## How to run

```bash
pip install -r requirements.txt
bash scripts/get_data.sh          # downloads AraStance, ANS and ASTD into data/raw/
# optional (~40 min on CPU): re-run MLM pre-training; otherwise the saved checkpoint is used
python scripts/pretrain_mlm.py
# full pipeline (~50 min on a 2-core CPU)
jupyter nbconvert --to notebook --execute Arabic_Fact_Checking_Agent.ipynb --output Arabic_Fact_Checking_Agent.ipynb --ExecutePreprocessor.timeout=-1
# quick smoke test of the whole code path on small subsets (~10 min)
AFC_QUICK=1 jupyter nbconvert --to notebook --execute Arabic_Fact_Checking_Agent.ipynb --output smoke_test.ipynb
# web demo
python app.py
```
