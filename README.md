# CallCheck

**How far can you trust a small Whisper model on a bad Telugu phone line?**

CallCheck is a measurement study. It takes Telugu speech from FLEURS, pushes it through the kinds of damage a real call adds (background noise, the 8 kHz telephone band, GSM, G.711 mu-law and Opus), and asks three questions of each Whisper model:

1. How many words does it get wrong?
2. Does it invent text that was never said?
3. When it says it is sure, is it right?

It then tests two fixes that need no retraining: one temperature for the model's scores, learned once on clean audio, and a filter that holds back transcripts the model is unsure about.

Everything is inference only and was run on a single laptop GPU (RTX 3050, 4 GB).

## Headline numbers

All on 200 held-out FLEURS Telugu test utterances, with 95% bootstrap intervals in `results/ci.csv`.

| | Zero-shot Whisper small | Telugu fine-tuned Whisper small |
|---|---|---|
| WER, clean audio | 151% | 26.3% |
| WER, simulated phone call | n/a | 51.3% |
| Output in Telugu script | 4% of letters | >99.8% of letters |
| Word-level ECE, clean / phone call | n/a | 0.084 / 0.083 |
| ECE after clean-audio temperature, clean | n/a | 0.043 |
| Filter: clips held back, clean / phone call | n/a | 12% / 83% |

What surprised us: the fine-tuned models are a little overconfident from the start, but bad audio does not make that worse. Their confidence drops roughly as fast as their accuracy does, so it stays useful for deciding which transcripts to trust. A blind check by a native Telugu speaker on 24 transcripts agrees (rating vs confidence, Spearman 0.64).

## Models

| Label | Checkpoint |
|---|---|
| zs-tiny / zs-base / zs-small | `openai/whisper-{tiny,base,small}` |
| ft-tiny / ft-base / ft-small | `vasista22/whisper-telugu-{tiny,base,small}` |

Note: the fine-tuned checkpoints saw the FLEURS train and dev splits during training. The test sentences are new to them but come from the same corpus, so their scores are a best case.

## Conditions (15)

`clean`, white and babble noise at 20, 10, 5 and 0 dB SNR, `nb8k` (300 to 3400 Hz), `mulaw`, `gsm`, `opus_16k`, `opus_8k`, and `phone_call` (babble at 10 dB, then the 8 kHz band, then GSM). Babble is made from FLEURS **train** clips, so no test speech leaks in as noise.

## Repository layout

```
notebooks/
  01_pilot_zeroshot_vs_finetuned.ipynb   50-clip go / no-go check, Telugu-safe normaliser
  02_degradation_study.ipynb             15 conditions x 3 fine-tuned models, calibration, filter
  03_statistics_and_calibration.ipynb    200-clip test set, 150-clip calibration split,
                                         bootstrap CIs, paired tests, sensitivity analysis
results/      summary, calibration, coverage, confidence intervals, paired tests, sensitivity
figures/      all plots as PNG and PDF
human_eval/   the 24 blind ratings (0 = not usable, 1 = partly, 2 = fully usable)
```

## Running it

```bash
python -m venv callcheck && source callcheck/bin/activate      # Windows: callcheck\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

FFmpeg with `libgsm` and `libopus` must be on your PATH (`ffmpeg -codecs` should list `gsm`, `libopus` and `pcm_mulaw`).

Run the notebooks in order; each one reads the outputs of the one before it.

```bash
export CALLCHECK_CACHE=/path/outside/any/synced/folder   # audio + inference cache, about 1 GB
jupyter nbconvert --to notebook --execute notebooks/01_pilot_zeroshot_vs_finetuned.ipynb
jupyter nbconvert --to notebook --execute notebooks/02_degradation_study.ipynb
jupyter nbconvert --to notebook --execute notebooks/03_statistics_and_calibration.ipynb
```

Set `CALLCHECK_SMOKE=1` for a quick run on a handful of clips. On an RTX 3050 the full pipeline takes about 3 hours.

### Reproducibility notes

- Seeds are fixed and the exact clip indices are in `results/split_ids.json`. Test and calibration splits do not overlap.
- Greedy decoding in fp16 gives identical output for a fixed batch layout. Changing the batch layout changed 12 of 2,250 transcripts (0.53%), all in noisy conditions. All reported numbers use one layout.
- Text is normalised without deleting Telugu vowel signs or the virama. Whisper's default normaliser deletes them and makes Telugu error rates look lower than they are.

## Data and licences

- Code: MIT (see `LICENSE`).
- FLEURS audio and transcripts: CC BY 4.0, Google. No audio is redistributed here; the notebooks download it from Hugging Face.
- Model checkpoints: see the licences on their Hugging Face pages.

## Authors

Suresh Kumar Chelliah, Aditya Joshi, Ajay Bhaskar Reddy
Department of Computational Intelligence, SRM Institute of Science and Technology, Chennai, India

A paper describing this work has been submitted for review. Citation details will be added here once it is published.
