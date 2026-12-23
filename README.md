# SpanBench: When Does Bidirectional Generation Help?

*Masked Diffusion for Multi-Span Infilling and Local Editing*

[arXiv:2612.34167](https://arxiv.org/abs/2612.34167) · [PDF](https://arxiv.org/pdf/2612.34167) · [Interactive results](https://moonshot-s.github.io/spanbench/) · [Data](https://moonshot-s.github.io/spanbench/spanbench-results.zip) · [Citation](#citation)

Ashraf Shaik, CoreWeave. An earlier version was accepted as a poster at the [DiffuLM Workshop at NeurIPS 2026](https://openreview.net/forum?id=tTHr8fPbXm).

SpanBench tests whether a model can fill several gaps consistently and limit a rename to marked words. The tasks use Python programs and English Wikipedia passages. Most infilling tasks need a single name repeated at every gap. Tasks involving a function definition and its calls require compatible parameter and argument lists.

On 29 development programs with eight gaps, Dream-Coder solved all 29 with one mask per gap and 21 with three. With a three-token hint, Qwen solved six programs when asked for each fill separately and 21 when asked for all eight together. These comparisons show why both mask length and the way the editor asks for fills matter.

## Check the published counts

Use Python 3.10 or later. The table checker uses only the standard library. It reads the CSV files without running a model or executing any generated program.

- From the repository root or the extracted code ZIP, run `python3 analysis/check_tables.py`.
- From the extracted results ZIP, run `python3 check_tables.py`.

Leave Python assertions enabled. The checker stops on the first mismatch. The data dictionary is in `results/README.txt` in the repository or `README.txt` beside the CSV files in the results download.

## Run the tests

From the directory containing `pyproject.toml`, run these commands in a fresh environment.

```sh
python3 -m pip install -e '.[dev]'
python3 -m pytest tests
```

The tests use small local examples and scripted model responses. They need no model weights or API keys.

## Read the implementation

- `spanbench/generation/` selects identifiers, argument lists and repeated names. A gap has both a character range and a number of mask tokens.
- `spanbench/runners/` implements joint and separate JSON requests, fill-in-the-middle generation and masked diffusion. The adapter notes in `docs/` cover supported gap patterns and tokenizer versions.
- `spanbench/verifiers/` checks fills and runs Python tests. For renames, the original verifier counts mentions. A duplicated replacement can hide a missed target. The exact scorer compares the complete document with the expected edit. It is in `analysis/exact.py` in the repository or `exact.py` alongside the results.
- `python3 -m spanbench.harness --help` lists the run options. `python3 -m spanbench.report --help` lists the options for summarizing a run. The report's figure numbers refer to its own plots.

## Build new task files

Only run the builders and code verifier in an isolated environment. They execute Python from the source programs or model outputs. The timeout limits running time but does not restrict access to the host.

```sh
python3 scripts/build_dataset.py --target 1200
python3 heldout/build_heldout.py
```

The second command reads the development records produced by the first. The builders fetch public source files when no cache is available. The resulting task counts may differ from the published counts if the sources have changed. The source manifests in the results directory identify the original inputs.

## Analysis files

The repository and code download include `analysis/` and `results/`. To draw the figures from the included tables, install Matplotlib and run `python3 analysis/figures.py`. This writes three PDFs to `src/`.

Scripts that replay predictions require the archived datasets and model logs. These are excluded from the public downloads. With those inputs available, set `SPANBENCH_ROOT` to the directory containing `data/`, `runs/` and `heldout/`. The statistical analysis also needs NumPy. Rebuilding the tasks alone cannot recover the saved model responses.

## Citation

[Download BibTeX](https://moonshot-s.github.io/spanbench/spanbench.bib) · [DOI](https://doi.org/10.48550/arXiv.2612.34167)

```bibtex
@misc{shaik2026spanbench,
  author = {Shaik, Ashraf},
  title = {{SpanBench}: When Does Bidirectional Generation Help?
           Masked Diffusion for Multi-Span Infilling and Local Editing},
  year = {2026},
  eprint = {2612.34167},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  doi = {10.48550/arXiv.2612.34167},
  url = {https://arxiv.org/abs/2612.34167}
}
```

## Contact

For questions about the code or reuse, contact Ashraf Shaik at ashaik@coreweave.com. This distribution includes no software license.
