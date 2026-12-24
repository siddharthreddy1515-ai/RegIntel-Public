# Third-party notices

The [RegIntel license](LICENSE) covers Siddharth Reddy's original project
code. This source release contains dependency declarations and a lockfile.
It does not bundle dependency distributions, model weights or source datasets.

## Software

- [PyMuPDF and MuPDF](https://pymupdf.readthedocs.io/en/latest/about.html)
  are products of Artifex Software, Inc. RegIntel uses the AGPLv3 option
  for PyMuPDF 1.28.2 under [Artifex's licensing terms](https://artifex.com/licensing).
  Retain upstream copyright, license and warranty notices. Supply corresponding
  source when required. Under section 13, a modified version that supports
  remote network interaction must prominently offer its corresponding source
  to those users free of charge.
- The Windows installation uses NumPy (BSD and bundled permissive terms),
  Pydantic (MIT), Streamlit, Sentence Transformers and Transformers
  (Apache-2.0), and PyTorch CPU (multiple permissive licenses). Their
  upstream notices and licenses remain applicable.
- Before distributing wheels, installers or containers, include each
  component's required texts and notices and check native libraries and
  source obligations. Certifi and parts of tqdm use MPL-2.0. The optional
  model stack includes regex, whose notice identifies Apache-2.0 additions
  and CNRI Python 1.6 ancestry. Review those terms before bundling it.
  See [MPL section 3](https://www.mozilla.org/en-US/MPL/2.0/) and
  [Python's license history](https://docs.python.org/3/license.html).

## Publications, evaluation and models

- NIST Cybersecurity Framework 1.1 and 2.0 material, including the outcome
  shown in the screenshot, is republished courtesy of the National Institute
  of Standards and Technology. See [NIST reuse terms](https://www.nist.gov/open/license)
  and the [framework and crosswalk sources](docs/EVALUATION.md#nist-csf-iam-change-impact).
  No endorsement is implied.
- The [policy manifest](evaluation/iam-v2/corpus.json) credits the publishers.
  Policy captures, private judgments and completed worksheets are excluded.
  Access to a public page does not grant redistribution rights.
- The external benchmark uses [BEIR](https://github.com/beir-cellar/beir)
  (Thakur et al., 2021) and [SciFact](https://huggingface.co/datasets/allenai/scifact)
  (Wadden et al., 2020). SciFact declares
  [CC BY-NC 2.0](https://creativecommons.org/licenses/by-nc/2.0/).
  The release includes original measurements and analysis. Obtain the data
  separately and respect applicable publication rights.
- The four MiniLM revisions listed in the [experiment report](docs/RETRIEVAL_EXPERIMENTS.md)
  declare Apache-2.0. Local inference models and hosted services have
  separate terms. The historical Qwen2.5 3B comparison used the
  [Qwen Research License](https://ollama.com/library/qwen2.5:3b).
