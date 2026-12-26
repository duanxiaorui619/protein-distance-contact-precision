# Lower distance loss can coincide with lower precision in long-range protein contact prediction

**Rui Duan · Beijing Normal University**  
[Reproduction archive](https://github.com/duanxiaorui619/protein-distance-contact-precision/releases/download/v1.0.0/Additional_Reproduction.zip) · [SHA-256 checksum](https://github.com/duanxiaorui619/protein-distance-contact-precision/releases/download/v1.0.0/SHA256SUMS.txt) · [Release v1.0.0](https://github.com/duanxiaorui619/protein-distance-contact-precision/releases/tag/v1.0.0)

Which model would you choose if you could inspect only a short list of predicted contacts? We scored distance distributions and contact shortlists on the same long-range residue pairs in 299 protein chains. In the primary comparison, the constant-input control had lower distance loss. The sequence model retrieved more contacts in the top ⌊L/5⌋ pairs, where L is chain length.

| Mean across chains at epoch 40 | Sequence input | Constant input |
| --- | ---: | ---: |
| Distance negative log likelihood (nats, lower is better) | 4.031 | 3.930 |
| Contact precision at ⌊L/5⌋ (higher is better) | 5.40% | 2.84% |

The [primary row](source/epoch40.csv) has `origin=archive` and `architecture=pairtrack`. The five model pairs used 8,783 shortlist positions per fit across the 299 chains. Chain means give each chain equal weight. The pooled hit rate instead gives each shortlist position equal weight.

## Inspect the evidence

| Question | Files |
| --- | --- |
| How do the five fits and individual chains compare? | [Paired fits](source/primary_repeats.csv) · [Per-chain estimates](source/chains.csv) |
| What changes at 1,024 and 4,096 training chains? | [Equal epochs and equal updates](source/paired_changes.csv) · [Intervals](results/decision.csv) |
| Where does the loss difference arise? | [Loss components](source/losses.csv) · [Pooled regions](results/pooled_regions.csv) |
| How were the figures drawn? | [Seven figures](figures/) · [Source tables](source/) · [Plotting script](code/figures.py) |
| How were inputs and methods defined? | [Data guide](DATA_GUIDE.md) · [Environments](ENVIRONMENT.md) · [Sources and credits](SOURCES.md) |

## Reproduce the results

1. Download **Additional_Reproduction.zip** and **SHA256SUMS.txt** from [release v1.0.0](https://github.com/duanxiaorui619/protein-distance-contact-precision/releases/tag/v1.0.0). GitHub's automatic source archives contain the browsing files only. The named release asset includes the evaluation inputs, training and screening records, per-chain arrays, bootstrap indices, model weights and code.
2. Verify the ZIP against the release checksum using `sha256sum -c SHA256SUMS.txt` or compare `Get-FileHash .\Additional_Reproduction.zip -Algorithm SHA256` with the value below. Extract the archive to a new empty directory.
3. From the extracted directory, run these commands in a fresh Python 3.11 environment with assertions enabled. Choose an output path that does not exist.

```sh
python -m pip install -r requirements/statistics.txt
python -B code/rebuild.py . ../recalculation
```

The statistical check uses the saved scores and requires no training or GPU. Inspect `../recalculation/checks.json` for comparisons of 16 result tables and 16 display tables. See the README inside the release asset for the separate inference, training and screening checks.

The archive contains 720 saved states. Of these, 560 were evaluated on the new panel and 160 were additional development candidates. The archive also contains data on the earlier 300-chain discovery set. Only the 299 retained evaluation chains enter the primary comparison.

**SHA-256 of Additional_Reproduction.zip**

```text
60b92d8b59013e81acdd279a1f778f2989cf0aaf3f32cb0f1a22a1064b5d8d82
```

## Citation and provenance

Cite Rui Duan, the study title, [version v1.0.0](https://github.com/duanxiaorui619/protein-distance-contact-precision/releases/tag/v1.0.0) and the revision you used. [CITATION.cff](CITATION.cff) supplies the software citation. [SOURCES.md](SOURCES.md) identifies the earlier research materials and describes what changed. Retain the [software notices](LICENSE) and [data attribution](LICENSE-DATA) when reusing those materials.
