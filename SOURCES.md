# Sources, credits and coordinate versions

## Structures

Experimental structure records come from the worldwide Protein Data Bank (wwPDB). Credit the depositors and the primary experimental papers for the entries you use. The [RCSB PDB usage policy](https://www.rcsb.org/pages/policies) identifies the [CC0 dedication](https://creativecommons.org/publicdomain/zero/1.0/) for PDB archive data. An integrated resource can have separate terms.

* `validation/structure_references.csv` and `training/structure_references.csv` give the accession, a link to the entry, the PDB DOI, source file hash, author chain and available primary citation metadata for the 299 and 4,264 chains. The field `doi` is for the associated paper and `pdb_doi` for the structure. When a DOI spanned lines in a legacy record, its parts were joined at the line break. Missing article fields remain blank. Follow the entry links for updates.
* `development/entry_links.csv` covers the 66 development chains. `discovery/entry_links.csv` covers the historical training lists. `discovery/structure_references.csv` identifies the 300 earlier evaluation entries.
* Full sequences were retained. Derived position tables and Cα arrays use the first model. A missing coordinate does not close the gap in sequence indices. The coordinates, mappings and labels in this archive are tied to specific source versions. A subsequent revision of the same accession can differ.

## Annotations and searches

`screen/sources.csv` gives the input addresses, retrieval date, server modification times and hashes for the PDB catalog, sequences, replacement list and annotation downloads. The source labels in the archive are derived from these inputs. The classification and chain mapping work used the following resources.

* [SIFTS, PDBe and UniProt](https://www.ebi.ac.uk/pdbe/docs/sifts/index.html) supplied author-chain mappings to UniProt, Pfam and CATH. The SIFTS tables were dated 20 December 2026. Chain accessions were grouped at the UniProt primary accession. The mappings were reduced to label sets and compared across cohorts.
* [CATH](https://www.cathdb.info/download) release 4.4.0 supplied the domain classification. The four-level homologous superfamily label was used. [Pfam](https://www.ebi.ac.uk/interpro/about/pfam/) labels were taken from the SIFTS tables. They may describe only part of a protein.
* [MMseqs2](https://github.com/soedinglab/MMseqs2) was used to search full sequences. [Parasail](https://github.com/jeffdaily/parasail-python) supplied Smith–Waterman alignments. See the Methods and the supporting tables for thresholds and coverage. No executables or complete annotation databases are included.

## Earlier research materials

The model and earlier study materials draw on Rui Duan (2026), *How Training Endpoints and the Aggregation of Calibration Errors Affect Protein Distogram Evaluation*, [repository revision 536a96f5cff44600881299179a64fac8601a3401](https://github.com/duanxiaorui619/protein-distogram-evaluation/tree/536a96f5cff44600881299179a64fac8601a3401). The supplied license notices are in `licenses/Model.txt`, `licenses/Earlier_code.txt` and `licenses/Earlier_data.txt`. The earlier code is under the MIT license. The earlier data license specifies [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Retain the attribution and identify changes when reusing those materials.

The old architectures and development set were retained. The historical readouts were reorganized for paired comparisons. The expanded sampling frame, new models, evaluation panel, ranked-pair and loss analyses, and associated figures are specific to this study. The earlier revision does not identify the new files. Within this archive, use the weight paths and SHA-256 digests to identify each fit.

## Optional check against source files

The supplied tables and arrays are sufficient for model inference. For an additional check against a matching collection of raw structures, place original files in a separate directory with uppercase accession stems. The 3,515 training entries labeled `archive` use the legacy `.pdb` format. The other 749 and all 299 new evaluation entries use `.cif.gz`. The latter check includes the compressed file's hash. Even recompression of identical text can change this hash. No raw structure files are bundled or automatically fetched.

```text
python -B code/verify_coordinates.py . ../structures validation --ids 6YA2_B
python -B code/verify_coordinates.py . ../structures validation
python -B code/verify_coordinates.py . ../structures training
```

The reader checks the version against the recorded digest, resolves author and sequence positions, reconstructs coordinate arrays and compares them with the supplied inputs. For validation it also reconstructs the pair sets and contact counts. The source checker stops if the recorded bytes cannot be matched. A different source version requires a separate comparison.
