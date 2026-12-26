# Computing environments

The reproduction paths are independent. Use the requirements file for the task you want to perform. The reference machine ran 64-bit Windows on x86-64, with an Intel Core i9-14900HX CPU, 16 GB system memory and one NVIDIA GeForce RTX 4060 Laptop GPU. The study used one accelerator at a time. All scripts accept relative paths. Run commands from the extracted archive root with Python assertions enabled. Use a new, writable output path outside that root.

| Task | Reference interpreter | Input for pip |
| --- | --- | --- |
| Statistics, sample orders and file verification | Python 3.11.13 | requirements/statistics.txt |
| Training and evaluation | Python 3.11.13 | requirements/inference.txt |
| Local alignment and neighbor checks | Python 3.11.13 | requirements/alignment.txt |
| Plots | Python 3.14 | requirements/graphics.txt |
| Optional coordinate checks | Python 3.14 | requirements/structures.txt |

For example, install the numerical dependency in an empty environment with `python -m pip install -r requirements/statistics.txt`. A working installation of Python with standard-library zlib and lzma support is required. No packages are installed by the study scripts. The requirements name the directly used packages. Allow pip to resolve their platform-specific dependencies.

## Reference computation

* Statistics use NumPy 2.2.6 and 64-bit floating-point arithmetic. `rebuild.py` sets the common BLAS thread counts to one before importing NumPy. The bootstrap uses PCG64 and regenerates a fixed 20,000 × 299 index array. It checks the hash of the little-endian int32 array before use.
* For forward passes and training, use PyTorch 2.5.0. The reference build was 2.5.0+cu124 with CUDA 12.4 and cuDNN 9.1. Select the official wheel for your platform. To use the reference CUDA build on a compatible machine, install `torch==2.5.0` first from the PyTorch cu124 wheel index, then install the inference requirements. The CPU option needs no GPU. See [PyTorch releases](https://pytorch.org/get-started/previous-versions/).
* Set the environment variables `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `PYTHONHASHSEED=0`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1` before model runs. The programs request deterministic operators, disable TF32 and use the math attention path. No automatic mixed precision was used. Formal training and evaluation used CUDA. The training process waited for CUDA completion in blocking mode and paused at update boundaries when the device needed to cool. These waits did not change the learning rate, optimizer or sampling order. Training of the new convolutional networks concatenated the three dilated input positions before a linear map. Validation used the ordinary convolution for all models.
* The score tables are the reference for the statistical analysis. Small platform-dependent numerical differences can change which pair occupies the last slot. Inspect the count comparisons as well as the maximum numerical deviation. A model digest identifies the exact state used for evaluation. Equality of hashes across training platforms is not assumed.
* The historical search and the final training screen used MMseqs2 at revision `8cc5ce367b5638c4306c2d7cfc652dd099a4643f`. The local alignment checks use the Python bindings for Parasail, including the SIMD implementation supplied with the distribution. The supplied separation checks work from recorded searches, chain sequences and independent local alignments. They do not rerun the original catalog searches.
* Figures use the non-interactive Agg backend, Matplotlib's DejaVu Sans and Pillow. The default output is 600 dpi. A different font installation or renderer may change rasterization.

The compact path requires no network access once dependencies are installed. The optional structure check expects separately obtained, matching source files. Repeating a full historical alignment search or refitting a model can take much longer than regenerating the tables.
