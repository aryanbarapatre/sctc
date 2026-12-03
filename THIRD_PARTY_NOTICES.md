# Third-party notices and adopted methods

This file records attribution. It is not a legal opinion.

## Software dependencies

These are installed from pinned releases (`requirements.txt`); no third-party source code is included.

| Package | Version | License (as published by the project) |
|---|---|---|
| NumPy | 2.3.5 | BSD-3-Clause |
| SciPy | 1.16.3 | BSD-3-Clause |
| Pillow | 12.2.0 | MIT-CMU (HPND) |
| cryptography | 49.0.0 | Apache-2.0 OR BSD-3-Clause |
| reedsolo | 1.7.0 | Public domain / MIT-0 |
| GUDHI | 3.11.0 | MIT; persistence-block ablation only (`experiments/ablation_topology.py`) |
| matplotlib, nbformat, nbclient, ipykernel, python-docx, lxml, latex2mathml, pytest | pinned in `requirements-research.txt` | Their own licenses; figures, notebook, documents and tests only |

## External executable: NIST NBIS MINDTCT

Minutia extraction uses NIST's MINDTCT [Watson et al., NISTIR 7392]. NIST describes NBIS as public domain software
that may be redistributed: <https://www.nist.gov/services-resources/software/nist-biometric-image-software-nbis>.

The source archive does **not** include a MINDTCT binary. The Win32 program bundle includes, unmodified, the 32-bit
binary identified by SHA-256 `3fb6447c46ebace2bfd741f643fa24b616ba7bb2bc436244b97543ed05d56213`, which every
result of this project used; `enroll.exe` refuses to run with any other file. Its build provenance (compiler and
linked libraries) was not independently reconstructed.

NBIS contains the Independent JPEG Group's JPEG library. **This software is based in part on the work of the
Independent JPEG Group.**

## Algorithms reimplemented in the C programs (`fvc/`)

- `fvc/jpeg.c` reproduces the JPEG that Pillow/libjpeg-turbo writes at quality 100: the IJG "islow" integer
  forward DCT (Loeffler, Ligtenberg and Moschytz, ICASSP 1989, as implemented by the Independent JPEG Group) and the
  standard Huffman tables of ITU-T Recommendation T.81, Annex K. It contains no IJG or libjpeg-turbo source file.
- `fvc/lsap.c` solves the linear assignment problem with the shortest-augmenting-path method of D. F. Crouse, "On
  implementing 2D rectangular assignment algorithms," IEEE Trans. Aerosp. Electron. Syst. 52(4), 2016, following
  the order of operations of SciPy's `rectangular_lsap` so that ties resolve identically. SciPy's licence:

```text
Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above
   copyright notice, this list of conditions and the following
   disclaimer in the documentation and/or other materials provided
   with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived
   from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

- `fvc/sha256.c` implements SHA-256 from FIPS 180-4.

## Adopted methods

These methods are cited in the paper. They are not claimed as contributions.

- Gaussian radial / angular / orientation harmonic minutia features: Stanko, Chen and Škorić, EURASIP J. Inf.
  Security 2019.
- Probabilistic rank recursion: Bernecker et al., 2009; Li and Deshpande, PVLDB 2010.
- Hungarian method: Kuhn 1955; Munkres 1957. Least-squares rigid fit: Arun, Huang and Blostein, IEEE TPAMI 1987.
- Fuzzy commitment / code offset: Juels and Wattenberg, ACM CCS 1999; Dodis et al., SIAM J. Comput. 2008.
- Reed–Solomon codes: Reed and Solomon, 1960. Generalized minimum distance decoding: Forney, IEEE Trans. Inf.
  Theory 1966.
- Reliable-component bit selection: Tuyls et al., AVBPA 2005.
- Ridge logistic regression: le Cessie and van Houwelingen, Appl. Statist. 1992.
- HKDF: RFC 5869. HMAC: RFC 2104. AES-GCM: NIST SP 800-38D.
- Persistence images (design-study ablation only): Adams et al., JMLR 2017, computed with GUDHI.
- FVC evaluation conventions: Maio et al., IEEE TPAMI 2002.

The FVC-onGoing organiser source skeleton is not used, copied or redistributed.
