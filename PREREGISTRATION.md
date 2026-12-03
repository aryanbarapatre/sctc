# SCTC evaluation preregistration

**Status: frozen before the evaluation run.** Its SHA-256 is in `PREREGISTRATION.sha256`; the runner
`experiments/fvc_evaluation.py` is part of the frozen material (Section 2). Every later change is logged in
`DEVIATIONS.md` with its date, reason and effect. The hypothesis margins were confirmed by the authors on
14 November 2026 for an untouched confirmation set; that set and a second candidate set became unavailable, so the
same hypotheses and margins are applied to the evaluation edition defined in Section 3 without change.

## 1. Purpose and scope of the claims

SCTC binds a random secret to a fingerprint: three enrollment impressions form a union reference, keyed comparison
symbols of rank-conditioned harmonic (RCH) descriptors are bound to a shortened Reed–Solomon codeword by a code
offset, and one probe releases the secret when the similarity gate passes and enough symbols are reproduced.

This study tests **repeatability** (how often a genuine probe releases the bound key), **accuracy comparability** of
the SCTC matcher with an attributed control, and **zero-effort security at the operating point**. It does not test
security against a party holding the application key: that party can open the sealed record and recover the secret
without the finger. No claim of biometric entropy is made; the 256-bit released key is not an entropy claim.

Design evidence that shaped this scope: with the similarity gate bypassed, impostor symbol agreement at aligned
locations stays near 0.2–0.3 under every reading rule tested, and the code layer alone released keys for 1.7% to
12.7% of impostor attempts. The gate is part of the method; the code layer is not claimed as an independent barrier.

## 2. Frozen method and software

- `sctc` package 1.0.0 (source-manifest digest below); runner `experiments/fvc_evaluation.py` and the modules it
  imports (`experiments/common.py`, `experiments/engine.py`, `experiments/evaluate.py`, `baselines/coded.py`,
  `baselines/bozorth3.py`), digest of their concatenation below.
- NIST NBIS MINDTCT SHA-256 `3fb6447c46ebace2bfd741f643fa24b616ba7bb2bc436244b97543ed05d56213`; NBIS BOZORTH3
  SHA-256 below.
- Every constant is in `sctc/config.py`: minutia selection (quality ≥ 0.2, 12 to 80 minutiae); 48-D RCH descriptor
  (k = 12, R = 80 px, five-atom displacement law with s = √10 px); matcher with the 0.65/0.35 node/edge score;
  union reference (pair floor 0.30, at most 80 entries); keyed centred bits from a pool of 256 candidates ranked by
  view-envelope margin; variable-length RS(n, 16), 48 ≤ n ≤ 255; byte-error retention at ε̂ ≤ ½ and GMD schedule
  (0, 4, 8, 16, 32); gate: score ≥ 0.47 with ≥ 6 correspondences; fixed-length AES-256-GCM record.
- τ, the survival model, the byte-error model and the symbol law are fitted on calibration databases only
  (Section 3). No threshold is tuned on the database being evaluated.

Digests (entered at freezing):

| Item | SHA-256 |
|---|---|
| package source manifest | `5861b659d678a66f1d1935dd552cd57c81201ea0e7f23669eb9382c4ae249720` |
| runner and imported experiment modules | `936012ac48ef69d1e57f45d43085de1496703d9a2dda92d45d6cb56d0a3ae915` |
| BOZORTH3 binary | `238d06ea4f6d6672073e4f9384913d74f2554f096e3d2ca890f007bb0a2e7220` |

## 3. Data and protocol

- **Databases.** FVC2000, FVC2002 and FVC2004 Set B, DB1–DB4 (10 fingers × 8 impressions each; 960 images),
  admitted fail-closed by edition-specific metadata, decoded dimensions, the finger × impression grid and a content
  digest. These are FVC-aligned proxy evaluations, not official FVC-onGoing results.
- **Use during development.** All three editions were used during the development of the method; none is untouched.
  In the final design study, every design decision was taken on FVC2000 and FVC2002 only; FVC2004 was not used for
  any decision of that study, but outcomes of earlier prototypes on it were known. FVC2004 is therefore the
  *evaluation edition* for the hypotheses, and all twelve databases are reported.
- **Enrollment splits.** Four predeclared triplets {1,2,3}, {4,5,6}, {1,4,7}, {2,5,8}; the other five impressions of
  every finger probe. Genuine attempts: 50 per database and triplet; impostor attempts: every cross-finger probe
  (450 per database and triplet).
- **Calibration.** Leave-one-database-out within edition and triplet: the statistics for database *d* are fitted on
  the other three databases of *d*'s edition with the same triplet.
- **Verification protocol (H4).** Dense: all 280 genuine pairs (impressions i < j) and 2,880 cross-finger impostor
  pairs per database.

## 4. Comparison configurations

| ID | Configuration | Role |
|---|---|---|
| SCTC | Section 2 | method under test |
| B0 | matcher-only release: the stored key is released iff the gate passes | stored-key design |
| B1 | zero-threshold sign bits, fixed RS(48,16), round-robin allocation, one hard decoding | classical fuzzy commitment (our implementation) |
| B2 | the SCTC bits ranked by reliability, fixed RS(48,16), allocation in decreasing survival, one erasure decoding | strongest conventional coded baseline (our implementation) |
| B3 | NBIS BOZORTH3 on the same MINDTCT minutiae | attributed verification control |

All coded configurations use the same minutiae, union references, matcher and gate as SCTC.

## 5. Hypotheses (margins confirmed 14 November 2026)

Evaluated on FVC2004 (four databases, four triplets pooled: 800 genuine and 7,200 impostor attempts). Intervals are
95% finger-cluster bootstrap intervals; enrollment failures count as non-releases.

- **H1 — repeatability against the strongest coded baseline.** SCTC − B2 in genuine release ≥ **+10 pp**, with the
  lower interval bound **> 0**.
- **H2 — cost of binding against the stored-key design.** SCTC − B0 in genuine release has a lower interval bound
  **> −10 pp**.
- **H3 — zero-effort security at the operating point.** With the gate on, the exact one-sided 95% upper bound on the
  SCTC impostor release rate is **≤ 0.1%**.
- **H4 — accuracy comparability.** Macro dense EER of the SCTC matcher minus that of BOZORTH3 over the FVC2004
  databases has an upper interval bound **≤ +1.0 pp** (fingers resampled within each database).

Each hypothesis is a separate claim and is reported with its interval whatever the outcome. The same quantities over
all twelve databases and per edition are reported as secondary results.

## 6. Safety gates (all databases and triplets)

- **S1.** Enrollment failures ≤ 2% of records (≤ 9 of 480).
- **S2.** Every record has the same length; the public header holds only schema, algorithm, model digest,
  application digest, salt, nonce and revocation nonce; no enrolled symbol appears outside the ciphertext.
- **S3.** No evaluated database enters its own calibration.

## 7. Statistics and reported quantities

- Finger-cluster bootstrap (2,000 draws, seed 20261118; paired configurations resampled jointly); exact
  Clopper–Pearson intervals and one-sided bounds; exact McNemar sign tests.
- FVC verification indicators (EER, FMR100, FMR1000, ZeroFMR, ZeroFNMR) where estimable, otherwise "not
  estimable".
- Also reported: release with the gate bypassed; impostor and genuine symbol agreement; the release–security
  frontier for k ∈ {16, 24, 32, 40, 48}; calibration of the predicted release probability; failure stage; runtime;
  record size.
- Ablations (reported, not tested): fixed 48 symbols and one hard decoding on all triplets; hard descriptor (s = 0)
  and multi-observation tracks only on triplet {1,2,3}.
