"""SCTC: Survival-Calibrated Track Coding for repeatable protected fingerprint keys.

The package implements one algorithm.  Its stages follow the paper:

* ``sctc.minutiae``     -- MINDTCT extraction and quality-ordered selection;
* ``sctc.descriptor``   -- rank-conditioned harmonic (RCH) moments, the anchor
  operator and the template operator;
* ``sctc.matching``     -- pose proposals, gated assignment, rigid refinement,
  similarity score and the ranked pose list;
* ``sctc.enrollment``   -- three-impression alignment and the union reference;
* ``sctc.coding``       -- keyed bits, the release law, the shortened
  Reed--Solomon code offset and errors-and-erasures decoding;
* ``sctc.keys`` / ``sctc.record`` -- HKDF key domains and the sealed binary record;
* ``sctc.model`` / ``sctc.calibration`` -- fitted population statistics;
* ``sctc.protect``      -- three-impression enrollment and one-probe recovery;
* ``sctc.verify`` / ``sctc.cli`` -- the verification route and console programs.

``ALGORITHM`` names the keyed identifier scheme.  It enters every keyed
selection, so records and result bundles of different identifiers are not
interchangeable.
"""

__version__ = "1.0.0"
ALGORITHM = "sctc-1"
TEMPLATE_SCHEMA = "sctc-template-1"
RECORD_SCHEMA = "sctc-record-1"
MODEL_SCHEMA = "sctc-model-1"
