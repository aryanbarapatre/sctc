"""End-to-end checks on real impressions (skipped without MINDTCT and FVC2002 DB1_B)."""
import numpy as np
import pytest

from sctc import cli
from sctc.coding.bits import PAIRS
from sctc.coding.decoding import BYTE_FEATURES
from sctc.descriptor.template import extract
from sctc.enrollment.union import FEATURES, build_union_reference
from sctc.logistic import LogisticModel
from sctc.model import Model
from sctc.protect import enroll_reference, open_record, recover
from sctc.record import record_length
from sctc.verify import decode_template, encode_template


def _model():
    survival = LogisticModel(tuple([0.0] * len(FEATURES)), tuple([1.0] * len(FEATURES)),
                             tuple([0.0, 0.0, 1.0] + [0.0] * (len(FEATURES) - 2)))
    byte = LogisticModel(tuple([0.0] * len(BYTE_FEATURES)), tuple([1.0] * len(BYTE_FEATURES)),
                         tuple([-3.0] + [0.0] * len(BYTE_FEATURES)))
    return Model("test-only", ("none",), np.zeros(len(PAIRS)), survival, byte, 0.05, 0.1, {})


@pytest.fixture(scope="module")
def templates(mindtct, fvc2002_db1):
    return {i: extract(fvc2002_db1 / f"101_{i}.tif", mindtct=mindtct, envelope=True) for i in (1, 2, 3, 4)}


def test_union_reference_keeps_tracks_and_singletons(templates):
    reference = build_union_reference([templates[1], templates[2], templates[3]])
    assert 12 <= reference.count <= 80
    assert set(np.unique(reference.observations)) <= {1, 2, 3}
    assert (reference.observations >= 2).any() and (reference.observations == 1).any()
    used = [node for entry in reference.members for node in entry]
    assert len(used) == len(set(used))


def test_enrollment_and_recovery_round_trip(templates):
    reference = build_union_reference([templates[1], templates[2], templates[3]])
    model, key = _model(), b"k" * 32
    enrollment = enroll_reference(reference, key, "app", model)
    assert len(enrollment.record) == record_length()
    assert 48 <= enrollment.diagnostics["n"] <= 255
    genuine = recover(templates[2], enrollment.record, key, "app", model)
    assert genuine.accepted and genuine.final_key == enrollment.final_key
    assert not recover(templates[2], enrollment.record, b"x" * 32, "app", model).accepted
    assert not recover(templates[2], enrollment.record, key, "other", model).accepted
    assert enrollment.diagnostics["enrolled_symbols"] not in enrollment.record
    parts = open_record(enrollment.record, key, "app", model)
    assert parts[2].n == enrollment.diagnostics["n"] and len(parts[1]) == parts[2].n


def test_identical_inputs_give_identical_records(templates):
    reference = build_union_reference([templates[1], templates[2], templates[3]])
    fixed = dict(salt=b"s" * 16, nonce=b"n" * 12, revocation_nonce=b"r" * 16, secret=b"q" * 16)
    a = enroll_reference(reference, b"k" * 32, "app", _model(), **fixed)
    b = enroll_reference(reference, b"k" * 32, "app", _model(), **fixed)
    assert a.record == b.record and a.final_key == b.final_key


def test_verification_template_round_trip(templates):
    t = templates[1].without_envelope()
    back = decode_template(encode_template(t))
    for name in ("points", "angles", "types", "quality", "geometry"):
        assert np.array_equal(getattr(back, name), getattr(t, name))


def test_fvc_contract(tmp_path, monkeypatch, mindtct, fvc2002_db1):
    monkeypatch.setattr(cli, "mindtct_path", lambda: mindtct)
    out = tmp_path / "dir with space" / "out.txt"
    t1, t2, tg = (str(tmp_path / n) for n in ("a b.tpl", "c.tpl", "ghost.tpl"))
    assert cli.enroll_main([str(fvc2002_db1 / "101_1.tif"), t1, str(out)]) == 0
    assert cli.enroll_main([str(fvc2002_db1 / "101_2.tif"), t2, str(out)]) == 0
    assert cli.enroll_main([str(tmp_path / "missing.tif"), tg, str(out)]) == 1
    assert cli.match_main([t1, t2, str(out)]) == 0
    assert cli.match_main([t1, tg, str(out)]) == 0
    assert cli.match_main([t1, str(tmp_path / "corrupt.tpl"), str(out)]) == 1
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0].endswith(" OK") and lines[2].endswith(" FAIL")
    assert 0.0 < float(lines[3].rsplit(" ", 1)[1]) <= 1.0 and lines[3].split(" ")[-2] == "OK"
    assert lines[4].endswith(" OK 0")
    assert lines[5].endswith(" FAIL 0")
    assert cli.enroll_main(["only", "two"]) == 2


@pytest.mark.parametrize("name", ["B1", "B2", "fixed48", "single_hard"])
def test_coded_baselines_release_for_an_enrollment_impression(templates, name):
    from baselines.coded import SCHEMES, enroll_scheme, recover_scheme
    from sctc.matching.matcher import compare
    reference = build_union_reference([templates[1], templates[2], templates[3]])
    material = {"app_key": b"k" * 32, "salt": b"s" * 16, "secret": b"q" * 16}
    state = enroll_scheme(SCHEMES[name], reference, material, "app", _model())
    assert state is not None
    assert state["n"] == (48 if name in ("B1", "B2", "fixed48") else state["n"])
    match = compare(reference.template, templates[2])
    assert recover_scheme(SCHEMES[name], state, reference, templates[2], match, _model())
    wrong = enroll_scheme(SCHEMES[name], reference, dict(material, app_key=b"z" * 32), "app", _model())
    wrong["commitment"] = state["commitment"]          # helper of one key, symbols addressed under another
    assert not recover_scheme(SCHEMES[name], wrong, reference, templates[2], match, _model())
