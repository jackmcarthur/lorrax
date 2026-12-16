"""Unit tests for canonical 1.0 file-family resolvers in ``file_io.paths``."""
from __future__ import annotations

from file_io.paths import (
    INTERACTIONS_FILENAME,
    INTERP_POINTS_CURRENT_FILENAME,
    INTERP_POINTS_FILENAME,
    SIGMA_MNK_FILENAME,
    V_BISPINOR_FILENAME,
    ZETA_FILENAME,
    resolve_interactions_path,
    resolve_interp_points_path,
    resolve_qp_rotations_path,
    resolve_v_bispinor_path,
    resolve_zeta_path,
    zeta_channel_filename,
)


def test_resolve_interactions_and_zeta_legacy_fallback(tmp_path):
    tdir = tmp_path / "tmp"
    tdir.mkdir()

    # Empty dir returns canonical names
    assert resolve_interactions_path(tdir).endswith(INTERACTIONS_FILENAME)
    assert resolve_zeta_path(tdir).endswith(ZETA_FILENAME)
    assert resolve_zeta_path(tdir, mu_l=2).endswith("zeta_mu2.h5")
    assert resolve_v_bispinor_path(tdir).endswith(V_BISPINOR_FILENAME)

    # Legacy files are picked up transparently on read
    leg_t = tdir / "isdf_tensors_480.h5"
    leg_z = tdir / "zeta_q.h5"
    leg_z1 = tdir / "zeta_q_mu1.h5"
    leg_v = tdir / "v_q_bispinor.h5"
    for p in (leg_t, leg_z, leg_z1, leg_v):
        p.write_bytes(b"")

    assert resolve_interactions_path(tdir, n_rmu=480) == str(leg_t)
    assert resolve_interactions_path(tdir) == str(leg_t)
    assert resolve_interactions_path(tdir, for_write=True).endswith(INTERACTIONS_FILENAME)
    assert resolve_zeta_path(tdir) == str(leg_z)
    assert resolve_zeta_path(tdir, mu_l=1) == str(leg_z1)
    assert resolve_zeta_path(tdir, for_write=True).endswith(ZETA_FILENAME)
    assert resolve_v_bispinor_path(tdir) == str(leg_v)
    assert resolve_v_bispinor_path(tdir, for_write=True).endswith(V_BISPINOR_FILENAME)

    # Canonical beats legacy once present
    canon_t = tdir / INTERACTIONS_FILENAME
    canon_z = tdir / ZETA_FILENAME
    canon_t.write_bytes(b"")
    canon_z.write_bytes(b"")
    assert resolve_interactions_path(tdir, n_rmu=480) == str(canon_t)
    assert resolve_zeta_path(tdir) == str(canon_z)
    assert zeta_channel_filename(0) == "zeta.h5"
    assert zeta_channel_filename(3, legacy=True) == "zeta_q_mu3.h5"


def test_resolve_interp_points_and_qp_rotations(tmp_path):
    leg_c = tmp_path / "centroids_frac_512.txt"
    leg_cc = tmp_path / "centroids_frac_256_current.txt"
    leg_rot = tmp_path / "qp_wfn_rotations.h5"
    leg_c.write_text("", encoding="utf-8")
    leg_cc.write_text("", encoding="utf-8")
    leg_rot.write_bytes(b"")

    assert resolve_interp_points_path(tmp_path) == str(leg_c)
    assert resolve_interp_points_path(tmp_path, current=True) == str(leg_cc)
    assert resolve_qp_rotations_path(tmp_path) == str(leg_rot)

    canon_c = tmp_path / INTERP_POINTS_FILENAME
    canon_cc = tmp_path / INTERP_POINTS_CURRENT_FILENAME
    canon_sig = tmp_path / SIGMA_MNK_FILENAME
    canon_c.write_text("", encoding="utf-8")
    canon_cc.write_text("", encoding="utf-8")
    canon_sig.write_bytes(b"")

    assert resolve_interp_points_path(tmp_path) == str(canon_c)
    assert resolve_interp_points_path(tmp_path, current=True) == str(canon_cc)
    assert resolve_qp_rotations_path(tmp_path) == str(canon_sig)
