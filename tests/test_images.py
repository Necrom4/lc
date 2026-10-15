# Tests for the image emitter: layout solving (native sizing, width clamp,
# gutter, centering, unclamped height), emission shape (placement control
# data, cursor advance) and the full degradation matrix. Terminal metrics
# are injected via the kgp capability cache; no terminal is required.

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lc.rendering import imgconv, kgp
from lc.rendering.images import ImageEmitter


def make_png(w, h):
    return imgconv.encode_png_rgba(bytes([9, 9, 9, 255] * w * h), w, h)

def workspace():
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "t.png")
    return tmp, path


def setup_emitter(cell_size, png_size=(100, 50)):
    kgp.reset_caches()
    kgp.force_support(status=True, cell_size=cell_size)
    tmp, path = workspace()
    with open(path, "wb") as fh:
        fh.write(make_png(*png_size))
    return ImageEmitter(working_dir=tmp, source_limit_mb=8), tmp


def teardown():
    kgp.reset_caches()
    imgconv.reset()


def test_native_sizing_and_centering():
    # 100x50 px image, 10x20 cells -> 10x2 cells, centered in 80 columns
    em, tmp = setup_emitter((10, 20))
    try:
        blob = em.emission("t.png", "chart", 80)
        assert blob.startswith(" " * 35)
        assert "\x1b_Ga=T,f=100,c=10,r=2,C=1,q=2" in blob
        assert blob.endswith("\r" + "\n" * 2)
    finally:
        teardown()


def test_width_clamp_aspect_preserved():
    # 100x50 px in a 1x1 cell grid exceeds the 18-column layout: clamp to
    # max_cols, derive rows from the aspect, no vertical clamp of its own
    em, tmp = setup_emitter((1, 1))
    try:
        blob = em.emission("t.png", "wide", 20)
        assert "c=18," in blob and "r=9," in blob
        assert blob.startswith(" ")      # (20-18)//2 = 1 column of pad
    finally:
        teardown()


def test_tall_images_are_not_clamped():
    # 20x2000 px with 10x20 cells: 2 columns, 100 rows, all rendered.
    # The placement occupies the first row, so the cursor advance is
    # rows-1 newlines
    em, tmp = setup_emitter((10, 20), png_size=(20, 2000))
    try:
        blob = em.emission("t.png", "tall", 80)
        assert "c=2," in blob and ",r=100," in blob
        assert blob.endswith("\r" + "\n" * 99)
    finally:
        teardown()


def test_cell_size_fallback_aspect():
    # No metrics available (winsize empty, query unanswered): fall back to
    # the 1:2 cell assumption. The query function is stubbed so the test
    # is independent of any terminal attached to the test environment.
    kgp.reset_caches()
    kgp.force_support(status=True)
    original_query = kgp._query_cell_size
    kgp._query_cell_size = lambda: None
    try:
        tmp, path = workspace()
        with open(path, "wb") as fh: fh.write(make_png(100, 50))
        em = ImageEmitter(working_dir=tmp)
        blob = em.emission("t.png", "", 80)
        # cell 1x2 -> native 100 cols clamps to 78; rows = 50*78/(100*2)
        assert "c=78," in blob and ",r=20," in blob
    finally:
        kgp._query_cell_size = original_query
        teardown()


def test_emission_is_self_contained():
    # Exactly rows newlines, terminated cursor advance, single write unit
    em, tmp = setup_emitter((10, 20))
    try:
        blob = em.emission("t.png", "", 80)
        assert blob.count("\n") == 2 and blob.endswith("\n")
        assert "\r" in blob
    finally:
        teardown()


def test_file_url_resolution():
    em, tmp = setup_emitter((10, 20))
    try:
        blob = em.emission("file://" + os.path.join(tmp, "t.png"), "", 80)
        assert "\x1b_Ga=T" in blob
    finally:
        teardown()


def test_angle_bracket_ref_resolution():
    # Markdown allows ![alt](<path>) - the emitter must accept the raw form
    em, tmp = setup_emitter((10, 20))
    try:
        blob = em.emission("<t.png>", "", 80)
        assert "\x1b_Ga=T" in blob
    finally:
        teardown()


#####################
# Degradation matrix #
#####################

def test_remote_reference_placeholders():
    em, tmp = setup_emitter((10, 20))
    try:
        line = em.emission("https://example.org/x.png", "diagram", 80)
        assert "\x1b_G" not in line and line.endswith("\n")
        assert "diagram" in line and "remote" in line
    finally:
        teardown()


def test_missing_file_placeholder():
    em, tmp = setup_emitter((10, 20))
    try:
        line = em.emission("gone.png", "figure 1", 80)
        assert "\x1b_G" not in line and "figure 1" in line and "file not found" in line
    finally:
        teardown()


def test_unsupported_format_placeholder():
    em, tmp = setup_emitter((10, 20))
    try:
        path = os.path.join(tmp, "junk.dat")
        with open(path, "wb") as fh: fh.write(b"nope" * 40)
        line = em.emission("junk.dat", "", 80)
        assert "unsupported image format" in line
    finally:
        teardown()


def test_conversion_failure_placeholder():
    # A format that needs conversion with no backend available degrades to
    # a placeholder naming the format
    kgp.reset_caches()
    kgp.force_support(status=True, cell_size=(10, 20))
    original_backends = imgconv.BACKENDS
    imgconv.BACKENDS = ()
    imgconv.reset()
    try:
        tmp, path = workspace()
        with open(path, "wb") as fh:
            fh.write(b"GIF89a" + (4).to_bytes(2, "little") + (4).to_bytes(2, "little") + b"\x00" * 32)
        em = ImageEmitter(working_dir=tmp)
        line = em.emission("t.png", "anim", 80)
        assert "\x1b_G" not in line and "GIF" in line and "anim" in line
    finally:
        imgconv.BACKENDS = original_backends
        teardown()


def test_placeholder_falls_back_to_basename():
    em, tmp = setup_emitter((10, 20))
    try:
        line = em.emission("sub/dir/pic.png", "", 80)
        assert "pic.png" in line
    finally:
        teardown()


def test_standalone_document_relative_resolution():
    # The -D path must resolve local refs against the document's parent
    # directory, not the invocation directory (CommonMark base-URI rule)
    import sys as _sys
    from unittest.mock import patch
    from lc import cli

    class TtyStdout:
        def isatty(self): return True
        def write(self, s): pass
        def flush(self): pass

    kgp.reset_caches()
    kgp.force_support(status=True, cell_size=(10, 20))
    try:
        doc_dir = tempfile.mkdtemp()
        elsewhere = tempfile.mkdtemp()
        with open(os.path.join(doc_dir, "t.png"), "wb") as fh:
            fh.write(make_png(40, 20))

        cwd = os.getcwd()
        os.chdir(elsewhere)
        try:
            with patch.object(_sys, "stdout", TtyStdout()):
                # With the document base: placement
                out = cli.standalone_formatter(base_dir=doc_dir).format_block("![x](t.png)\n")
                assert "\x1b_Ga=T" in out

                # Without a base, resolution falls back to cwd: degraded
                out = cli.standalone_formatter(base_dir=None).format_block("![x](t.png)\n")
                assert "\x1b_G" not in out and "⧉" in out
        finally:
            os.chdir(cwd)
    finally:
        teardown()


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"\nAll {len(tests)} tests passed")
