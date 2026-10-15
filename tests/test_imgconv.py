# Tests for the image normalisation layer: header dimension parsing for all
# supported formats, the multi-backend conversion chain (winner caching,
# output validation, forced backends), the in-process cache and size guards.
# Conversion is exercised with injected fake backends; no external tools or
# libraries are required.

import os
import shutil
import struct
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lc.rendering import imgconv


###################
# Fixture builders #
###################

def make_png(w=4, h=2):
    return imgconv.encode_png_rgba(bytes([200, 100, 50, 255] * w * h), w, h)

def make_webp_vp8x(w=10, h=6):
    return (b"RIFF" + b"\x00" * 4 + b"WEBP" + b"VP8X" + b"\x0a\x00\x00\x00" +
            b"\x00" + b"\x00\x00\x00" + (w-1).to_bytes(3, "little") + (h-1).to_bytes(3, "little"))

def make_webp_vp8l(w=8, h=4):
    bits = ((w - 1) & 0x3FFF) | (((h - 1) & 0x3FFF) << 14)
    return (b"RIFF" + b"\x00" * 4 + b"WEBP" + b"VP8L" + b"\x05\x00\x00\x00" +
            b"\x2f" + bits.to_bytes(4, "little") + b"\x00" * 8)

def make_webp_lossy(w=12, h=7):
    return (b"RIFF" + b"\x00" * 4 + b"WEBP" + b"VP8 " + b"\x1e\x00\x00\x00" +
            b"\x00\x00\x00" + b"\x9d\x01\x2a" +
            (w & 0x3FFF).to_bytes(2, "little") + (h & 0x3FFF).to_bytes(2, "little"))

def make_gif(w=10, h=5):
    return b"GIF89a" + w.to_bytes(2, "little") + h.to_bytes(2, "little") + b"\x00" * 32

def make_jpeg(w=16, h=9):
    app0 = b"\xff\xe0" + (4).to_bytes(2, "big") + b"JFIF"
    sof0 = (b"\xff\xc0" + (17).to_bytes(2, "big") + b"\x08" +
            h.to_bytes(2, "big") + w.to_bytes(2, "big") + b"\x03" + b"\x00" * 15)
    return b"\xff\xd8" + app0 + sof0 + b"\xff\xd9"

def make_bmp(w=6, h=3):
    return (b"BM" + b"\x00" * 12 + struct.pack("<I", 40) +
            struct.pack("<i", w) + struct.pack("<i", h) + b"\x00" * 24)

def make_tiff(w=11, h=8):
    def entry(tag, value):
        return struct.pack("<HHI", tag, 3, 1) + struct.pack("<I", value)
    ifd = struct.pack("<H", 2) + entry(0x100, w) + entry(0x101, h) + struct.pack("<I", 0)
    return b"II*\x00" + struct.pack("<I", 8) + ifd


##################
# Chain test bed #
##################

_ORIG_BACKENDS = imgconv.BACKENDS
_ORIG_FUNCS = dict(imgconv._BACKEND_FUNCS)

def install_backends(entries, funcs):
    # Replaces the backend chain for one test; call restore_backends after
    imgconv.BACKENDS = entries
    imgconv._BACKEND_FUNCS.update(funcs)

def restore_backends():
    imgconv.BACKENDS = _ORIG_BACKENDS
    imgconv._BACKEND_FUNCS.clear()
    imgconv._BACKEND_FUNCS.update(_ORIG_FUNCS)
    imgconv.reset()


##############
# Dimensions #
##############

def test_parse_png_dimensions():
    assert imgconv.parse_image_header(make_png(4, 2)) == ("PNG", 4, 2)

def test_parse_webp_dimensions():
    assert imgconv.parse_image_header(make_webp_vp8x(10, 6))  == ("WebP", 10, 6)
    assert imgconv.parse_image_header(make_webp_vp8l(8, 4))   == ("WebP", 8, 4)
    assert imgconv.parse_image_header(make_webp_lossy(12, 7)) == ("WebP", 12, 7)

def test_parse_gif_dimensions():
    assert imgconv.parse_image_header(make_gif(10, 5)) == ("GIF", 10, 5)

def test_parse_jpeg_dimensions():
    assert imgconv.parse_image_header(make_jpeg(16, 9)) == ("JPEG", 16, 9)

def test_parse_bmp_dimensions():
    assert imgconv.parse_image_header(make_bmp(6, 3)) == ("BMP", 6, 3)
    # Negative height (top-down DIB) still yields a positive extent
    topdown = make_bmp(6, 3).replace(struct.pack("<i", 3), struct.pack("<i", -3))
    assert imgconv.parse_image_header(topdown) == ("BMP", 6, 3)

def test_parse_tiff_dimensions():
    assert imgconv.parse_image_header(make_tiff(11, 8)) == ("TIFF", 11, 8)

def test_parse_rejects_garbage():
    for junk in (b"", b"hello world", b"\x00" * 64, b"RIFF\x00\x00\x00\x00XXXX"):
        try:
            imgconv.parse_image_header(junk)
            assert False, "expected ValueError for %r" % junk
        except ValueError:
            pass


############
# Caching  #
############

def test_png_passthrough():
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "img.png")
    data = make_png(5, 5)
    with open(path, "wb") as fh: fh.write(data)

    image = imgconv.load_image(path)
    assert image.source_format == "PNG" and not image.converted
    assert image.png == data and (image.width, image.height) == (5, 5)
    restore_backends()


def test_repeated_load_uses_cache():
    # A converted-format image must hit the in-process cache on reload:
    # the backend is invoked exactly once for two loads
    calls = []
    def good(path, fmt, dims):
        calls.append(path)
        w, h = dims
        return imgconv.encode_png_rgba(b"\x00" * w * h * 4, w, h)

    install_backends((("good", "proc", None),), {"good": good})
    try:
        tmp = tempfile.mkdtemp()
        path = os.path.join(tmp, "a.gif")
        with open(path, "wb") as fh: fh.write(make_gif(6, 4))

        first = imgconv.load_image(path)
        second = imgconv.load_image(path)
        assert calls == [path]
        assert first.png == second.png
        assert second.converted and second.source_format == "GIF"
        assert (second.width, second.height) == (6, 4)
    finally:
        restore_backends()


##############
# Conversion #
##############

def test_chain_skips_invalid_output_and_remembers_winner():
    calls = []
    def liar(path, fmt, dims):
        calls.append("liar")
        return imgconv.encode_png_rgba(b"\x00" * 7 * 7 * 4, 7, 7)   # wrong dims
    def good(path, fmt, dims):
        calls.append("good")
        w, h = dims
        return imgconv.encode_png_rgba(b"\x00" * w * h * 4, w, h)

    install_backends((("liar", "proc", None), ("good", "proc", None)),
                     {"liar": liar, "good": good})
    try:
        tmp = tempfile.mkdtemp()
        path = os.path.join(tmp, "a.gif")
        with open(path, "wb") as fh: fh.write(make_gif(10, 5))

        calls.clear()
        png = imgconv.convert_to_png(path, "GIF", (10, 5))
        assert calls == ["liar", "good"]                  # liar's output rejected
        assert imgconv._png_dims(png) == (10, 5)
        assert imgconv._last_backend == "good"

        calls.clear()                                      # winner tried first now
        imgconv.convert_to_png(path, "GIF", (10, 5))
        assert calls == ["good"]
    finally:
        restore_backends()


def test_chain_exhaustion_raises():
    def bad(path, fmt, dims): return None
    def worse(path, fmt, dims): return b"not a png at all"

    install_backends((("bad", "proc", None), ("worse", "proc", None)),
                     {"bad": bad, "worse": worse})
    try:
        tmp = tempfile.mkdtemp()
        path = os.path.join(tmp, "a.gif")
        with open(path, "wb") as fh: fh.write(make_gif(3, 3))
        try:
            imgconv.convert_to_png(path, "GIF", (3, 3))
            assert False, "expected ConversionError"
        except imgconv.ConversionError as e:
            assert "no conversion backend" in str(e)
    finally:
        restore_backends()


def test_forced_backend_is_strict():
    def good(path, fmt, dims):
        w, h = dims
        return imgconv.encode_png_rgba(b"\x00" * w * h * 4, w, h)

    install_backends((("liar", "proc", None), ("good", "proc", None)),
                     {"liar": lambda p, f, d: None, "good": good})
    try:
        imgconv.force_backend("liar")
        tmp = tempfile.mkdtemp()
        path = os.path.join(tmp, "a.gif")
        with open(path, "wb") as fh: fh.write(make_gif(3, 3))
        try:
            imgconv.convert_to_png(path, "GIF", (3, 3))
            assert False, "forced backend must not fall through"
        except imgconv.ConversionError:
            pass
    finally:
        restore_backends()


def test_webp_only_backends_hidden_from_other_formats():
    # With only WebP-specific backends installed, a GIF must not be routed
    # to them. (Named like the real WebP-only tail; availability is proc-true.)
    calls = []
    def webpy(path, fmt, dims):
        calls.append(fmt)
        return None
    install_backends((("dwebp", "proc", None),), {"dwebp": webpy})
    try:
        tmp = tempfile.mkdtemp()
        path = os.path.join(tmp, "a.gif")
        with open(path, "wb") as fh: fh.write(make_gif(4, 4))
        try:
            imgconv.convert_to_png(path, "GIF", (4, 4))
        except imgconv.ConversionError:
            pass
        assert calls == []     # never offered the GIF
    finally:
        restore_backends()


###########
# Guards  #
###########

def test_missing_file():
    try:
        imgconv.load_image("/nonexistent/dir/img.png")
        assert False
    except imgconv.ConversionError as e:
        assert "not found" in str(e)

def test_empty_file():
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "e.png")
    open(path, "wb").close()
    try:
        imgconv.load_image(path)
        assert False
    except imgconv.ConversionError as e:
        assert "empty" in str(e)

def test_source_size_limit():
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "big.png")
    with open(path, "wb") as fh: fh.write(make_png(3, 3))
    try:
        imgconv.load_image(path, max_source_bytes=8)
        assert False
    except imgconv.ConversionError as e:
        assert "too large" in str(e)

def test_unsupported_format():
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "x.dat")
    with open(path, "wb") as fh: fh.write(b"definitely not an image" * 20)
    try:
        imgconv.load_image(path)
        assert False
    except imgconv.ConversionError as e:
        assert "unsupported" in str(e)


def test_encode_png_roundtrip_dimensions():
    # The pure-Python encoder must produce a PNG whose IHDR matches
    for w, h in ((1, 1), (3, 7), (32, 32)):
        png = imgconv.encode_png_rgba(bytes([1, 2, 3, 4] * w * h), w, h)
        assert imgconv.parse_image_header(png) == ("PNG", w, h)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"\nAll {len(tests)} tests passed")
