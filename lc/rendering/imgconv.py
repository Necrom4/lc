# Copyright (c) 2026 Mark Qvist - See LICENSE.md and README.md

# Wide-format image normalisation: any supported source format in, PNG out.
#
# The Kitty graphics protocol decodes only PNG (f=100), so all non-PNG
# sources are normalised through a multi-backend conversion chain before
# transmission. PNG sources pass through verbatim, at zero cost.
#
# Chain policy, following the rngit media-conversion pattern: ordered
# backends, first-successful winner cached, environment override via
# LC_IMAGE_BACKEND, hard per-attempt timeout, and post-hoc validation -
# output must be a well-formed PNG matching the source dimensions, so
# missing tools or tools built without codec support are skipped as if
# absent. No required third-party dependencies: everything is either
# stdlib (ctypes/zlib/struct) or an external tool probed on the PATH.

import ctypes
import ctypes.util
import io
import os
import shutil
import struct
import subprocess
import tempfile
import zlib

from collections import OrderedDict

CONVERSION_TIMEOUT = 5

MAX_SOURCE_BYTES    = 8 * 1024 * 1024    # Source-file size cap
MAX_CONVERTED_BYTES = 16 * 1024 * 1024   # Converted-PNG blow-up cap

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

# In-process conversion cache, keyed (abspath, mtime_ns, size), so repeated
# emissions of the same file within a session cost one read and at most one
# conversion. Bounded by total payload bytes, oldest entries evicted first.
MAX_CACHE_BYTES = 64 * 1024 * 1024
_cache = OrderedDict()
_cache_bytes = 0


class ConversionError(Exception):
    # Raised for any unnormalisable image. The message is user-facing and
    # ends up in the render placeholder, so it stays short and readable.
    pass


##########################
# Header dimension parse #
##########################

def _parse_png(data):
    if not data.startswith(_PNG_SIGNATURE): raise ValueError("not a PNG")
    if len(data) < 24 or data[12:16] != b"IHDR": raise ValueError("PNG missing IHDR chunk")
    width  = int.from_bytes(data[16:20], "big")
    height = int.from_bytes(data[20:24], "big")
    if not (width > 0 and height > 0): raise ValueError("PNG has null dimensions")
    return width, height


def _parse_webp(data):
    if data[:4] != b"RIFF" or data[8:12] != b"WEBP": raise ValueError("not a WebP")
    if len(data) < 30: raise ValueError("WebP file too short")
    fourcc = data[12:16]
    if fourcc == b"VP8X":
        width  = int.from_bytes(data[24:27], "little") + 1
        height = int.from_bytes(data[27:30], "little") + 1
    elif fourcc == b"VP8 ":
        width  = int.from_bytes(data[26:28], "little") & 0x3FFF
        height = int.from_bytes(data[28:30], "little") & 0x3FFF
    elif fourcc == b"VP8L":
        bits   = int.from_bytes(data[21:25], "little")
        width  = (bits & 0x3FFF) + 1
        height = ((bits >> 14) & 0x3FFF) + 1
    else: raise ValueError("unsupported WebP variant %r" % fourcc)
    if not (width > 0 and height > 0): raise ValueError("WebP has null dimensions")
    return width, height


def _parse_jpeg(data):
    if not data.startswith(b"\xff\xd8"): raise ValueError("not a JPEG")
    i, n = 2, len(data)
    while i + 9 <= n:
        if data[i] != 0xFF: i += 1; continue
        marker = data[i + 1]
        if marker in (0x01, 0xD8) or 0xD0 <= marker <= 0xD7:
            i += 2; continue                       # Standalone markers
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            height = int.from_bytes(data[i + 5:i + 7], "big")
            width  = int.from_bytes(data[i + 7:i + 9], "big")
            if width > 0 and height > 0: return width, height
            raise ValueError("JPEG has null dimensions")
        length = int.from_bytes(data[i + 2:i + 4], "big")
        if length < 2: raise ValueError("malformed JPEG segment")
        i += 2 + length                            # Skip segment body
    raise ValueError("JPEG without SOF marker")


def _parse_gif(data):
    if data[:6] not in (b"GIF87a", b"GIF89a"): raise ValueError("not a GIF")
    if len(data) < 10: raise ValueError("GIF file too short")
    width  = int.from_bytes(data[6:8],  "little")
    height = int.from_bytes(data[8:10], "little")
    if not (width > 0 and height > 0): raise ValueError("GIF has null dimensions")
    return width, height


def _parse_bmp(data):
    if not data.startswith(b"BM"): raise ValueError("not a BMP")
    if len(data) < 26: raise ValueError("BMP file too short")
    width  = int.from_bytes(data[18:22], "little", signed=True)
    height = int.from_bytes(data[22:26], "little", signed=True)
    width, height = abs(width), abs(height)        # Negative height = top-down DIB
    if not (width > 0 and height > 0): raise ValueError("BMP has null dimensions")
    return width, height


def _parse_tiff(data):
    if data[:2] == b"II": endian = "little"
    elif data[:2] == b"MM": endian = "big"
    else: raise ValueError("not a TIFF")
    if len(data) < 8: raise ValueError("TIFF file too short")
    ifd = int.from_bytes(data[4:8], endian)
    if ifd + 2 > len(data): raise ValueError("TIFF has broken IFD offset")
    count = int.from_bytes(data[ifd:ifd + 2], endian)
    width = height = None
    for entry in range(count):
        e = ifd + 2 + entry * 12
        if e + 12 > len(data): break
        tag  = int.from_bytes(data[e:e + 2], endian)
        if tag not in (0x100, 0x101): continue
        vtype = int.from_bytes(data[e + 2:e + 4], endian)
        # SHORT values are left-justified in the 4-byte value field
        raw = data[e + 8:e + 10] if vtype == 3 else data[e + 8:e + 12]
        value = int.from_bytes(raw, endian)
        if tag == 0x100: width  = value
        else:            height = value
        if width and height: return width, height
    raise ValueError("TIFF missing image dimension tags")


_FORMAT_PARSERS = ( ("PNG",  _parse_png),
                    ("WebP", _parse_webp),
                    ("JPEG", _parse_jpeg),
                    ("GIF",  _parse_gif),
                    ("BMP",  _parse_bmp),
                    ("TIFF", _parse_tiff) )

# Only WebP can be normalised without a general-purpose conversion tool,
# thanks to the ctypes libwebp and pure-Python PNG encoder backends below
_WEBP_ONLY_BACKENDS = ("dwebp", "libwebp-ctypes")


def parse_image_header(data: bytes) -> tuple:
    # Returns (format, width, height) or raises ValueError
    for name, parser in _FORMAT_PARSERS:
        try: width, height = parser(data)
        except ValueError: continue
        return name, width, height
    raise ValueError("unrecognised image format")


###############################
# PNG validation & encoding #
###############################

def _png_dims(png: bytes):
    # Returns (width, height) if a well-formed PNG, else None
    if not png.startswith(_PNG_SIGNATURE) or len(png) < 24: return None
    if png[12:16] != b"IHDR": return None
    width  = int.from_bytes(png[16:20], "big")
    height = int.from_bytes(png[20:24], "big")
    if not (width > 0 and height > 0): return None
    return (width, height)


def encode_png_rgba(rgba: bytes, width: int, height: int) -> bytes:
    # Encodes 8-bit RGBA pixel data as a PNG, no filtering
    def chunk(tag, payload):
        return (struct.pack(">I", len(payload)) + tag + payload +
                struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    stride = width * 4
    raw = bytearray(height * (stride + 1))
    pos = 0
    for row in range(height):
        raw[pos] = 0
        pos += 1
        start = row * stride
        raw[pos:pos + stride] = rgba[start:start + stride]
        pos += stride

    return (_PNG_SIGNATURE + chunk(b"IHDR", ihdr) +
            chunk(b"IDAT", zlib.compress(bytes(raw), 9)) +
            chunk(b"IEND", b""))


#####################
# In-proc backends  #
#####################

def _backend_pil(path: str, fmt: str, dims) -> bytes:
    # Uses Pillow if it happens to be installed; never a required import
    try: from PIL import Image
    except ImportError: return None
    try:
        with Image.open(path) as image:
            image.load()
            buf = io.BytesIO()
            try: image.save(buf, format="PNG")
            except OSError: image.convert("RGBA").save(buf, format="PNG")
            return buf.getvalue()
    except Exception: return None


_libwebp_cache = {"lib": None, "probed": False}
_LIBWEBP_NAMES = [ "libwebp.so.7", "libwebp.so.6", "libwebp.so.5", "libwebp.so",
                   "libwebp.dylib", "libwebp-7.dll", "libwebp.dll" ]

def _get_libwebp():
    if _libwebp_cache["probed"]: return _libwebp_cache["lib"]
    _libwebp_cache["probed"] = True
    lib = None
    names = list(_LIBWEBP_NAMES)
    found = ctypes.util.find_library("webp")
    if found and found not in names: names.insert(0, found)
    for name in names:
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError: continue

    if lib is not None:
        lib.WebPGetInfo.restype = ctypes.c_int
        lib.WebPGetInfo.argtypes = [ ctypes.c_char_p, ctypes.c_size_t,
                                     ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int) ]
        lib.WebPDecodeRGBA.restype = ctypes.c_void_p
        lib.WebPDecodeRGBA.argtypes = [ ctypes.c_char_p, ctypes.c_size_t,
                                        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int) ]
        lib.WebPFree.restype = None
        lib.WebPFree.argtypes = [ctypes.c_void_p]

    _libwebp_cache["lib"] = lib
    return lib


def _backend_libwebp(path: str, fmt: str, dims) -> bytes:
    # WebP-only zero-dependency backend: system libwebp via ctypes,
    # paired with the pure-Python PNG encoder above
    if fmt != "WebP": return None
    lib = _get_libwebp()
    if lib is None: return None
    try:
        with open(path, "rb") as fh: data = fh.read()
        width  = ctypes.c_int(0)
        height = ctypes.c_int(0)
        if not lib.WebPGetInfo(data, len(data), ctypes.byref(width), ctypes.byref(height)): return None
        if width.value <= 0 or height.value <= 0: return None
        ptr = lib.WebPDecodeRGBA(data, len(data), ctypes.byref(width), ctypes.byref(height))
        if not ptr: return None
        try: rgba = ctypes.string_at(ptr, width.value * height.value * 4)
        finally: lib.WebPFree(ptr)
        return encode_png_rgba(rgba, width.value, height.value)
    except Exception: return None


#####################
# External backends #
#####################

# Backend table: (name, kind, argv-template)
#   kind "stdout": PNG arrives on stdout ({src} expands to the source path)
#   kind "file":   PNG written to the {dst} temp file
BACKENDS = ( ("pil",            "proc",   None),
             ("magick",         "stdout", ["magick", "{src}", "png:-"]),
             ("convert",        "stdout", ["convert", "{src}", "png:-"]),
             ("gm",             "stdout", ["gm", "convert", "{src}", "png:-"]),
             ("ffmpeg",         "stdout", ["ffmpeg", "-y", "-loglevel", "error", "-i", "{src}",
                                           "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "pipe:1"]),
             ("avconv",         "stdout", ["avconv", "-y", "-loglevel", "error", "-i", "{src}",
                                           "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "pipe:1"]),
             ("sips",           "file",   ["sips", "-s", "format", "png", "{src}", "--out", "{dst}"]),
             ("gdk-pixbuf",     "file",   ["gdk-pixbuf-thumbnailer", "-s", "{size}", "{src}", "{dst}"]),
             ("dwebp",          "file",   ["dwebp", "{src}", "-o", "{dst}"]),
             ("libwebp-ctypes", "proc",   None) )

_BACKEND_FUNCS = {"pil": _backend_pil, "libwebp-ctypes": _backend_libwebp}

_env_backend = os.environ.get("LC_IMAGE_BACKEND")
_winner = None
_last_backend = None

def _frame_source(path: str, name: str, fmt: str) -> str:
    # Animated sources must be reduced to a single still frame. The
    # ffmpeg backends do this with -frames:v 1; the ImageMagick family
    # needs an explicit frame-0 selector on the source specification.
    if fmt == "GIF" and name in ("magick", "convert", "gm"): return path + "[0]"
    return path


def _backend_available(name: str) -> bool:
    # Proc backends are always "available"; they self-skip by returning
    # None when their library is absent. CLI backends are probed on PATH.
    table = dict((n, k) for n, k, _ in BACKENDS)
    if table.get(name) == "proc": return name in _BACKEND_FUNCS
    if name == "gdk-pixbuf":     return shutil.which("gdk-pixbuf-thumbnailer") is not None
    return shutil.which(name) is not None


def _backend_order(fmt: str):
    names = [n for n, _, _ in BACKENDS]
    if _env_backend: return [_env_backend] if _env_backend in names else []
    order = [name for name in names
             if not (fmt != "WebP" and name in _WEBP_ONLY_BACKENDS)]
    if _winner in order:
        order.remove(_winner)
        order.insert(0, _winner)
    return order


def _run_backend(name: str, kind: str, argv, path: str, fmt: str, dims, dst_path: str = ""):
    if kind == "proc": return _BACKEND_FUNCS[name](path, fmt, dims)

    src = _frame_source(path, name, fmt)
    size = "%dx%d" % (dims[0], dims[1]) if dims else "512x512"
    def expand(arg):
        return arg.replace("{src}", src).replace("{size}", size).replace("{dst}", dst_path)

    try:
        if kind == "stdout":
            result = subprocess.run([expand(a) for a in argv],
                                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                    stdin=subprocess.DEVNULL, timeout=CONVERSION_TIMEOUT)
            if result.returncode != 0: return None
            return result.stdout

        elif kind == "file":
            subprocess.run([expand(a) for a in argv],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           stdin=subprocess.DEVNULL, timeout=CONVERSION_TIMEOUT)
            with open(dst_path, "rb") as fh: return fh.read()

    except (OSError, subprocess.TimeoutExpired, ValueError): return None


_BACKEND_TABLE = lambda: dict((name, (kind, argv)) for name, kind, argv in BACKENDS)

def convert_to_png(path: str, fmt: str, dims: tuple) -> bytes:
    # Normalises an image file to PNG bytes, or raises ConversionError.
    # Output is validated as a well-formed PNG with matching dimensions,
    # so codec-less tool builds are treated as absent backends.
    global _winner, _last_backend

    table = _BACKEND_TABLE()
    for name in _backend_order(fmt):
        if not _backend_available(name): continue
        kind, argv = table[name]
        png = None
        if kind == "file":
            fd, dst_path = tempfile.mkstemp(prefix="lc_img_", suffix=".png")
            os.close(fd)
            try: png = _run_backend(name, kind, argv, path, fmt, dims, dst_path)
            finally:
                try: os.unlink(dst_path)
                except OSError: pass
        else:
            png = _run_backend(name, kind, argv, path, fmt, dims)

        out_dims = _png_dims(png) if png else None
        if out_dims is not None and (dims is None or out_dims == dims):
            _last_backend = name
            if not _env_backend: _winner = name
            return png

    raise ConversionError("no conversion backend for %s" % fmt)


##########
# Caching #
##########

def _cache_get(key):
    entry = _cache.get(key)
    if entry is None: return None
    _cache.move_to_end(key)
    return entry


def _cache_put(key, entry):
    global _cache_bytes
    previous = _cache.pop(key, None)
    if previous is not None: _cache_bytes -= len(previous[0])
    _cache[key] = entry
    _cache_bytes += len(entry[0])
    while _cache_bytes > MAX_CACHE_BYTES and len(_cache) > 1:
        _, evicted = _cache.popitem(last=False)
        _cache_bytes -= len(evicted[0])


########
# API  #
########

class NormalisedImage:
    # A terminal-transmissible PNG plus its source metadata
    def __init__(self, png: bytes, width: int, height: int, source_format: str, converted: bool):
        self.png = png
        self.width = width
        self.height = height
        self.source_format = source_format
        self.converted = converted


def load_image(path: str, max_source_bytes: int = MAX_SOURCE_BYTES) -> NormalisedImage:
    # Loads and normalises an image file, or raises ConversionError with a
    # short user-facing reason. Repeat loads of an unmodified file are free.
    try:
        stat = os.stat(path)
    except OSError:
        raise ConversionError("file not found")

    if not os.path.isfile(path):
        raise ConversionError("not a file")
    if stat.st_size == 0:
        raise ConversionError("empty file")
    if stat.st_size > max_source_bytes:
        raise ConversionError("file too large (%.1f MiB)" % (stat.st_size / (1024 * 1024)))

    key = (os.path.abspath(path), stat.st_mtime_ns, stat.st_size)
    cached = _cache_get(key)
    if cached is not None:
        png, width, height, source_format, converted = cached
        return NormalisedImage(png, width, height, source_format, converted)

    try:
        with open(path, "rb") as fh: data = fh.read()
    except OSError:
        raise ConversionError("could not read file")

    try: source_format, width, height = parse_image_header(data)
    except ValueError:
        raise ConversionError("unsupported image format")

    if source_format == "PNG":
        png = data
        converted = False
    else:
        png = convert_to_png(path, source_format, (width, height))
        converted = True

    if len(png) > MAX_CONVERTED_BYTES:
        raise ConversionError("converted image too large (%.1f MiB)" % (len(png) / (1024 * 1024)))

    _cache_put(key, (png, width, height, source_format, converted))
    return NormalisedImage(png, width, height, source_format, converted)


######################
# Diagnostics & test #
######################

def available_backends() -> list:
    out = []
    for name, kind, _ in BACKENDS:
        if name == "pil":
            try:
                import PIL.Image
                avail = True
            except ImportError: avail = False
        elif name == "libwebp-ctypes": avail = _get_libwebp() is not None
        elif kind == "proc":           avail = True
        elif name == "gdk-pixbuf":     avail = shutil.which("gdk-pixbuf-thumbnailer") is not None
        else:                          avail = shutil.which(name) is not None
        out.append((name, avail))
    return out


def reset() -> None:
    # Clears all dynamic conversion state (used by tests)
    global _winner, _last_backend, _env_backend, _cache_bytes
    _winner = None
    _last_backend = None
    _env_backend = os.environ.get("LC_IMAGE_BACKEND")
    _cache.clear()
    _cache_bytes = 0
    _libwebp_cache["lib"] = None
    _libwebp_cache["probed"] = False


def force_backend(name: str) -> None:
    # Forces a specific backend name, strict (testing/debugging); None to clear
    global _env_backend, _winner
    _env_backend = name if name in [n for n, _, _ in BACKENDS] else None
    _winner = None
