import gzip
import shutil
import struct
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np


NIFTI_DTYPES = {
    2: np.uint8,
    4: np.int16,
    8: np.int32,
    16: np.float32,
    64: np.float64,
    256: np.int8,
    512: np.uint16,
    768: np.uint32,
    1024: np.int64,
    1280: np.uint64,
}

NUMPY_TO_NIFTI = {
    np.dtype(np.uint8): (2, 8),
    np.dtype(np.int16): (4, 16),
    np.dtype(np.int32): (8, 32),
    np.dtype(np.float32): (16, 32),
    np.dtype(np.float64): (64, 64),
    np.dtype(np.int8): (256, 8),
    np.dtype(np.uint16): (512, 16),
    np.dtype(np.uint32): (768, 32),
    np.dtype(np.int64): (1024, 64),
    np.dtype(np.uint64): (1280, 64),
}


def _read_bytes(path: Path) -> bytes:
    path = Path(path)
    if path.name.endswith(".gz"):
        with gzip.open(path, "rb") as f:
            return f.read()
    return path.read_bytes()


def _write_bytes(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.name.endswith(".gz"):
        with gzip.open(path, "wb") as f:
            f.write(data)
    else:
        path.write_bytes(data)


def read_header(path: Path) -> dict:
    blob = _read_bytes(path)
    if len(blob) < 348:
        raise ValueError(f"{path} is too small to be a NIfTI file")

    sizeof_hdr_le = struct.unpack("<I", blob[:4])[0]
    sizeof_hdr_be = struct.unpack(">I", blob[:4])[0]
    if sizeof_hdr_le == 348:
        endian = "<"
    elif sizeof_hdr_be == 348:
        endian = ">"
    else:
        raise ValueError(f"{path} does not look like a NIfTI-1 file")

    dim = struct.unpack(endian + "8h", blob[40:56])
    ndim = int(dim[0])
    shape = tuple(int(x) for x in dim[1:1 + ndim])
    datatype = struct.unpack(endian + "h", blob[70:72])[0]
    bitpix = struct.unpack(endian + "h", blob[72:74])[0]
    pixdim = struct.unpack(endian + "8f", blob[76:108])
    vox_offset = int(struct.unpack(endian + "f", blob[108:112])[0])
    scl_slope = struct.unpack(endian + "f", blob[112:116])[0]
    scl_inter = struct.unpack(endian + "f", blob[116:120])[0]

    if datatype not in NIFTI_DTYPES:
        raise ValueError(f"Unsupported NIfTI datatype {datatype} in {path}")
    if vox_offset < 348:
        vox_offset = 348

    return {
        "blob": blob,
        "endian": endian,
        "shape": shape,
        "datatype": datatype,
        "bitpix": bitpix,
        "pixdim": tuple(float(x) for x in pixdim[1:1 + ndim]),
        "vox_offset": vox_offset,
        "scl_slope": scl_slope,
        "scl_inter": scl_inter,
    }


def read_flat_data(path: Path) -> Tuple[np.ndarray, dict]:
    info = read_header(path)
    blob = info["blob"]
    dtype = np.dtype(NIFTI_DTYPES[info["datatype"]]).newbyteorder(info["endian"])
    count = int(np.prod(info["shape"]))
    data = np.frombuffer(blob, dtype=dtype, count=count, offset=info["vox_offset"]).copy()
    return data, info


def unique_values(path: Path) -> Iterable[int]:
    data, info = read_flat_data(path)
    slope = info["scl_slope"]
    inter = info["scl_inter"]
    if slope not in (0, 1):
        data = data.astype(np.float64) * slope + inter
    return sorted(int(x) for x in np.unique(np.rint(data)))


def _updated_header(info: dict, dtype: np.dtype) -> bytes:
    dtype = np.dtype(dtype)
    if dtype not in NUMPY_TO_NIFTI:
        raise ValueError(f"Cannot write dtype {dtype} as NIfTI")
    datatype, bitpix = NUMPY_TO_NIFTI[dtype]
    header = bytearray(info["blob"][:info["vox_offset"]])
    endian = info["endian"]
    header[70:72] = struct.pack(endian + "h", datatype)
    header[72:74] = struct.pack(endian + "h", bitpix)
    header[112:116] = struct.pack(endian + "f", 1.0)
    header[116:120] = struct.pack(endian + "f", 0.0)
    return bytes(header)


def remap_label_file(src: Path, dst: Path, label_map: Dict[int, int], dtype=np.uint16) -> None:
    data, info = read_flat_data(src)
    slope = info["scl_slope"]
    inter = info["scl_inter"]
    if slope not in (0, 1):
        data = data.astype(np.float64) * slope + inter
    data = np.rint(data).astype(np.int64, copy=False)

    present = set(int(x) for x in np.unique(data))
    unknown = sorted(present.difference(label_map.keys()))
    if unknown:
        raise ValueError(f"Unexpected labels in {src}: {unknown}. Known labels: {sorted(label_map)}")

    out = np.zeros(data.shape, dtype=dtype)
    for src_label, dst_label in label_map.items():
        if src_label == 0 and dst_label == 0:
            continue
        out[data == src_label] = dst_label

    out_dtype = np.dtype(dtype)
    header = _updated_header(info, out_dtype)
    _write_bytes(Path(dst), header + out.astype(out_dtype, copy=False).tobytes(order="C"))


def copy_nifti(src: Path, dst: Path) -> None:
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def write_zero_like(src: Path, dst: Path) -> None:
    data, info = read_flat_data(src)
    zero = np.zeros(data.shape, dtype=data.dtype)
    header = info["blob"][:info["vox_offset"]]
    _write_bytes(Path(dst), header + zero.tobytes(order="C"))


def write_flat_like(src: Path, dst: Path, flat_data: np.ndarray, dtype=np.uint16) -> None:
    _, info = read_flat_data(src)
    expected = int(np.prod(info["shape"]))
    if flat_data.size != expected:
        raise ValueError(f"Expected {expected} voxels for {src}, got {flat_data.size}")
    out_dtype = np.dtype(dtype)
    header = _updated_header(info, out_dtype)
    _write_bytes(Path(dst), header + flat_data.astype(out_dtype, copy=False).ravel().tobytes(order="C"))


def write_raw_flat_like(src: Path, dst: Path, flat_data: np.ndarray) -> None:
    """Write reordered image voxels while preserving the original NIfTI header."""
    _, info = read_flat_data(src)
    expected = int(np.prod(info["shape"]))
    if flat_data.size != expected:
        raise ValueError(f"Expected {expected} voxels for {src}, got {flat_data.size}")
    dtype = np.dtype(NIFTI_DTYPES[info["datatype"]]).newbyteorder(info["endian"])
    header = info["blob"][:info["vox_offset"]]
    raw = np.asarray(flat_data).astype(dtype, copy=False).ravel(order="C")
    _write_bytes(Path(dst), header + raw.tobytes(order="C"))
