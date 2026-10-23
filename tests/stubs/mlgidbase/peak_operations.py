"""Placeholder for mlgidbase.peak_operations.

`_iou_edges_blocked` and `build_tracked_peaks_dtype` are vendored verbatim
from mlgidbase's real source - mlgidfly's peak-tracking tests exercise
these algorithms directly (via mlgidfly.mlgidBASE_untils._track_peaks /
finalize_peak_tracking), so they need to behave exactly like the real
package, not just be importable. Keep this in sync with mlgidbase's
peak_operations.py if that implementation changes.
"""
import numpy as np
import h5py

_IOU_BLOCK_TARGET_BYTES = 1_000_000_000
_IOU_BYTES_PER_PAIR = 64


def _iou_edges_blocked(boxes, threshold, frame_num=None, window_size=None):
    """Upper-triangle (i, j) pairs with IoU(boxes[i], boxes[j]) >= threshold,
    computed in row blocks instead of one dense (N, N) matrix.

    If `window_size` is given (with `frame_num`, one entry per box), pairs
    more than `window_size` frames apart are dropped regardless of IoU."""
    n = len(boxes)
    block = int(max(16, min(
        4096,
        _IOU_BLOCK_TARGET_BYTES // (_IOU_BYTES_PER_PAIR * max(n, 1)),
    )))

    b = boxes[np.newaxis, :, :]
    edges_i = []
    edges_j = []
    for start in range(0, n, block):
        stop = min(start + block, n)
        a = boxes[start:stop, np.newaxis, :]

        x_left = np.maximum(a[..., 0], b[..., 0])
        y_top = np.maximum(a[..., 1], b[..., 1])
        x_right = np.minimum(a[..., 2], b[..., 2])
        y_bottom = np.minimum(a[..., 3], b[..., 3])

        inter_area = np.maximum(0, x_right - x_left) * np.maximum(0, y_bottom - y_top)
        area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
        area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
        union_area = area_a + area_b - inter_area

        iou = inter_area / (union_area + 1e-6)
        np.nan_to_num(iou, copy=False, nan=0.0)

        ii, jj = np.nonzero(iou >= threshold)
        keep = (ii + start) < jj
        if window_size is not None:
            gap = np.abs(frame_num[start:stop][ii] - frame_num[jj])
            keep &= gap <= window_size
        edges_i.append((ii[keep] + start).astype(np.int64))
        edges_j.append(jj[keep].astype(np.int64))

    if not edges_i:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    return np.concatenate(edges_i), np.concatenate(edges_j)


def build_tracked_peaks_dtype(n_frames=None):
    """Dtype for the tracked-peaks table: id, CIF/h/k/l (phase attribution,
    'unmatched'/NaN if none), then `frame_list`/`peak_list` -- parallel
    variable-length arrays holding, per track, the frames it has a member in
    and that frame's fitted-peak id (`peak_list` uses the same name and
    convention as the `peak_list` vlen field already used for matched peaks).

    n_frames is accepted (unused) so existing positional callers don't
    need to change."""
    vlen_int = h5py.vlen_dtype(np.int32)
    return np.dtype([
        ("id", "i4"), ("CIF", "S64"), ("h", "f4"), ("k", "f4"), ("l", "f4"),
        ("frame_list", vlen_int), ("peak_list", vlen_int),
    ])
