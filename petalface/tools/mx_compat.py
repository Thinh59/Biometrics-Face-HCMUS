# """
# Minimal pure-python replacement for the parts of MXNet used by PETALface.

# Why: mxnet (1.x) has no wheels for Python 3.10/3.11 that Kaggle/Colab ship, but the
# PETALface code only needs:
#   * mx.recordio.MXIndexedRecordIO / mx.recordio.unpack  (read insightface .rec/.idx)
#   * mx.image.imdecode / mx.image.resize_short           (decode .bin verification sets)
#   * mx.nd.transpose / mx.ndarray.flip / .asnumpy()

# `tools/patch_petalface.py` rewrites `import mxnet as mx` into
# `try: import mxnet as mx / except: import mx_compat as mx`, so the real MXNet is
# still used when it is installed.
# """
# import os
# import struct
# from collections import namedtuple

# import cv2
# import numpy as np

# # --------------------------------------------------------------------------- #
# # NDArray-like wrapper
# # --------------------------------------------------------------------------- #


# class _NDArray:
#     def __init__(self, arr):
#         self._a = np.ascontiguousarray(arr)

#     @property
#     def shape(self):
#         return self._a.shape

#     def asnumpy(self):
#         return self._a


# class _ND:
#     @staticmethod
#     def transpose(data, axes):
#         return _NDArray(np.transpose(_np(data), axes))

#     @staticmethod
#     def flip(data, axis):
#         return _NDArray(np.flip(_np(data), axis=axis))

#     @staticmethod
#     def array(a):
#         return _NDArray(np.asarray(a))


# def _np(x):
#     return x.asnumpy() if isinstance(x, _NDArray) else np.asarray(x)


# nd = _ND()
# ndarray = _ND()

# # --------------------------------------------------------------------------- #
# # image
# # --------------------------------------------------------------------------- #


# class _Image:
#     @staticmethod
#     def imdecode(buf, flag=1, to_rgb=True):
#         if isinstance(buf, _NDArray):
#             buf = buf.asnumpy()
#         arr = np.frombuffer(bytes(buf), dtype=np.uint8)
#         img = cv2.imdecode(arr, cv2.IMREAD_COLOR if flag == 1 else cv2.IMREAD_GRAYSCALE)
#         if img is None:
#             raise ValueError("mx_compat.imdecode: cannot decode image buffer")
#         if flag == 1 and to_rgb:  # MXNet returns RGB
#             img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
#         return _NDArray(img)

#     @staticmethod
#     def resize_short(src, size, interp=2):
#         img = _np(src)
#         h, w = img.shape[:2]
#         if h < w:
#             new_h, new_w = size, int(round(w * size / h))
#         else:
#             new_h, new_w = int(round(h * size / w)), size
#         inter = cv2.INTER_CUBIC if interp == 2 else cv2.INTER_LINEAR
#         return _NDArray(cv2.resize(img, (new_w, new_h), interpolation=inter))


# image = _Image()

# # --------------------------------------------------------------------------- #
# # recordio  (format: https://mxnet.apache.org/versions/1.9.1/api/python/docs/api/mxnet/recordio)
# # --------------------------------------------------------------------------- #

# IRHeader = namedtuple("HEADER", ["flag", "label", "id", "id2"])
# _IR_FORMAT = "IfQQ"
# _IR_SIZE = struct.calcsize(_IR_FORMAT)
# _MAGIC = 0xCED7230A


# class MXRecordIO:
#     def __init__(self, uri, flag="r"):
#         assert flag == "r", "mx_compat only supports reading"
#         self.uri = uri
#         self.fp = open(uri, "rb")

#     def _read_at_current(self):
#         head = self.fp.read(8)
#         if len(head) < 8:
#             return None
#         magic, lrec = struct.unpack("<II", head)
#         if magic != _MAGIC:
#             raise IOError(f"Invalid RecordIO magic in {self.uri}")
#         cflag = lrec >> 29
#         length = lrec & ((1 << 29) - 1)
#         data = self.fp.read(length)
#         pad = (4 - length % 4) % 4
#         if pad:
#             self.fp.read(pad)
#         if cflag in (0,):
#             return data
#         # multi-part record (cflag 1 = start, 2 = middle, 3 = end)
#         parts = [data]
#         while cflag != 3:
#             magic, lrec = struct.unpack("<II", self.fp.read(8))
#             cflag = lrec >> 29
#             length = lrec & ((1 << 29) - 1)
#             parts.append(self.fp.read(length))
#             pad = (4 - length % 4) % 4
#             if pad:
#                 self.fp.read(pad)
#         return struct.pack("<I", _MAGIC).join(parts)

#     def read(self):
#         return self._read_at_current()

#     def close(self):
#         self.fp.close()

#     def __getstate__(self):  # allow DataLoader workers (spawn/fork) to reopen the file
#         d = self.__dict__.copy()
#         d["fp"] = None
#         return d

#     def __setstate__(self, d):
#         self.__dict__.update(d)
#         self.fp = open(self.uri, "rb")


# class MXIndexedRecordIO(MXRecordIO):
#     def __init__(self, idx_path, uri, flag="r", key_type=int):
#         super().__init__(uri, flag)
#         self.idx_path = idx_path
#         self.idx = {}
#         self.keys = []
#         with open(idx_path) as f:
#             for line in f:
#                 line = line.strip().split("\t")
#                 if len(line) < 2:
#                     continue
#                 k = key_type(line[0])
#                 self.idx[k] = int(line[1])
#                 self.keys.append(k)

#     def read_idx(self, idx):
#         self.fp.seek(self.idx[idx])
#         return self._read_at_current()


# def unpack(s):
#     header = IRHeader(*struct.unpack(_IR_FORMAT, s[:_IR_SIZE]))
#     s = s[_IR_SIZE:]
#     if header.flag > 0:
#         label = np.frombuffer(s, np.float32, header.flag)
#         header = header._replace(label=label)
#         s = s[header.flag * 4:]
#     return header, s


# class _RecordIO:
#     MXRecordIO = MXRecordIO
#     MXIndexedRecordIO = MXIndexedRecordIO
#     IRHeader = IRHeader
#     unpack = staticmethod(unpack)


# recordio = _RecordIO()
