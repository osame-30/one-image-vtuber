"""Evaluate an exported .moc3 with the Live2D Cubism Core that VTube Studio ships (what VTS will draw, without VTS).

psd2live's preview and its moc3 export disagree for the neck (S3, 2026-11-22), so shapes that matter in VTS are measured
here: set parameters, update, read a drawable's vertex positions in canvas pixels (x right, y down).
  from cubism_eval import Moc
  m = Moc("work/s3/vts/model.moc3"); m.set(ParamAngleX=45); m.verts("ArtMeshNeck2")   # -> (n, 2) array
Runs on the system python (numpy). The DLL is VTS's own copy and is only loaded, never copied or changed.
"""
import ctypes as C, os
from pathlib import Path

import numpy as np

DLL = os.environ.get("VTS_DIR", "C:/Program Files (x86)/Steam/steamapps/common/VTube Studio") + "/VTube Studio_Data/Plugins/x86_64/Live2DCubismCore.dll"   # VTS_DIR: your VTube Studio folder


class V2(C.Structure):
    _fields_ = [("x", C.c_float), ("y", C.c_float)]


def _aligned(size, align):
    raw = C.create_string_buffer(size + align)
    addr = (C.addressof(raw) + align - 1) // align * align
    return raw, addr


class Moc:
    def __init__(self, path):
        d = self.d = C.CDLL(DLL)
        for name, res, args in (("csmReviveMocInPlace", C.c_void_p, [C.c_void_p, C.c_uint]),
                                ("csmGetSizeofModel", C.c_uint, [C.c_void_p]),
                                ("csmInitializeModelInPlace", C.c_void_p, [C.c_void_p, C.c_void_p, C.c_uint]),
                                ("csmUpdateModel", None, [C.c_void_p]),
                                ("csmGetParameterCount", C.c_int, [C.c_void_p]),
                                ("csmGetParameterIds", C.POINTER(C.c_char_p), [C.c_void_p]),
                                ("csmGetParameterValues", C.POINTER(C.c_float), [C.c_void_p]),
                                ("csmGetParameterDefaultValues", C.POINTER(C.c_float), [C.c_void_p]),
                                ("csmGetDrawableCount", C.c_int, [C.c_void_p]),
                                ("csmGetDrawableIds", C.POINTER(C.c_char_p), [C.c_void_p]),
                                ("csmGetDrawableVertexCounts", C.POINTER(C.c_int), [C.c_void_p]),
                                ("csmGetDrawableVertexPositions", C.POINTER(C.POINTER(V2)), [C.c_void_p]),
                                ("csmGetDrawableVertexUvs", C.POINTER(C.POINTER(V2)), [C.c_void_p]),
                                ("csmGetDrawableIndexCounts", C.POINTER(C.c_int), [C.c_void_p]),
                                ("csmGetDrawableIndices", C.POINTER(C.POINTER(C.c_ushort)), [C.c_void_p]),
                                ("csmReadCanvasInfo", None, [C.c_void_p, C.POINTER(V2), C.POINTER(V2), C.POINTER(C.c_float)])):
            f = getattr(d, name); f.restype = res; f.argtypes = args
        data = Path(path).read_bytes()
        self._mraw, maddr = _aligned(len(data), 64)
        C.memmove(maddr, data, len(data))
        self.moc = d.csmReviveMocInPlace(maddr, len(data))
        assert self.moc, "moc3 not revived (version newer than this Core?)"
        size = d.csmGetSizeofModel(self.moc)
        self._xraw, xaddr = _aligned(size, 16)
        self.model = d.csmInitializeModelInPlace(self.moc, xaddr, size)
        n = d.csmGetParameterCount(self.model)
        ids = d.csmGetParameterIds(self.model)
        self.pid = {ids[i].decode(): i for i in range(n)}
        self.pv, self.pdef = d.csmGetParameterValues(self.model), d.csmGetParameterDefaultValues(self.model)
        nd = d.csmGetDrawableCount(self.model); dids = d.csmGetDrawableIds(self.model)
        self.did = {dids[i].decode(): i for i in range(nd)}
        size_px, origin, ppu = V2(), V2(), C.c_float()
        d.csmReadCanvasInfo(self.model, C.byref(size_px), C.byref(origin), C.byref(ppu))
        self.origin, self.ppu = (origin.x, origin.y), ppu.value
        self.set()

    def set(self, **params):
        """All parameters to their defaults, then the given ones; updates the model."""
        for i in range(len(self.pid)):
            self.pv[i] = self.pdef[i]
        for k, v in params.items():
            self.pv[self.pid[k]] = v
        self.d.csmUpdateModel(self.model)

    def verts(self, drawable):
        i = self.did[drawable]
        n = self.d.csmGetDrawableVertexCounts(self.model)[i]
        p = self.d.csmGetDrawableVertexPositions(self.model)[i]
        a = np.array([(p[j].x, p[j].y) for j in range(n)])
        return np.stack([self.origin[0] + a[:, 0] * self.ppu, self.origin[1] - a[:, 1] * self.ppu], 1)

    def mask(self, drawable, box):
        """Filled silhouette of a drawable as a bool array over canvas box (L, T, W, H), 1 px per canvas px."""
        from PIL import Image, ImageDraw
        i = self.did[drawable]
        n = self.d.csmGetDrawableIndexCounts(self.model)[i]
        idx = self.d.csmGetDrawableIndices(self.model)[i]
        v = self.verts(drawable) - np.array(box[:2])
        im = Image.new("L", tuple(box[2:])); dr = ImageDraw.Draw(im)
        for t in range(0, n, 3):
            dr.polygon([tuple(v[idx[t + k]]) for k in range(3)], fill=255)
        return np.asarray(im) > 0

    def uvs(self, drawable):
        i = self.did[drawable]
        n = self.d.csmGetDrawableVertexCounts(self.model)[i]
        p = self.d.csmGetDrawableVertexUvs(self.model)[i]
        return np.array([(p[j].x, p[j].y) for j in range(n)])


if __name__ == "__main__":
    m = Moc("work/s3/vts/model.moc3")
    v = m.verts("ArtMeshNeck2")
    print("neck verts", len(v), "bbox", v.min(0).round(), v.max(0).round(), "params", len(m.pid))
