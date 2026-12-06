"""眼鏡のフレーム（左右のリム）をなぞって、中心線と「見えている角度」を出す。
  uv run --quiet --no-project --python 3.11 --with pillow --with numpy --with scipy python examples/s1_material/2x_10_rims.py
出力: work/s1/parts/_rims.npz（L/R それぞれ: 中心線 pts[N,2]、法線 nrm、見えているか vis[N]、
      内側・外側の暗い線の位置 din/dout[N]、色 cols[N,3,3]=内側の線・クリーム・外側の線）
      work/s1/parts/_dbg/rim_trace.png（なぞった線: 見えている所=緑、隠れている所=赤）
作り方: レンズの楕円のまわりを0.25度刻みで切り開き、「暗い線・クリーム色・暗い線」の並び（幅約8px）の
中心をなめらかにたどる（動的計画法）。見えている角度 = 中央が明るく、両脇に暗い線がある角度。
隠れている角度の中心線は、見えている角度に当てはめた楕円＋両端のずれの直線補間で決める。"""
import importlib, sys, os
import numpy as np
from scipy import ndimage as ni
sys.path.insert(0, os.path.dirname(__file__))
C = importlib.import_module("2x_00_common")

LENS0 = {"L": (876, 850, 124, 116), "R": (1235, 816, 133, 119)}  # 02_build_base.py と同じ初期値
N = 1440                      # 0.25度刻み
# 髪ごしに透けるリムへの合わせ込みをするか。左は上の弧が約5.5px外にずれていたので合わせる。
# 右は元の位置で髪の担当の測定でも合っており、合わせ込むと並んで走る髪の筋に引かれる所があるので、動かさない。
ALIGN_THROUGH_HAIR = {"L": True, "R": False}
RHO = np.arange(-22, 22.01, 0.5)
HALF = 7.0                    # 断面を取る半幅(px)。リムは暗い線の中心どうしで約5.5px、外側まで約8px
K = np.arange(-HALF, HALF + 0.01, 0.5)


def frame_of(el):
    """楕円 (cx,cy,rx,ry,rot) 上の点と外向きの法線。"""
    cx, cy, rx, ry, rot = el
    th = np.deg2rad(np.arange(N) * 360 / N)
    c, s = np.cos(rot), np.sin(rot)
    ex, ey = rx * np.cos(th), ry * np.sin(th)
    nx, ny = ry * np.cos(th), rx * np.sin(th)
    n = np.hypot(nx, ny)
    return (np.stack([cx + c * ex - s * ey, cy + s * ex + c * ey], 1),
            np.stack([(c * nx - s * ny) / n, (s * nx + c * ny) / n], 1))


def sample(img, pts, nrm, offs):
    xs = pts[:, 0][None] + offs[:, None] * nrm[:, 0][None]
    ys = pts[:, 1][None] + offs[:, None] * nrm[:, 1][None]
    if img.ndim == 2:
        return ni.map_coordinates(img, [ys, xs], order=1)
    return np.dstack([ni.map_coordinates(img[..., c], [ys, xs], order=1) for c in range(3)])


def trace(L, el):
    """楕円からのずれ rho[N] を動的計画法で求める（2周して2周目を使う＝つなぎ目なし）。"""
    pts, nrm = frame_of(el)
    S = sample(L, pts, nrm, RHO)                                   # [rho, theta]
    sh = int(3 / 0.5)                                              # 暗い線は中心から±3px
    ridge = S - 0.5 * (np.roll(S, sh, 0) + np.roll(S, -sh, 0))
    dark = np.minimum(np.roll(S, sh, 0), np.roll(S, -sh, 0))
    score = np.clip(ridge, 0, 120) * (dark < 150)                  # 両脇が暗い線のときだけ点が入る
    score[:sh] = score[-sh:] = 0
    score = np.tile(score, (1, 2))
    M, T = score.shape
    cost = np.full((M, T), -1e9, np.float32); back = np.zeros((M, T), np.int8)
    cost[:, 0] = score[:, 0]
    steps = (-1, 0, 1)
    for t in range(1, T):
        cand = np.stack([np.roll(cost[:, t - 1], -d) - 6.0 * abs(d) for d in steps])  # d: 前の位置 = 今 + d
        cand[0, -1] = cand[2, 0] = -1e9
        k = cand.argmax(0)
        cost[:, t] = cand[k, np.arange(M)] + score[:, t] - 0.004 * (RHO / 0.5) ** 2      # 楕円から離れすぎない
        back[:, t] = np.array(steps)[k]
    path = np.zeros(T, int); path[-1] = cost[:, -1].argmax()
    for t in range(T - 1, 0, -1):
        path[t - 1] = path[t] + back[path[t], t]
    return RHO[path[N:]], pts, nrm


def fit_ellipse(p):
    """点列に楕円を当てはめる（一般の2次曲線の最小二乗）。返り値 (cx,cy,rx,ry,rot)。"""
    x, y = p[:, 0] - p[:, 0].mean(), p[:, 1] - p[:, 1].mean()
    A = np.stack([x * x, x * y, y * y, x, y], 1)
    a, b, c, d, e = np.linalg.lstsq(A, np.ones(len(x)), rcond=None)[0]
    M = np.array([[a, b / 2], [b / 2, c]])
    cen = np.linalg.solve(2 * M, -np.array([d, e]))
    k = 1 + cen @ M @ cen
    w, v = np.linalg.eigh(M / k)
    rx, ry = 1 / np.sqrt(w)
    rot = np.arctan2(v[1, 0], v[0, 0])
    return cen[0] + p[:, 0].mean(), cen[1] + p[:, 1].mean(), rx, ry, rot


def runs_clean(vis, min_run, grow):
    """短すぎる「見えている」区間を消し、隠れ区間を少し広げる（円周でつながっている）。"""
    v = np.tile(vis, 3)
    v = ni.binary_opening(v, np.ones(min_run))
    v = ni.binary_erosion(v, np.ones(2 * grow + 1))
    return v[N:2 * N]


def interp_gaps(val, vis):
    """隠れている角度の値を、両端の見えている値から直線で補間する（円周）。"""
    i = np.arange(3 * N); v = np.tile(vis, 3)
    if val.ndim == 1:
        return np.interp(i, i[v], np.tile(val, 3)[v])[N:2 * N]
    flat = np.tile(val.reshape(N, -1), (3, 1))
    return np.stack([np.interp(i, i[v], flat[v, j]) for j in range(flat.shape[1])], 1)[N:2 * N].reshape(val.shape)


def measure(B, c, nrm, min_run=10):
    """中心線 c のまわりの断面から、内側・外側の暗い線の位置(din<0<dout)、3色（内側の線・クリーム・外側の線）、
    見えているかどうかを出す。見えている = 中央がクリーム色で、両脇の決まった幅の所に暗い線がある。"""
    prof = sample(B, c, nrm, K).transpose(1, 0, 2)                 # [theta, k, 3]
    pl = C.luma(prof)
    inner, outer = (K >= -5.5) & (K <= -1.5), (K >= 1.5) & (K <= 5.5)
    din, dout = K[inner][pl[:, inner].argmin(1)], K[outer][pl[:, outer].argmin(1)]
    kk = lambda v: np.clip(np.round((v - K[0]) / 0.5).astype(int), 0, len(K) - 1)
    i = np.arange(N)
    cols = np.stack([prof[i, kk(din)], prof[:, np.abs(K) <= 0.5].mean(1), prof[i, kk(dout)]], 1)
    width = dout - din
    rough = (C.luma(cols[:, 1]) > 185) & (pl[:, inner].min(1) < 140) & (pl[:, outer].min(1) < 140)
    wmed = np.median(width[rough])
    # 髪がかぶるとクリーム色が灰色っぽく暗くなる（赤が下がる）。頬の赤みや光で色が変わる所は赤が高いままなので残る
    vis = rough & (cols[:, 1, 0] > 226) & (np.abs(width - wmed) < 1.8)
    return din, dout, cols, runs_clean(vis, min_run, 5)


def template_ncc(B, c, nrm, t):
    """中心線 c での断面の明るさと、見えているリムの断面の型 t との相関（角度ごと）。"""
    p = C.luma(sample(B, c, nrm, K).transpose(1, 0, 2))
    p = p - p.mean(1, keepdims=True)
    return (p * t).sum(1) / (np.sqrt((p * p).sum(1) * (t * t).sum()) + 1e-6)


def through_hair_offset(B, c, nrm, vis):
    """髪ごしに透けて見えるリムへの合わせ込み（判定 2026-11-14 の髪 B1 で見つかったずれの修正）。
    角度×法線方向のずれ（±10px）ごとに「断面の型との相関」を出し、その上をなめらかにたどる（動的計画法）。
    見えている角度はずれ0に固定するので、見えている所との継ぎ目は必ずつながる。
    たどった結果、まわり15度の相関が0.05以上よくならない所は、元の位置（ずれ0）に戻す。"""
    pl = C.luma(sample(B, c, nrm, K).transpose(1, 0, 2))
    t = np.median(pl[vis], 0)
    t = t - t.mean()
    offs = np.arange(-10, 10.01, 0.5)
    zero = len(offs) // 2
    sc = np.clip(np.stack([template_ncc(B, c + d * nrm, nrm, t) for d in offs]), 0, 1)
    sc[:, vis] = -1e3
    sc[zero, vis] = 1
    start = int(np.nonzero(vis)[0][0])                              # 見えている角度から始めて1周する
    sc = np.roll(sc, -start, 1)
    M = len(offs)
    cost = np.full((M, N), -1e9, np.float32)
    back = np.zeros((M, N), np.int8)
    cost[:, 0] = sc[:, 0]
    steps = (-1, 0, 1)
    for i in range(1, N):
        cand = np.stack([np.roll(cost[:, i - 1], -s) - 0.08 * abs(s) for s in steps])
        cand[0, -1] = cand[2, 0] = -1e9
        k = cand.argmax(0)
        cost[:, i] = cand[k, np.arange(M)] + sc[:, i]
        back[:, i] = np.array(steps)[k]
    path = np.zeros(N, int)
    path[-1] = cost[:, -1].argmax()
    for i in range(N - 1, 0, -1):
        path[i - 1] = path[i] + back[path[i], i]
    d = np.roll(offs[path], start)
    d = ni.gaussian_filter1d(d, 12, mode="wrap")
    before, after = template_ncc(B, c, nrm, t), template_ncc(B, c + d[:, None] * nrm, nrm, t)
    gain = ni.uniform_filter1d(np.where(vis, 0, after - before), 121, mode="wrap")
    d = ni.gaussian_filter1d(d * (gain > 0.05), 12, mode="wrap")
    hid = ni.gaussian_filter1d((~vis).astype(np.float32), 12, mode="wrap")
    d = d * np.clip((hid - 0.5) * 2, 0, 1)                         # 見えている所との境目へ向けて、約3度かけてずれを0に戻す（段を作らない）
    d[vis] = 0
    return d, t, (gain > 0.05) & ~vis


def ellipse_offset(pts, nrm, el):
    """各点から法線方向に進んで楕円 el にぶつかるまでの符号つき距離。"""
    cx, cy, rx, ry, rot = el
    o = np.arange(-25, 25.01, 0.25)
    x = pts[:, 0][:, None] + o[None] * nrm[:, 0][:, None] - cx
    y = pts[:, 1][:, None] + o[None] * nrm[:, 1][:, None] - cy
    u, v = x * np.cos(rot) + y * np.sin(rot), -x * np.sin(rot) + y * np.cos(rot)
    return o[np.abs((u / rx) ** 2 + (v / ry) ** 2 - 1).argmin(1)]


def solve(B, L, key):
    el = (*LENS0[key], 0.0)
    for it in range(3):
        rho, pts, nrm = trace(L, el)
        c = pts + rho[:, None] * nrm
        vis = measure(B, c, nrm)[3]
        el = fit_ellipse(c[vis])
    rho = ni.gaussian_filter1d(interp_gaps(rho, vis), 6, mode="wrap")   # 隠れた角度は補間し、全体を軽くならす
    c = pts + rho[:, None] * nrm
    din, dout, cols, vis = measure(B, c, nrm, 40)   # 仕上げでは、短い「見えている」区間（10度未満）は引き直しに回す
    d, t, used = through_hair_offset(B, c, nrm, vis)
    top = ~vis & (c[:, 1] < {"L": 760, "R": 725}[key])            # 上の弧（髪の下）
    before = template_ncc(B, c, nrm, t)
    c2 = c + d[:, None] * nrm
    after = template_ncc(B, c2, nrm, t)
    print(key, "through-hair fit: angles used", int(used.sum()), "| top arc: mean shift(px, +=outward)", round(float(d[top].mean()), 2),
          "top y at arc centre before/after", round(float(c[top, 1].min()), 1), round(float(c2[top, 1].min()), 1),
          "| mean ncc before/after", round(float(before[top].mean()), 2), round(float(after[top].mean()), 2),
          "| max step between neighbours(px)", round(float(np.abs(np.diff(c2, axis=0)).max()), 2))
    if ALIGN_THROUGH_HAIR[key]:
        # 透けて見える点をそのままなぞると形が波打つので、「見えている点＋透けて見える点」に楕円を当て直し、
        # 隠れている角度はその楕円に乗せる（見えている角度は元のまま。境目は、楕円からのずれを直線でつないで合わせる）。
        el2 = fit_ellipse(np.concatenate([c[vis], c2[used]]))
        r2 = ellipse_offset(c, nrm, el2)                          # いまの中心線から新しい楕円までの距離
        # 楕円だけでは透けて見える線から2〜4px外れる所が残るので、透けて見える点とのずれを15度の幅でならして足す
        r2 = r2 + ni.gaussian_filter1d(np.where(used, d - r2, 0), 60, mode="wrap") / np.maximum(
            ni.gaussian_filter1d(used.astype(np.float32), 60, mode="wrap"), 0.3)
        hid = ni.gaussian_filter1d((~vis).astype(np.float32), 40, mode="wrap")
        r2 = r2 * np.clip((hid - 0.5) * 2, 0, 1)                   # 見えている所との境目へ向けて、約10度かけて0に戻す（角を作らない）
        r2[vis] = 0
        c3 = c + r2[:, None] * nrm
        final = template_ncc(B, c3, nrm, t)
        print(key, "refit ellipse", [round(float(v), 2) for v in el2], "| top arc: mean shift(px)", round(float(r2[top].mean()), 2),
              "top y", round(float(c3[top, 1].min()), 1), "mean ncc", round(float(final[top].mean()), 2),
              "| max step between neighbours(px)", round(float(np.abs(np.diff(c3, axis=0)).max()), 2))
        c = c3
    f = lambda v: ni.gaussian_filter1d(interp_gaps(v, vis), 6, mode="wrap")
    din, dout = f(din), f(dout)
    cols = np.broadcast_to(np.median(cols[vis], 0), cols.shape).copy()   # 引き直し用の色は、見えている所の中央値（左右別）
    print(key, "ellipse", [round(float(v), 2) for v in el], "visible", f"{vis.mean():.1%}",
          "max dev from ellipse(px)", round(float(np.abs(rho).max()), 1), "width(px) median", round(float(np.median(dout - din)) + 2, 1),
          "colors", cols[0].astype(int).tolist())
    return dict(pts=c, nrm=nrm, vis=vis, din=din, dout=dout, cols=cols)


if __name__ == "__main__":
    B = C.base(); L = C.luma(B)
    out = {}
    show = B.copy()
    for key in LENS0:
        r = solve(B, L, key)
        out.update({f"{key}_{k}": v for k, v in r.items()})
        for (x, y), v in zip(r["pts"], r["vis"]):
            show[int(round(y)), int(round(x))] = (0, 255, 0) if v else (255, 0, 0)
    np.savez(C.OUT + "_rims.npz", **out)
    C.dbg("rim_trace", show, (720, 660, 1420, 1000), 2)
