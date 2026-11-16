from __future__ import annotations

import os

import mlx.core as mx
import numpy as np

ENABLED = os.environ.get("CATAN_KERNELS", "1") != "0"

_HEADER = """
inline float erf_approx(float x) {
    float a = metal::fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * metal::exp(-a * a);
    return x < 0.0f ? -y : y;
}
inline float gelu(float x) { return 0.5f * x * (1.0f + erf_approx(x * 0.70710678f)); }
inline float dgelu(float x) { return 0.5f * (1.0f + erf_approx(x * 0.70710678f)) + x * 0.3989422804f * metal::exp(-0.5f * x * x); }
"""

_NODE_PRE = """
    uint idx = thread_position_in_grid.x;
    uint B = y_shape[1];
    uint H = gb_shape[1];
    uint YW = y_shape[2];
    uint TW = t_shape[2];
    uint row = idx / H;
    uint h = idx - row * H;
    uint v = row / B;
    uint b = row - v * B;
    float acc = (float)y[row * YW + h] + (float)bias[h] + (float)gb[b * H + h];
    for (uint k = 0; k < 3; k++) {
        float w = nbw[v * 3 + k];
        if (w > 0.0f) {
            float x = (float)y[((uint)nbn[v * 3 + k] * B + b) * YW + H + h] + (float)ze[((uint)nbe[v * 3 + k] * B + b) * H + h];
            acc += w * gelu(x);
        }
        float u = ntw[v * 3 + k];
        if (u > 0.0f) acc += u * (float)t[((uint)nti[v * 3 + k] * B + b) * TW + H + h];
    }
"""
_TILE_PRE = """
    uint idx = thread_position_in_grid.x;
    uint B = y_shape[1];
    uint H = gb_shape[1];
    uint YW = y_shape[2];
    uint TW = t_shape[2];
    uint row = idx / H;
    uint h = idx - row * H;
    uint q = row / B;
    uint b = row - q * B;
    float s = 0.0f;
    for (uint k = 0; k < 6; k++) s += (float)y[((uint)tn[q * 6 + k] * B + b) * YW + 2 * H + h];
    float acc = (float)t[row * TW + h] + (float)bias[h] + (float)gb[b * H + h] + s / 6.0f;
"""
_GRAD_Y = """
    uint idx = thread_position_in_grid.x;
    uint B = du_shape[1];
    uint H = du_shape[2];
    uint YW = y_shape[2];
    uint row = idx / YW;
    uint j = idx - row * YW;
    uint v = row / B;
    uint b = row - v * B;
    float acc = 0.0f;
    if (j < H) {
        acc = (float)du[row * H + j];
    } else if (j < 2 * H) {
        uint h = j - H;
        float pv = (float)y[idx];
        for (uint k = 0; k < 3; k++) {
            float r = nbr[v * 3 + k];
            if (r > 0.0f) acc += r * dgelu(pv + (float)ze[((uint)nbe[v * 3 + k] * B + b) * H + h]) * (float)du[((uint)nbn[v * 3 + k] * B + b) * H + h];
        }
    } else {
        uint h = j - 2 * H;
        for (uint k = 0; k < 3; k++)
            if (ntm[v * 3 + k] > 0.0f) acc += (float)dt[((uint)nti[v * 3 + k] * B + b) * H + h];
        acc /= 6.0f;
    }
    out[idx] = (T)acc;
"""
_GRAD_T = """
    uint idx = thread_position_in_grid.x;
    uint B = du_shape[1];
    uint H = du_shape[2];
    uint row = idx / (2 * H);
    uint j = idx - row * 2 * H;
    uint q = row / B;
    uint b = row - q * B;
    float acc = 0.0f;
    if (j < H) {
        acc = (float)dt[row * H + j];
    } else {
        uint h = j - H;
        for (uint k = 0; k < 6; k++) acc += tnw[q * 6 + k] * (float)du[((uint)tn[q * 6 + k] * B + b) * H + h];
    }
    out[idx] = (T)acc;
"""
_GRAD_ZE = """
    uint idx = thread_position_in_grid.x;
    uint B = du_shape[1];
    uint H = du_shape[2];
    uint YW = y_shape[2];
    uint row = idx / H;
    uint h = idx - row * H;
    uint e = row / B;
    uint b = row - e * B;
    uint na = (uint)ends[e * 2];
    uint nc = (uint)ends[e * 2 + 1];
    float z = (float)ze[idx];
    float pa = (float)y[(na * B + b) * YW + H + h];
    float pc = (float)y[(nc * B + b) * YW + H + h];
    out[idx] = (T)(ew[e * 2] * dgelu(pc + z) * (float)du[(na * B + b) * H + h] + ew[e * 2 + 1] * dgelu(pa + z) * (float)du[(nc * B + b) * H + h]);
"""
_READ = """
    uint idx = thread_position_in_grid.x;
    uint J = wo_shape[0];
    uint H = wo_shape[1];
    uint B = cg_shape[0];
    uint K = p_shape[0];
    uint PW = p_shape[2];
    uint j = idx % J;
    uint r = idx / J;
    uint v = r % K;
    uint b = r / K;
    float acc = (float)bo[j];
    for (uint h = 0; h < H; h++)
        acc += (float)wo[j * H + h] * gelu((float)p[(v * B + b) * PW + h] + (float)bh[h] + (float)cg[b * H + h]);
    out[idx] = (T)acc;
"""
_READ_EDGE = """
    uint idx = thread_position_in_grid.x;
    uint J = wo_shape[0];
    uint H = wo_shape[1];
    uint B = cg_shape[0];
    uint K = f_shape[0];
    uint PW = p_shape[2];
    uint j = idx % J;
    uint r = idx / J;
    uint e = r % K;
    uint b = r / K;
    uint pa = ((uint)ends[e * 2] * B + b) * PW + H;
    uint pc = ((uint)ends[e * 2 + 1] * B + b) * PW + H;
    uint fo = (e * B + b) * H;
    float acc = (float)bo[j];
    for (uint h = 0; h < H; h++)
        acc += (float)wo[j * H + h] * gelu((float)p[pa + h] + (float)p[pc + h] + (float)f[fo + h] + (float)bh[h] + (float)cg[b * H + h]);
    out[idx] = (T)acc;
"""
_READ_BACK = """
    uint idx = thread_position_in_grid.x;
    uint J = wo_shape[0];
    uint H = wo_shape[1];
    uint B = cg_shape[0];
    uint K = p_shape[0];
    uint PW = p_shape[2];
    uint row = idx / H;
    uint h = idx - row * H;
    uint v = row / B;
    uint b = row - v * B;
    float u = (float)p[row * PW + h] + (float)bh[h] + (float)cg[b * H + h];
    float s = 0.0f;
    for (uint j = 0; j < J; j++) s += (float)wo[j * H + h] * (float)cot[(b * K + v) * J + j];
    du[idx] = (T)(dgelu(u) * s);
    act[idx] = (T)gelu(u);
"""
_READ_EDGE_BACK = """
    uint idx = thread_position_in_grid.x;
    uint J = wo_shape[0];
    uint H = wo_shape[1];
    uint B = cg_shape[0];
    uint K = f_shape[0];
    uint PW = p_shape[2];
    uint row = idx / H;
    uint h = idx - row * H;
    uint e = row / B;
    uint b = row - e * B;
    float u = (float)p[((uint)ends[e * 2] * B + b) * PW + H + h] + (float)p[((uint)ends[e * 2 + 1] * B + b) * PW + H + h]
        + (float)f[idx] + (float)bh[h] + (float)cg[b * H + h];
    float s = 0.0f;
    for (uint j = 0; j < J; j++) s += (float)wo[j * H + h] * (float)cot[(b * K + e) * J + j];
    du[idx] = (T)(dgelu(u) * s);
    act[idx] = (T)gelu(u);
"""
_GRAD_P = """
    uint idx = thread_position_in_grid.x;
    uint B = dn_shape[1];
    uint H = dn_shape[2];
    uint row = idx / (2 * H);
    uint j = idx - row * 2 * H;
    uint v = row / B;
    uint b = row - v * B;
    float acc = 0.0f;
    if (j < H) {
        acc = (float)dn[row * H + j];
    } else {
        uint h = j - H;
        for (uint k = 0; k < 3; k++)
            if (nbm[v * 3 + k] > 0.0f) acc += (float)de[((uint)nbe[v * 3 + k] * B + b) * H + h];
    }
    out[idx] = (T)acc;
"""
_LN_STATS = """
    uint row = thread_position_in_grid.x;
    uint d = w_shape[0];
    uint o = row * d;
    float m = 0.0f;
    for (uint i = 0; i < d; i++) m += X(i);
    m /= (float)d;
    float v = 0.0f;
    for (uint i = 0; i < d; i++) { float c = X(i) - m; v += c * c; }
    float r = metal::rsqrt(v / (float)d + EPS);
"""
_LN_FWD = _LN_STATS + """
    for (uint i = 0; i < d; i++) out[o + i] = (T)((X(i) - m) * r * (float)w[i] + (float)b[i]);
"""
_LN_BACK = _LN_STATS + """
    float gm = 0.0f;
    float gx = 0.0f;
    for (uint i = 0; i < d; i++) { float g = (float)cot[o + i] * (float)w[i]; gm += g; gx += g * (X(i) - m) * r; }
    gm /= (float)d;
    gx /= (float)d;
    for (uint i = 0; i < d; i++) {
        float xh = (X(i) - m) * r;
        dx[o + i] = (T)(r * ((float)cot[o + i] * (float)w[i] - gm - xh * gx));
        cx[o + i] = (T)((float)cot[o + i] * xh);
    }
"""


def _kernel(name, inputs, outputs, source, header=_HEADER):
    k = mx.fast.metal_kernel(name=name, input_names=inputs, output_names=outputs, source=source, header=header)

    def run(arrays, shapes, grid):
        dt = arrays[0].dtype
        return k(inputs=arrays, template=[("T", dt)], grid=(grid, 1, 1), threadgroup=(256, 1, 1), output_shapes=shapes,
                 output_dtypes=[dt] * len(shapes))

    return run


def available(x) -> bool:
    return ENABLED and x.dtype in (mx.float32, mx.float16) and mx.default_device() == mx.gpu


_LN: dict = {}


def layer_norm(eps: float):
    if eps not in _LN:
        head = "#define X(i) ((float)x[o + i] + (float)s[i])\n"
        fwd = _kernel("layer_norm_rows", ["x", "w", "b", "s"], ["out"], _LN_FWD.replace("EPS", f"{eps:.9g}f"), head)
        back = _kernel("layer_norm_back", ["x", "w", "s", "cot"], ["dx", "cx"], _LN_BACK.replace("EPS", f"{eps:.9g}f"), head)

        @mx.custom_function
        def forward(x, w, b, s):
            return fwd([x, w, b, s], [x.shape], x.size // x.shape[-1])[0]

        @forward.vjp
        def forward_vjp(primals, cotangent, output):
            x, w, b, s = primals
            dx, cx = back([x, w, s, cotangent], [x.shape, x.shape], x.size // x.shape[-1])
            axes = tuple(range(x.ndim - 1))
            return dx, cx.sum(axes), cotangent.sum(axes), dx.sum(axes)

        _LN[eps] = forward
    return _LN[eps]


class Fused:

    def __init__(self, tables: dict):
        f32 = lambda a: mx.array(np.ascontiguousarray(a, np.float32).reshape(-1))
        i32 = lambda a: mx.array(np.ascontiguousarray(a, np.int32).reshape(-1))
        t = tables
        deg, tdeg = t["nb_deg"][:, 0], t["nt_deg"][:, 0]
        nbn, nbe, nti = i32(t["nb_node"]), i32(t["nb_edge"]), i32(t["nt_idx"])
        nbm, ntm = f32(t["nb_mask"]), f32(t["nt_mask"])
        nbw, ntw = f32(t["nb_mask"] / t["nb_deg"]), f32(t["nt_mask"] / t["nt_deg"])
        nbr = f32(t["nb_mask"] / deg[t["nb_node"]])
        tn, tnw = i32(t["tile_nodes"]), f32(1.0 / tdeg[t["tile_nodes"]])
        ends, ew = i32(t["edge_nodes"]), f32(1.0 / deg[t["edge_nodes"]])
        node_in = ["y", "t", "ze", "gb", "bias", "nbn", "nbe", "nbw", "nti", "ntw"]
        tile_in = ["y", "t", "gb", "bias", "tn"]
        k_node = _kernel("node_update", node_in, ["out"], _NODE_PRE + "    out[idx] = (T)gelu(acc);\n")
        k_tile = _kernel("tile_update", tile_in, ["out"], _TILE_PRE + "    out[idx] = (T)gelu(acc);\n")
        k_node_b = _kernel("node_update_back", node_in + ["cot"], ["out"], _NODE_PRE + "    out[idx] = (T)((float)cot[idx] * dgelu(acc));\n")
        k_tile_b = _kernel("tile_update_back", tile_in + ["cot"], ["out"], _TILE_PRE + "    out[idx] = (T)((float)cot[idx] * dgelu(acc));\n")
        k_gy = _kernel("grad_y", ["y", "ze", "du", "dt", "nbn", "nbe", "nbr", "nti", "ntm"], ["out"], _GRAD_Y)
        k_gt = _kernel("grad_t", ["du", "dt", "tn", "tnw"], ["out"], _GRAD_T)
        k_gze = _kernel("grad_ze", ["y", "ze", "du", "ends", "ew"], ["out"], _GRAD_ZE)
        k_read = _kernel("readout", ["p", "cg", "bh", "wo", "bo"], ["out"], _READ)
        k_edge = _kernel("readout_edge", ["p", "f", "cg", "bh", "wo", "bo", "ends"], ["out"], _READ_EDGE)
        k_read_b = _kernel("readout_back", ["p", "cg", "bh", "wo", "cot"], ["du", "act"], _READ_BACK)
        k_edge_b = _kernel("readout_edge_back", ["p", "f", "cg", "bh", "wo", "cot", "ends"], ["du", "act"], _READ_EDGE_BACK)
        k_gp = _kernel("grad_p", ["dn", "de", "nbe", "nbm"], ["out"], _GRAD_P)

        @mx.custom_function
        def block(y, t, ze, gb, bn, bt):
            h = gb.shape[1]
            sn, st = (y.shape[0], y.shape[1], h), (t.shape[0], t.shape[1], h)
            return (k_node([y, t, ze, gb, bn, nbn, nbe, nbw, nti, ntw], [sn], y.size // 3)[0],
                    k_tile([y, t, gb, bt, tn], [st], t.size // 2)[0])

        @block.vjp
        def block_vjp(primals, cotangents, outputs):
            y, t, ze, gb, bn, bt = primals
            cn, ct = cotangents
            du = k_node_b([y, t, ze, gb, bn, nbn, nbe, nbw, nti, ntw, cn], [cn.shape], cn.size)[0]
            dt = k_tile_b([y, t, gb, bt, tn, ct], [ct.shape], ct.size)[0]
            gy = k_gy([y, ze, du, dt, nbn, nbe, nbr, nti, ntm], [y.shape], y.size)[0]
            gt = k_gt([du, dt, tn, tnw], [t.shape], t.size)[0]
            gze = k_gze([y, ze, du, ends, ew], [ze.shape], ze.size)[0]
            return gy, gt, gze, du.sum(0) + dt.sum(0), du.sum((0, 1)), dt.sum((0, 1))

        def out_shape(n, cg, wo):
            return (cg.shape[0], n, wo.shape[0])

        def weight_grad(cot, act):
            k, b, h = act.shape
            return cot.swapaxes(0, 1).reshape(k * b, -1).T @ act.reshape(k * b, h)

        @mx.custom_function
        def readout(p, cg, bh, wo, bo):
            shape = out_shape(p.shape[0], cg, wo)
            return k_read([p, cg, bh, wo, bo], [shape], shape[0] * shape[1] * shape[2])[0]

        @readout.vjp
        def readout_vjp(primals, cotangent, output):
            p, cg, bh, wo, bo = primals
            shape = (p.shape[0], p.shape[1], wo.shape[1])
            du, act = k_read_b([p, cg, bh, wo, cotangent], [shape, shape], p.shape[0] * p.shape[1] * wo.shape[1])
            return du, du.sum(0), du.sum((0, 1)), weight_grad(cotangent, act), cotangent.sum((0, 1))

        @mx.custom_function
        def readouts(p, f, cg, bhn, won, bon, bhe, woe, boe):
            sn, se = out_shape(p.shape[0], cg, won), out_shape(f.shape[0], cg, woe)
            return (k_read([p, cg, bhn, won, bon], [sn], sn[0] * sn[1] * sn[2])[0],
                    k_edge([p, f, cg, bhe, woe, boe, ends], [se], se[0] * se[1] * se[2])[0])

        @readouts.vjp
        def readouts_vjp(primals, cotangents, outputs):
            p, f, cg, bhn, won, bon, bhe, woe, boe = primals
            cn, ce = cotangents
            h = won.shape[1]
            sn = (p.shape[0], p.shape[1], h)
            dn, an = k_read_b([p, cg, bhn, won, cn], [sn, sn], sn[0] * sn[1] * h)
            de, ae = k_edge_b([p, f, cg, bhe, woe, ce, ends], [f.shape, f.shape], f.size)
            gp = k_gp([dn, de, nbe, nbm], [p.shape], p.size)[0]
            return (gp, de, dn.sum(0) + de.sum(0), dn.sum((0, 1)), weight_grad(cn, an), cn.sum((0, 1)),
                    de.sum((0, 1)), weight_grad(ce, ae), ce.sum((0, 1)))

        self.block, self.readout, self.readouts = block, readout, readouts
