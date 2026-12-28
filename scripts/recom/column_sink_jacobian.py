"""The one-step sinking-only Jacobian of one column of a column dump (scripts/recom/core2_column_dump.py), step by step,
on the CPU (plan 20261105, 2026-12-28): ``d (x + ver_sinking_recom(x)) / d x`` of a detritus tracer with the sinking speed
held fixed, over a block of levels, and its eigenvalues. No mesh and no GPU: the column is given unit areas, the speed is
rebuilt from the dumped T, S and detritus (viscosity scaling; density scaling ``rho`` from the particle density with SA =
SP * 35.16504 / 35 and p = 1.012 |z|, or ``sd1`` = 1, the fork's whole-mesh reset, which a column cannot tell), no CFL cap
(the fork). The switches of ``sinking.ver_sinking_recom`` are read from the environment as in a run
(``FESOM_RECOM_SINK_GRAD=upwind``).

    python scripts/recom/column_sink_jacobian.py DUMP.npz NODE DAY0 DAY1 DetZ2N,DetZ2Si K0:K1 sd1|rho
"""
import sys, os, numpy as np
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import fesom_jax, jax, jax.numpy as jnp
from fesom_jax.recom import sinking as S, params as P, layout as L
np.set_printoptions(linewidth=250, precision=3, suppress=True)
dump, node, d0, d1, names, blk, mode = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), sys.argv[5].split(','), sys.argv[6], sys.argv[7]
k0, k1 = (int(x) for x in blk.split(':'))
sw, par = P.load_namelist('scripts/recom/fortran/namelists_albedo_fesom28_core2_sl1/namelist.recom'); lay = L.layout_of(sw)
d = np.load(dump, allow_pickle=True); tr = list(d['tracers']); day = d['day']; Z = d['Z']; nl1 = len(Z)
c = list(d['nodes']).index(node); nlev = int(d['nlev'][c]) - 1; dt = 86400.0 / round(1 / (day[1] - day[0]))
one = jnp.ones((1, nl1 + 1))
def run(tid, x, w, h):
    zbar = -jnp.concatenate([jnp.zeros(1), jnp.cumsum(h)])[None]
    g = S.SinkingGeometry(hnode=h[None], hnode_new=h[None], zbar=zbar, z=jnp.asarray(Z[None]), area=one, areasvol=one, seafloor=jnp.zeros((1, nl1)),
                          nlev=jnp.asarray([nlev], jnp.int32), lat_deg=jnp.zeros(1), saar=None)
    f = lambda v: (v + S.ver_sinking_recom(tid, v[None], w[None], g, dt, par, lay)[0])
    return jax.jacfwd(f)(x)
steps = np.where((day >= d0) & (day <= d1))[0]
for name in names:
    tid = [i for i in (list(lay.det_ids) + list(lay.det2_ids)) if lay.names[lay.slot(i)] == name][0]
    cls2 = tid in lay.det2_ids
    ids = [lay.names[lay.slot(i)] for i in (S.DET2_CNSICAL if cls2 else S.DET1_CNSICAL)]
    J = jax.jit(lambda x, w, h: run(tid, x, w, h))
    res = []
    for s in steps:
        b = d['bgc'][s, c, :nl1]; T = d['T'][s, c, :nl1]; Sa = d['S'][s, c, :nl1]; h = np.where(np.arange(nl1) < nlev, d['hnode'][s, c, :nl1], 1.0)
        visc = np.asarray(S.get_seawater_viscosity(jnp.asarray(T[None]), jnp.asarray(Sa[None]), jnp.asarray([nlev])))[0]
        sv = np.where(visc != 0, float(par.visc_ref_water) / np.where(visc != 0, visc, 1), 1.0)
        if mode == 'sd1': sd = np.ones(nl1)
        else:
            comp = [np.maximum(1e-14, b[:, tr.index(n)]) for n in ids]; aux = sum(comp)
            rho_p = (float(par.rho_POC) * comp[0] + float(par.rho_PON) * comp[1] + float(par.rho_opal) * comp[2] + float(par.rho_CaCO3) * comp[3]) / aux
            rho_sw = np.asarray(S.gsw_rho(jnp.asarray(Sa * 35.16504 / 35.0), jnp.asarray(T), jnp.asarray(np.abs(Z) * 1.012)))
            sd = (rho_p - rho_sw) / 203.0
        wl = float(par.w_ref2 if cls2 else par.w_ref1) * sd * sv; wl = np.concatenate([wl, wl[-1:]])
        dsc = float(par.depth_scaling2 if cls2 else par.depth_scaling1)
        if dsc > 0: wl = wl + dsc * np.abs(np.concatenate([[0.0], np.cumsum(h)]))
        wl = np.where(np.abs(wl) > float(par.max_sinking_velocity), float(par.max_sinking_velocity), wl)
        Jm = np.asarray(J(jnp.asarray(b[:, tr.index(name)]), jnp.asarray(-wl / 86400.0), jnp.asarray(h)))[k0:k1 + 1, k0:k1 + 1]
        ev, vec = np.linalg.eig(Jm); o = np.argmax(abs(ev)); res.append((day[s], ev[o], k0 + int(np.argmax(abs(vec[:, o]))), ev.real.min(), wl[k0:k1 + 1].mean(), abs(Jm).sum(1).max()))
    r = np.array([(a, abs(b_), k, m, w_, n) for a, b_, k, m, w_, n in res])
    print(f'{name} node {node} block L{k0}..L{k1} mode {mode} days {d0}-{d1} ({len(steps)} steps): mean w {r[:,4].mean():.1f} m/d; max|eig| median {np.median(r[:,1]):.3f} max {r[:,1].max():.3f}; steps with |eig|>1: {(r[:,1]>1.0).sum()}, >1.3: {(r[:,1]>1.3).sum()}; most negative eig min {r[:,3].min():.3f} median {np.median(r[:,3]):.3f}; max row sum {r[:,5].max():.2f}')
    big = r[r[:, 1] > 1.0]
    if len(big):
        lv, cnt = np.unique(big[:, 2].astype(int), return_counts=True); print('    levels of the leading vector:', dict(zip(lv.tolist(), cnt.tolist())), ' per day count:', {int(k): int(((big[:,0]>=k)&(big[:,0]<k+1)).sum()) for k in range(int(d0), int(np.ceil(d1)))})
