"""Write and lock the v5 sealed test manifest (2026-11-29), in one go: results/tcc_v5/manifest_test_v5.json + .sha256.
Stream records from sealed_v5.stream_list() (suites, seeds, sigma, machines, pools); test_trace arrival times extracted
from the Azure Functions invocation trace (two weeks, Jan 2021; Azure/AzurePublicDataset on GitHub), stored verbatim.

test_trace extraction rule (fixed after inspecting arrival statistics only; no method was ever run on test_trace before
sealing):
  * arrival of an invocation = end_timestamp - duration; all 119 applications merged (the platform's arrival process),
    sorted; T0 / T1 = first / last arrival.
  * one global time scale, no per-window normalisation (a window's own span is never used, so no future information of
    a stream enters its time axis): scale = (trace long-run rate) / (MMPP stationary mean rate lambda_bar of test_m16 on 16
    machines with the known-family pool) -> the long-run offered load equals RHO_BAR = 0.594 of the MMPP streams.
  * 18 windows at times uniformly spaced over the two weeks (t_k = T0 + (k + 0.5)(T1 - T0) / 18, time-uniform, not
    arrival-weighted, so busy periods are not over-sampled): the first 40 arrivals at or after t_k, shifted to start at 0,
    multiplied by the scale. Stream k = cell k // 3, stream k % 3 of test_trace.
  python results/tcc_v5/build_manifest_v5.py"""
import json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import sealed_v5 as SV, common_rsv as CR                                       # noqa: E402
C = SV.C
RAR = HERE / "trace_raw/AzureFunctionsInvocationTraceForTwoWeeksJan2021.rar"; TXT = HERE / "trace_raw/AzureFunctionsInvocationTraceForTwoWeeksJan2021.txt"

if __name__ == "__main__":
    assert not SV.MANIFEST.exists() and not SV.LOCK.exists(), "manifest already sealed - never rewritten"
    import pandas as pd
    d = pd.read_csv(TXT, usecols=["end_timestamp", "duration"]); a = np.sort((d.end_timestamp - d.duration).to_numpy(float))
    T0, T1 = float(a[0]), float(a[-1]); rate = len(a) / (T1 - T0)
    pool = [C.normalise(w) for w in SV.pool("known")]; pf = C.platform(16)
    lam_bar = C.RHO_BAR * float(pf.speed.sum()) / float(np.mean([w.work.sum() for w in pool])); scale = rate / lam_bar
    streams = SV.stream_list(); tr = [r for r in streams if r["suite"] == "test_trace"]; assert len(tr) == 18
    for k, r in enumerate(sorted(tr, key=lambda r: (r["cell"], r["d"]))):
        t = T0 + (k + 0.5) * (T1 - T0) / 18; i = int(np.searchsorted(a, t)); w = a[i:i + SV.N_WF]; assert len(w) == SV.N_WF
        r["arrivals"] = ((w - w[0]) * scale).tolist()
        g = np.diff(w); r["trace_window"] = dict(k=k, t_start_s=t, first_index=i, first_arrival_s=float(w[0]), raw_span_s=float(w[-1] - w[0]),
                                                 gap_cv=float(g.std() / g.mean()) if g.mean() > 0 else None)
    for r in streams:
        spec, pf_, noise, alpha = SV.build(r); r["fingerprint"] = SV.fingerprint(spec, noise, alpha); r["load"] = CR.load_of(spec, pf_)
    loads = {su: [r["load"] for r in streams if r["suite"] == su] for su in SV.SUITES}
    M = dict(schema="tcc-v5-sealed-test", created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), rsv_rho="ref",
             note="Read-only. Never used for selection or tuning; each evaluation verifies this file's SHA256 lock, the DAG hashes, the "
                  "stream-construction code hashes and every stream fingerprint.",
             seed_namespace="seed = 5e9 + 1e6 suite_idx + 1000 cell + stream; generators default_rng(seed), default_rng(10000 + seed), "
                            "default_rng(55000 + seed): all > 5e9, disjoint from train (< 2^30 + 1e5), dev / val / sipht_dev / v4 sealed (< 1e5)",
             suites={su: dict(suite_idx=i, machines=m, streams_per_cell=k, cells=C.N_CELLS, n_streams=k * C.N_CELLS, pool=pk, workflows_per_stream=SV.N_WF,
                              cell_sigma=[float(C.CELLS_SIGMA[c % 2]) for c in range(C.N_CELLS)],
                              load_quantiles=np.quantile(loads[su], [0, .25, .5, .75, 1]).round(4).tolist(), load_mean=float(np.mean(loads[su])))
                     for su, (i, m, k, pk) in SV.SUITES.items()},
             dags=dict(manifest="results/tcc_v5/dags/manifest_dags_v5.json", manifest_sha256=SV.sha(SV.DAGS / "manifest_dags_v5.json"),
                       generator_split_index=8, known_family_dags=48, sipht_dags=12),
             trace=dict(source="Azure Functions invocation trace, two weeks Jan 2021 (Azure/AzurePublicDataset, data/AzureFunctionsInvocationTraceForTwoWeeksJan2021.rar)",
                        rar_sha256=SV.sha(RAR), txt_sha256=SV.sha(TXT), invocations=int(len(a)), applications=119, arrival="end_timestamp - duration",
                        T0_s=T0, T1_s=T1, rate_per_s=rate, lambda_bar=lam_bar, rho_bar=C.RHO_BAR, scale=scale,
                        rule="global scale (trace long-run rate -> MMPP stationary mean rate), 18 time-uniform windows of 40 consecutive arrivals"),
             code_sha256={f: SV.sha(SV.ROOT / f) for f in SV.CODE}, streams=streams)
    SV.MANIFEST.write_text(json.dumps(M, indent=1)); h = SV.sha(SV.MANIFEST)
    SV.LOCK.write_text(f"{h}  manifest_test_v5.json\n")
    print("sealed", len(streams), "streams, sha256", h)
    for su, L in loads.items(): print(f"  {su:11s} n {len(L):2d} load q {np.quantile(L, [0, .25, .5, .75, 1]).round(2)} mean {np.mean(L):.3f}")
