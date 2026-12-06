"""Phase 2 throughput on the real models (pilot): KL reference, one KL match, proxy passes.
Results go to the same caches the Phase 2 steps use (keys from the KL grid), so nothing is wasted."""
import sys
import time
sys.path.insert(0, "scripts")
import phase2 as P  # noqa: E402

stage = "pilot"
for role in ("A", "B"):
    t = time.time()
    S = P.Session(stage, role)
    t_kl = time.time() - t
    t = time.time(); k0 = S.kl(None); t_eval = time.time() - t
    t = time.time(); m = S.match("jb@16", 16, -1, 0.05); t_match = time.time() - t
    sets = {"eval": P.eval_set(stage, role)}
    if role == "A":
        sets["layerset"] = P.layer_set(stage)
    for name, df in sets.items():
        t = time.time(); S.proxy(name, df, "add", "jb@16", 16, -1, 0.05); t_base_and_one = time.time() - t
        t = time.time(); e = S.proxy(name, df, "add", "rand:0", 16, +1, 0.05); t_one = time.time() - t
        ntok = sum(len(x) for x in df["token_ids"])
        print(f"{role} proxy on {name}: {len(df)} answers ({ntok} answer tokens): base+first {t_base_and_one:.1f}s, "
              f"next one (incl. match) {t_one:.1f}s", flush=True)
    print(f"{role}: model+KL reference {t_kl:.0f}s; one KL evaluation {t_eval:.1f}s (unsteered KL {k0:.1e}); "
          f"match jb@16 to 0.05: {t_match:.1f}s, {m['n_evals']} evals, coef {m['coef']:.2f}, converged {m['converged']}",
          flush=True)
    S.close()
