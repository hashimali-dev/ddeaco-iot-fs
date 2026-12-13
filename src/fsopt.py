"""Binary wrapper feature selection: Hybrid DDE-ACO and baselines.
All optimisers share one Problem (fitness with cache) and one evaluation budget."""
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score

TREE = dict(max_depth=12, min_samples_leaf=2)


class Problem:
    def __init__(self, Xtr, ytr, Xva, yva, mi, alpha=0.95, beta=0.04, gamma=0.01,
                 budget=800, seed=0, max_nodes=None):
        self.Xtr, self.ytr, self.Xva, self.yva = Xtr, ytr, Xva, yva
        self.D = Xtr.shape[1]
        self.mi = mi
        self.a, self.b, self.g = alpha, beta, gamma
        self.budget, self.seed = budget, seed
        self.cache, self.n_eval = {}, 0
        self.max_nodes = max_nodes or 2 ** (TREE["max_depth"] + 1) - 1
        self.trace = []           # best fitness after each evaluation
        self.best = (np.inf, None)

    def done(self):
        return self.n_eval >= self.budget

    def f(self, mask):
        mask = np.asarray(mask, dtype=bool)
        if not mask.any():
            mask = mask.copy(); mask[int(np.argmax(self.mi))] = True
        key = mask.tobytes()
        if key in self.cache:
            return self.cache[key], mask
        if self.n_eval >= self.budget:          # hard budget: no evaluation beyond it
            return np.inf, mask
        clf = DecisionTreeClassifier(random_state=self.seed, **TREE)
        clf.fit(self.Xtr[:, mask], self.ytr)
        f1 = f1_score(self.yva, clf.predict(self.Xva[:, mask]), average="macro")
        nodes = clf.tree_.node_count
        fit = (self.a * (1 - f1) + self.b * mask.sum() / self.D
               + self.g * min(1.0, nodes / self.max_nodes))
        self.cache[key] = fit
        self.n_eval += 1
        if fit < self.best[0]:
            self.best = (fit, mask.copy())
        self.trace.append(self.best[0])
        return fit, mask


def _init(rng, n, D, p=0.5):
    return rng.random((n, D)) < rng.uniform(0.2, 0.8, size=(n, 1))


def _evalpop(P, pop):
    out = np.empty(len(pop)); masks = []
    for i, x in enumerate(pop):
        out[i], m = P.f(x); masks.append(m)
    return out, np.array(masks)


# ---------------- baselines -----------------
def run_ga(P, rng, n=20, pc=0.9, pm=None):
    D = P.D; pm = pm or 1.0 / D
    pop = _init(rng, n, D); fit, pop = _evalpop(P, pop)
    while not P.done():
        kids = []
        while len(kids) < n:
            a, b = [min(rng.choice(n, 2, replace=False), key=lambda i: fit[i]) for _ in range(2)]
            c = np.where(rng.random(D) < 0.5, pop[a], pop[b]) if rng.random() < pc else pop[a].copy()
            c ^= rng.random(D) < pm
            kids.append(c)
        kf, kids = _evalpop(P, np.array(kids))
        allp = np.vstack([pop, kids]); allf = np.concatenate([fit, kf])
        idx = np.argsort(allf)[:n]; pop, fit = allp[idx], allf[idx]
    return P.best


def _sig(x):
    return 1 / (1 + np.exp(-x))


def run_pso(P, rng, n=20, w=(0.9, 0.4), c1=2.0, c2=2.0, vmax=6.0):
    D = P.D
    pop = _init(rng, n, D); fit, pop = _evalpop(P, pop)
    V = rng.uniform(-1, 1, (n, D)); pb, pbf = pop.copy(), fit.copy()
    it, T = 0, max(1, P.budget // n)
    while not P.done():
        g = pb[np.argmin(pbf)]; ww = w[0] - (w[0] - w[1]) * min(1, it / T)
        V = ww * V + c1 * rng.random((n, D)) * (pb.astype(float) - pop) + c2 * rng.random((n, D)) * (g.astype(float) - pop)
        V = np.clip(V, -vmax, vmax)
        pop = rng.random((n, D)) < _sig(V)
        fit, pop = _evalpop(P, pop)
        imp = fit < pbf; pb[imp], pbf[imp] = pop[imp], fit[imp]; it += 1
    return P.best


def run_gwo(P, rng, n=20):
    D = P.D
    pop = _init(rng, n, D); fit, pop = _evalpop(P, pop)
    it, T = 0, max(1, P.budget // n)
    while not P.done():
        order = np.argsort(fit); lead = pop[order[:3]].astype(float)
        a = 2 - 2 * min(1, it / T)
        X = pop.astype(float); new = np.zeros_like(X)
        for L in lead:
            A = 2 * a * rng.random((n, D)) - a; Cc = 2 * rng.random((n, D))
            new += L - A * np.abs(Cc * L - X)
        new /= 3
        pop = rng.random((n, D)) < _sig(10 * (new - 0.5))   # BGWO sigmoid transfer
        fit, pop = _evalpop(P, pop); it += 1
    return P.best


def run_woa(P, rng, n=20, bconst=1.0):
    D = P.D
    pop = _init(rng, n, D); fit, pop = _evalpop(P, pop)
    it, T = 0, max(1, P.budget // n)
    while not P.done():
        best = P.best[1].astype(float); a = 2 - 2 * min(1, it / T)
        X = pop.astype(float); new = np.empty_like(X)
        for i in range(n):
            A = 2 * a * rng.random(D) - a; Cc = 2 * rng.random(D)
            if rng.random() < 0.5:
                ref = best if np.all(np.abs(A) < 1) else X[rng.integers(n)]
                new[i] = ref - A * np.abs(Cc * ref - X[i])
            else:
                l = rng.uniform(-1, 1)
                new[i] = np.abs(best - X[i]) * np.exp(bconst * l) * np.cos(2 * np.pi * l) + best
        pop = rng.random((n, D)) < _sig(10 * (new - 0.5))
        fit, pop = _evalpop(P, pop); it += 1
    return P.best


def _dde_step(P, rng, pop, fit, F, CR, tau1=None, lam=0.0):
    """Binary DE (rand/1, XOR difference, binomial crossover, greedy selection).
    If tau1 is given, a fraction lam of mutated bits is re-sampled from the
    pheromone inclusion probabilities (pheromone-guided mutation)."""
    n, D = pop.shape
    trial = np.empty_like(pop)
    for i in range(n):
        r1, r2, r3 = rng.choice([j for j in range(n) if j != i], 3, replace=False)
        diff = pop[r2] ^ pop[r3]
        v = pop[r1] ^ (diff & (rng.random(D) < F[i]))
        if tau1 is not None and lam > 0:
            g = rng.random(D) < lam
            v = np.where(g, rng.random(D) < tau1, v)
        jr = rng.integers(D)
        cm = rng.random(D) < CR[i]; cm[jr] = True
        trial[i] = np.where(cm, v, pop[i])
    tf, trial = _evalpop(P, trial)
    better = tf <= fit
    pop[better], fit[better] = trial[better], tf[better]
    return pop, fit, better


def run_de(P, rng, n=20, F=0.5, CR=0.3):
    pop = _init(rng, n, P.D); fit, pop = _evalpop(P, pop)
    Fv, CRv = np.full(n, F), np.full(n, CR)
    while not P.done():
        pop, fit, _ = _dde_step(P, rng, pop, fit, Fv, CRv)
    return P.best


class Pheromone:
    """Two-state (select / skip) pheromone per feature with MI heuristic."""
    def __init__(self, mi, rho=0.2, beta=1.0, tmin=0.05, tmax=1.0):
        e = (mi - mi.min()) / (np.ptp(mi) + 1e-12)
        self.eta = np.clip(e, 0.05, 0.95)
        self.t1 = np.full(len(mi), 0.5); self.t0 = np.full(len(mi), 0.5)
        self.rho, self.beta, self.tmin, self.tmax = rho, beta, tmin, tmax

    def prob(self):
        a = self.t1 * self.eta ** self.beta
        b = self.t0 * (1 - self.eta) ** self.beta
        return a / (a + b)

    def construct(self, rng, k):
        return rng.random((k, len(self.eta))) < self.prob()

    def update(self, masks, fits):
        self.t1 *= 1 - self.rho; self.t0 *= 1 - self.rho
        for m, f in zip(masks, fits):
            q = 1.0 / (1.0 + 20 * f)            # bounded deposit (MMAS-style)
            self.t1[m] += self.rho * q; self.t0[~m] += self.rho * q
        np.clip(self.t1, self.tmin, self.tmax, out=self.t1)
        np.clip(self.t0, self.tmin, self.tmax, out=self.t0)


def run_aco(P, rng, n=20, elite=3):
    ph = Pheromone(P.mi)
    while not P.done():
        ants = ph.construct(rng, n); fit, ants = _evalpop(P, ants)
        idx = np.argsort(fit)[:elite]
        bm, bf = P.best[1], P.best[0]
        ph.update(list(ants[idx]) + [bm], list(fit[idx]) + [bf])
    return P.best


# ------------- proposed hybrid DDE-ACO -------------
def run_hybrid(P, rng, n_de=12, n_ant=8, elite=3, lam=0.15, exchange=True):
    """Hybrid DDE-ACO with bidirectional exchange:
    (1) DDE elites and the global best deposit pheromone;
    (2) the best ants replace the worst DDE individuals when better;
    (3) pheromone-guided mutation inside DDE (rate lam);
    (4) jDE-style self-adaptive F and CR per individual.
    exchange=False runs both halves side by side with no exchange (ablation)."""
    D = P.D
    ph = Pheromone(P.mi)
    pop = _init(rng, n_de, D); fit, pop = _evalpop(P, pop)
    F = rng.uniform(0.3, 0.9, n_de); CR = rng.uniform(0.1, 0.5, n_de)
    ph_iso = Pheromone(P.mi)
    while not P.done():
        # jDE adaptation
        F2 = np.where(rng.random(n_de) < 0.1, rng.uniform(0.1, 1.0, n_de), F)
        CR2 = np.where(rng.random(n_de) < 0.1, rng.uniform(0.0, 1.0, n_de), CR)
        tau = ph.prob() if exchange else None
        pop, fit, better = _dde_step(P, rng, pop, fit, F2, CR2, tau1=tau, lam=lam if exchange else 0.0)
        F[better], CR[better] = F2[better], CR2[better]
        if P.done():
            break
        colony = ph if exchange else ph_iso
        ants = colony.construct(rng, n_ant); af, ants = _evalpop(P, ants)
        if exchange:
            o = np.argsort(fit)[:elite]; ao = np.argsort(af)[:elite]
            ph.update(list(pop[o]) + list(ants[ao]) + [P.best[1]],
                      list(fit[o]) + list(af[ao]) + [P.best[0]])
            worst = np.argsort(fit)[::-1]
            for j, a in enumerate(ao[:2]):
                w = worst[j]
                if af[a] < fit[w]:
                    pop[w], fit[w] = ants[a], af[a]
        else:
            ao = np.argsort(af)[:elite]
            ph_iso.update(list(ants[ao]), list(af[ao]))
    return P.best


ALGOS = {"GA": run_ga, "BPSO": run_pso, "BGWO": run_gwo, "BWOA": run_woa,
         "BDE": run_de, "ACO": run_aco, "DDE-ACO": run_hybrid,
         "DDE-ACO (no exchange)": lambda P, r: run_hybrid(P, r, exchange=False)}
