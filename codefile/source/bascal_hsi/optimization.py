from typing import Callable, Dict, List, Tuple
import numpy as np


class MultiFidelityBayesianOptimizer:
    '''MFBO using successive fidelity promotions and surrogate-guided sampling.'''

    def __init__(self, search_space: Dict[str, Tuple[float, float]], fidelities: List[int], seed: int = 42):
        self.search_space = search_space
        self.fidelities = sorted(fidelities)
        self.rng = np.random.default_rng(seed)
        self.history: List[Dict[str, object]] = []

    def sample_candidates(self, n_candidates: int) -> List[Dict[str, float]]:
        candidates = []
        for _ in range(n_candidates):
            cfg = {}
            for k, (low, high) in self.search_space.items():
                if k == "lr":
                    cfg[k] = float(10 ** self.rng.uniform(np.log10(low), np.log10(high)))
                else:
                    cfg[k] = float(self.rng.uniform(low, high))
            candidates.append(cfg)
        return candidates

    def optimize(self, eval_fn: Callable[[Dict[str, float], int], float], n_initial: int = 6) -> Tuple[Dict[str, float], float]:
        candidates = self.sample_candidates(n_initial)
        scored = []
        for fidelity in self.fidelities:
            scored = []
            for cand in candidates:
                score = float(eval_fn(cand, fidelity))
                record = {"fidelity": fidelity, "score": score, **cand}
                self.history.append(record)
                scored.append((score, cand))
            scored.sort(key=lambda x: x[0], reverse=True)
            keep = max(1, len(scored) // 2)
            candidates = [c for _, c in scored[:keep]]

        best_score, best_cfg = scored[0]
        return best_cfg, best_score
