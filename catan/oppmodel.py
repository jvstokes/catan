from __future__ import annotations

import numpy as np

from . import engine as E
from .search import SearchConfig, SearchPlayer

SEAT0 = E.GLOB_OFFSET + E.LAYOUT["glob"]["seat0"].start
ROLE = E.GLOB_OFFSET + E.LAYOUT["glob"]["balanced"].start


class OppModelEvaluator:

    def __init__(self, ours, theirs, role: bool = False):
        assert getattr(ours, "obs_version", 2) == 2 and getattr(theirs, "obs_version", 2) == 2, "v2 observations only"
        self.ours, self.theirs, self.role = ours, theirs, bool(role)
        self.obs_version, self.obs_dim = ours.obs_version, ours.obs_dim
        self.root_seat0: np.ndarray | bool | None = None
        self.row_search: np.ndarray | None = None
        self._buf = np.zeros((0, self.obs_dim), np.float32)
        self.rows = self.opp_rows = 0

    def bind(self, row_search: np.ndarray | None, root_seat0) -> None:
        self.row_search = row_search
        self.root_seat0 = np.asarray(root_seat0, bool) if row_search is not None else bool(root_seat0)

    def policy(self, greedy: bool = True):
        return self.ours.policy(greedy)

    def __call__(self, obs, mask, n):
        if self.root_seat0 is None or n == 0:
            return self.ours(obs, mask, n)
        seat0 = obs[:n, SEAT0] > 0.5
        root0 = self.root_seat0[self.row_search[:n]] if self.row_search is not None else self.root_seat0
        opp = np.flatnonzero(seat0 != root0)
        if self.role and len(opp):
            obs[opp, ROLE] = 0.0
        logits, value = self.ours(obs, mask, n)
        self.rows += n
        self.opp_rows += len(opp)
        if len(opp):
            if len(self._buf) < len(obs):
                self._buf = np.zeros((len(obs), self.obs_dim), np.float32)
            self._buf[: len(opp)] = obs[opp]
            if self.role:
                self._buf[: len(opp), ROLE] = 1.0
            theirs, _ = self.theirs(self._buf, None, len(opp))
            logits = np.array(logits, np.float32)
            logits[opp] = theirs[: len(opp)]
        return logits, value


class OppSearchPlayer(SearchPlayer):

    def __init__(self, evaluator: OppModelEvaluator, config: SearchConfig | None = None, max_searches: int = 256,
                 opp_puct: float = 1.0):
        assert isinstance(evaluator, OppModelEvaluator)
        super().__init__(evaluator, config, max_searches)
        self.opp_puct = float(opp_puct)
        if self.opp_puct != 1.0 and not self.pool.set_opp_puct(self.opp_puct):
            raise RuntimeError("this engine library has no search_set_opp_puct (build engine/catan.cpp again)")

    def __call__(self, env: E.VecEnv, obs: np.ndarray, mask: np.ndarray, idx: np.ndarray) -> np.ndarray:
        self.evaluator.bind(self.pool.row_search, np.asarray(env.player)[idx] == 0)
        return super().__call__(env, obs, mask, idx)

    def act(self, game: E.Game, return_result: bool = False):
        self.evaluator.bind(None, game.decision == 0)
        if self._single is None and self.opp_puct != 1.0:
            from .search import SearchPool

            self._single = SearchPool(1, self.config)
            self._single.set_opp_puct(self.opp_puct)
        return super().act(game, return_result)
