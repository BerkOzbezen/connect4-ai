// Pure win-probability computation for the "kazanma tahmini" indicator
// (M8.5 fix). This is a numerically-identical mirror of
// demo/win_estimate.py's compute_win_pct()/lock_result_pct() -- there is
// no shared runtime between Python (the repro script / pytest) and the
// browser, so the two copies are kept in sync by hand. If you change the
// formula here, change it there too.
//
// Background: the indicator used to show the agent's RAW network value
// (AZAgent.analyze()'s `value` field), the value-head output BEFORE any
// MCTS search corrects it. Outside the network's training distribution
// (e.g. against a near-optimal opponent) this can be badly wrong even
// while the position is a proven loss -- see reports/case_zugzwang.md for
// a concrete example (raw value +0.83 on a position the solver confirms
// is a forced loss on every legal move). The fix shows the SEARCH result
// (visit-weighted root Q) as the primary percentage, with the raw value
// demoted to a small secondary "Sezgi" (intuition) line.

/** analysis: the `analysis` object from /api/agent_move. selectedMove: the
 * move that was actually played (needed for the "search"/TD-minimax
 * branch, which has no separate per-column search value beyond q).
 * Returns {primaryPct, secondaryPct} or null if there's nothing to show. */
export function computeWinPct(analysis, selectedMove) {
  if (!analysis) return null;

  if (analysis.kind === "az_mcts") {
    const { visits, q, value } = analysis;
    let totalN = 0;
    let weighted = 0;
    for (let c = 0; c < visits.length; c++) {
      if (q[c] === null || q[c] === undefined || !visits[c]) continue;
      totalN += visits[c];
      weighted += q[c] * visits[c];
    }
    if (totalN === 0) return null;
    const searchValue = weighted / totalN;
    return {
      primaryPct: toPct(searchValue),
      secondaryPct: value !== null && value !== undefined ? toPct(value) : null,
    };
  }

  if (analysis.kind === "az_raw") {
    // sims=0: no tree, no search result -- the raw network value is the
    // only number available, shown as the primary (not secondary) figure.
    if (analysis.value === null || analysis.value === undefined) return null;
    return { primaryPct: toPct(analysis.value), secondaryPct: null };
  }

  if (analysis.kind === "search") {
    // TD (own fixed-depth negamax) / minimax: q is already a searched
    // evaluation -- use the SELECTED move's own q directly.
    if (selectedMove === null || selectedMove === undefined) return null;
    const q = analysis.q[selectedMove];
    if (q === null || q === undefined) return null;
    return { primaryPct: toPct(q), secondaryPct: null };
  }

  return null; // "none" (random/heuristic) or unrecognized
}

/** The indicator's value once the game is over: winner=100, loser=0,
 * draw=50, from the analyzed player's own perspective. result: "draw" |
 * "p1" | "p2" (demo/server.py's `_result_str` shape). */
export function lockResultPct(result, analyzedIsP1) {
  if (result === "draw") return 50;
  const winnerIsAnalyzed = (result === "p1") === analyzedIsP1;
  return winnerIsAnalyzed ? 100 : 0;
}

function toPct(v) {
  const clamped = Math.max(-1, Math.min(1, v));
  return Math.round(((clamped + 1) / 2) * 100);
}
