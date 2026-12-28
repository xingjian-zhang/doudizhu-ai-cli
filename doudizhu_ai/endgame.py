"""Python ctypes wrapper for the C++17 Exact Dou Dizhu Endgame Alpha-Beta Solver.

Thread-safe and GIL-releasing (`ctypes.CDLL`), suitable for concurrent multi-core
determinization solving via `ThreadPoolExecutor`.
Auto-loads `libendgame.dylib` on macOS and `libendgame.so` on Linux.
"""

from __future__ import annotations

import ctypes
import logging
import os
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

logger = logging.getLogger("doudizhu_ai.endgame")

POS_TO_INT: dict[str, int] = {
    "landlord": 0,
    "landlord_down": 1,
    "landlord_up": 2,
}

_LIB_LOCK = threading.Lock()
_LIB: ctypes.CDLL | None = None


@dataclass
class EndgameActionScore:
    action: list[int]
    landlord_score: float
    solved: bool


@dataclass
class EndgameResult:
    solved: bool
    best_action: list[int]
    landlord_score: float
    action_scores: list[EndgameActionScore] = field(default_factory=list)
    nodes_searched: int = 0
    elapsed_ms: float = 0.0


def _candidate_lib_paths() -> list[Path]:
    paths: list[Path] = []
    env_override = os.environ.get("DOUDIZHU_ENDGAME_LIB")
    if env_override:
        paths.append(Path(env_override))

    pkg_dir = Path(__file__).resolve().parent
    repo_root = pkg_dir.parent
    cpp_dir = repo_root / "cpp"

    if sys.platform == "darwin":
        names = ("libendgame.dylib", "libendgame.so")
    else:
        names = ("libendgame.so", "libendgame.dylib")

    for base in (cpp_dir, pkg_dir, repo_root):
        for name in names:
            paths.append(base / name)
    return paths


def _load_library() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB

    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB

        tried: list[str] = []
        lib: ctypes.CDLL | None = None
        last_err: OSError | None = None
        for path in _candidate_lib_paths():
            tried.append(str(path))
            if path.is_file():
                try:
                    lib = ctypes.CDLL(str(path))
                    break
                except OSError as exc:
                    last_err = exc

        if lib is None:
            msg = (
                "Could not load C++ endgame solver shared library "
                f"(tried: {', '.join(tried)}). Run `make` in `cpp/` to build it."
            )
            if last_err is not None:
                raise OSError(msg) from last_err
            raise OSError(msg)

        # Configure C ABI signatures once
        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        c_i64_p = ctypes.POINTER(ctypes.c_int64)
        c_i8_p = ctypes.POINTER(ctypes.c_int8)
        c_u64_p = ctypes.POINTER(ctypes.c_uint64)
        c_dbl_p = ctypes.POINTER(ctypes.c_double)

        lib.generate_legal_moves_c.argtypes = [
            c_i32_p, ctypes.c_int32,  # hand_cards, hand_len
            c_i32_p, ctypes.c_int32,  # last_move_cards, last_move_len
            c_i32_p, ctypes.c_int32,  # out_cards, out_cards_cap
            c_i32_p, ctypes.c_int32,  # out_offsets, out_moves_cap
        ]
        lib.generate_legal_moves_c.restype = ctypes.c_int32

        # Absent from libraries built before it was added.
        if hasattr(lib, "generate_legal_moves_batch_c"):
            lib.generate_legal_moves_batch_c.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,  # hands, lasts, n_games
                ctypes.c_void_p, ctypes.c_int32,  # out, out_cap (rows)
                ctypes.c_void_p,                  # offsets
            ]
            lib.generate_legal_moves_batch_c.restype = ctypes.c_int32

        if hasattr(lib, "solve_endgame_value_batch_c"):
            lib.solve_endgame_value_batch_c.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,  # hands, lasts, last_seats
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,  # bombs, lmoves, pmoves
                ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,     # current_pos, n_games, max_mult
                ctypes.c_int64, ctypes.c_int32,                     # max_nodes, time_limit_ms
                ctypes.c_void_p, ctypes.c_void_p,                   # out_scores, out_solved
            ]
            lib.solve_endgame_value_batch_c.restype = ctypes.c_int32

        if hasattr(lib, "encode_student_state_c"):
            lib.encode_student_state_c.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p,
            ]
            lib.encode_student_state_c.restype = None

        if hasattr(lib, "encode_student_actions_c"):
            lib.encode_student_actions_c.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int32, ctypes.c_void_p,
            ]
            lib.encode_student_actions_c.restype = None

        lib.solve_endgame.argtypes = [
            c_i32_p, ctypes.c_int32,  # hand0, len0
            c_i32_p, ctypes.c_int32,  # hand1, len1
            c_i32_p, ctypes.c_int32,  # hand2, len2
            ctypes.c_int32,           # current_pos
            c_i32_p, ctypes.c_int32,  # last_move_cards, last_move_len
            ctypes.c_int32,           # last_move_pos
            ctypes.c_int32,           # bomb_count
            ctypes.c_int32,           # landlord_moves
            ctypes.c_int32,           # peasant_moves
            ctypes.c_int32,           # base_score
            ctypes.c_int32,           # max_multiplier
            ctypes.c_int32,           # score_mode
            c_i32_p, c_i32_p, ctypes.c_int32,  # cand_cards, cand_offsets, num_cands
            ctypes.c_int64,           # max_nodes
            ctypes.c_int32,           # time_limit_ms
            c_i32_p, c_i32_p,         # out_best_cards, out_best_len
            c_i64_p,                  # out_best_score
            c_i32_p,                  # out_num_actions
            c_i32_p, ctypes.c_int32,  # out_act_cards, act_cards_cap
            c_i32_p,                  # out_act_offsets
            c_i64_p,                  # out_act_scores
            c_i8_p,                   # out_act_solved
            ctypes.c_int32,           # act_cap
            c_u64_p,                  # out_nodes_searched
            c_dbl_p,                  # out_elapsed_ms
        ]
        lib.solve_endgame.restype = ctypes.c_int32

        _LIB = lib
        return _LIB


def _to_i32_array(cards: Iterable[int]) -> tuple[ctypes.Array | None, int]:
    lst = [int(c) for c in cards]
    n = len(lst)
    if n == 0:
        return None, 0
    return (ctypes.c_int32 * n)(*lst), n


def is_endgame_eligible(
    cards_left: dict[str, int],
    max_total_cards: int = 22,
    max_min_hand: int = 5,
) -> bool:
    """Return True when the remaining card counts are small enough for exact endgame search.

    Eligible when total remaining cards <= `max_total_cards`, OR when the smallest hand
    has <= `max_min_hand` cards and total remaining cards <= 28.
    """
    if not cards_left:
        return False
    counts = [int(v) for v in cards_left.values()]
    total = sum(counts)
    min_hand = min(counts)
    return total <= max_total_cards or (min_hand <= max_min_hand and total <= 28)


def generate_legal_moves_cpp(
    hand: list[int],
    last_move: list[int] | None = None,
) -> list[list[int]]:
    """Generate all unique legal moves (sorted DouZero int codes) using the C++ engine."""
    lib = _load_library()
    h_arr, h_len = _to_i32_array(hand)
    l_arr, l_len = _to_i32_array(last_move or [])

    moves_cap = 2048
    cards_cap = 16384
    while True:
        out_cards = (ctypes.c_int32 * cards_cap)()
        out_offsets = (ctypes.c_int32 * (moves_cap + 1))()
        rc = lib.generate_legal_moves_c(
            h_arr, h_len,
            l_arr, l_len,
            out_cards, cards_cap,
            out_offsets, moves_cap,
        )
        if rc == -2:
            moves_cap *= 2
            cards_cap *= 2
            if moves_cap > 1_048_576:
                raise RuntimeError("Exceeded maximum legal move buffer capacity")
            continue
        if rc < 0:
            raise ValueError(
                f"Invalid input to generate_legal_moves_c (rc={rc}, hand={hand}, last_move={last_move})"
            )
        moves: list[list[int]] = []
        for i in range(rc):
            s = out_offsets[i]
            e = out_offsets[i + 1]
            moves.append([out_cards[j] for j in range(s, e)])
        return moves


_BATCH_WARNED = False


_RANK_LIMITS = np.array([4] * 13 + [1, 1], dtype=np.uint8)


def _checked_batch(name, values, shape, low, high, dtype) -> np.ndarray:
    """Validate before narrowing. The native ABI only receives a pointer and row count."""
    arr = np.asarray(values)
    if arr.shape != shape or arr.dtype.kind not in "iu":
        raise ValueError(f"{name} must be an integer array of shape {shape}")
    if (arr < low).any() or (arr > high).any():
        raise ValueError(f"{name} out of range")
    return np.ascontiguousarray(arr, dtype=dtype)


def generate_legal_moves_batch(
    hands: np.ndarray, lasts: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """Legal moves for many games, as rank counts.

    `hands` and `lasts` are (G, 15) counts; an all-zero `lasts` row means leading freely.
    Returns `(moves, offsets)` where game g owns `moves[offsets[g]:offsets[g + 1]]`, or None
    when the C++ library is missing or too old, so the caller can use the Python generator.
    """
    shape = (len(hands), 15)
    hands_u8 = _checked_batch("hands", hands, shape, 0, _RANK_LIMITS, np.uint8)
    lasts_u8 = _checked_batch("lasts", lasts, shape, 0, _RANK_LIMITS, np.uint8)
    return _legal_moves_u8(hands_u8, lasts_u8)


def _legal_moves_u8(hands_u8: np.ndarray, lasts_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """C++ checks rank limits while traversing the already packed rollout counts."""
    global _BATCH_WARNED
    for counts in (hands_u8, lasts_u8):
        if counts.shape != (len(hands_u8), 15) or counts.dtype != np.uint8 or not counts.flags.c_contiguous:
            raise ValueError("Expected packed uint8 rank counts with matching row counts")
    try:
        fn = _load_library().generate_legal_moves_batch_c
    except (OSError, AttributeError):
        if not _BATCH_WARNED:
            _BATCH_WARNED = True
            logger.warning(
                "C++ batch move generator unavailable; using Python. Run `make -C cpp` to build it."
            )
        return None
    offsets = np.empty(len(hands_u8) + 1, dtype=np.int32)
    cap = 64 * len(hands_u8) + 1024
    while True:
        out = np.empty((cap, 15), dtype=np.uint8)
        n = fn(hands_u8.ctypes.data, lasts_u8.ctypes.data, len(hands_u8),
               out.ctypes.data, cap, offsets.ctypes.data)
        if n == -2:
            cap *= 4
            continue
        if n < 0:
            raise ValueError(f"Invalid input to generate_legal_moves_batch_c (rc={n})")
        return out[:n].astype(np.int16), offsets


def solve_endgame_value_batch(
    hands: np.ndarray,
    lasts: np.ndarray,
    last_seats: np.ndarray,
    bombs: np.ndarray,
    landlord_moves: np.ndarray,
    peasant_moves: np.ndarray,
    current_pos: int,
    max_multiplier: int = 0,
    max_nodes: int = 30_000,
    time_limit_ms: int = 5,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Zero-copy batched exact endgame minimax values for rollout leaf termination.

    Accepts `(G, 3, 15)` hand counts and `(G, 15)` last-move counts directly from `_Games`.
    Returns `(scores_i64, solved_bool)` or None if the compiled C++ library lacks the symbol.
    """
    n = len(hands)
    if current_pos not in (0, 1, 2):
        raise ValueError("Invalid current_pos")
    hands_u8 = _checked_batch("hands", hands, (n, 3, 15), 0, _RANK_LIMITS, np.uint8)
    lasts_u8 = _checked_batch("lasts", lasts, (n, 15), 0, _RANK_LIMITS, np.uint8)
    lseats_i32 = _checked_batch("last_seats", last_seats, (n,), -1, 2, np.int32)
    bombs_i32 = _checked_batch("bombs", bombs, (n,), 0, 14, np.int32)
    lmoves_i32 = _checked_batch("landlord_moves", landlord_moves, (n,), 0, 20, np.int32)
    pmoves_i32 = _checked_batch("peasant_moves", peasant_moves, (n,), 0, 34, np.int32)
    try:
        fn = _load_library().solve_endgame_value_batch_c
    except (OSError, AttributeError):
        return None
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=bool)
    out_scores = np.empty(n, dtype=np.int64)
    out_solved = np.empty(n, dtype=np.int8)
    rc = fn(
        hands_u8.ctypes.data,
        lasts_u8.ctypes.data,
        lseats_i32.ctypes.data,
        bombs_i32.ctypes.data,
        lmoves_i32.ctypes.data,
        pmoves_i32.ctypes.data,
        int(current_pos),
        int(n),
        int(max_multiplier),
        int(max_nodes),
        int(time_limit_ms),
        out_scores.ctypes.data,
        out_solved.ctypes.data,
    )
    if rc < 0:
        return None
    return out_scores, out_solved.astype(bool)


def encode_student_state_cpp(
    hand: np.ndarray,
    played: np.ndarray,
    last: np.ndarray,
    last_by: np.ndarray,
    seq15: np.ndarray,
    cards_left: np.ndarray,
    bombs: np.ndarray,
    bottom: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Zero-copy C++ student state encoder; returns None if symbol unavailable."""
    try:
        fn = _load_library().encode_student_state_c
    except (OSError, AttributeError):
        return None
    b = int(hand.shape[0])
    use_bot = bottom is not None
    c_tot = 70 if use_bot else 66
    g_tot = 91 if use_bot else 90
    h_c = np.ascontiguousarray(hand, dtype=np.int16)
    p_c = np.ascontiguousarray(played, dtype=np.int16)
    l_c = np.ascontiguousarray(last, dtype=np.int16)
    lb_c = np.ascontiguousarray(last_by, dtype=np.int16)
    sq_c = np.ascontiguousarray(seq15, dtype=np.int16)
    cl_c = np.ascontiguousarray(cards_left, dtype=np.int16)
    bm_c = np.ascontiguousarray(bombs, dtype=np.int16)
    bot_c = np.ascontiguousarray(bottom, dtype=np.int16) if use_bot else None
    out_r = np.empty((b, 15, c_tot), dtype=np.float32)
    out_g = np.empty((b, g_tot), dtype=np.float32)
    fn(
        h_c.ctypes.data, p_c.ctypes.data, l_c.ctypes.data, lb_c.ctypes.data,
        sq_c.ctypes.data, cl_c.ctypes.data, bm_c.ctypes.data,
        bot_c.ctypes.data if bot_c is not None else 0,
        b, out_r.ctypes.data, out_g.ctypes.data,
    )
    return out_r, out_g


def encode_student_actions_cpp(
    hands_q: np.ndarray,
    moves: np.ndarray,
    owner: np.ndarray,
) -> np.ndarray | None:
    """Zero-copy C++ student action encoder indexing `hands_q[owner]`; returns None if unavailable."""
    try:
        fn = _load_library().encode_student_actions_c
    except (OSError, AttributeError):
        return None
    m = int(moves.shape[0])
    hq_c = np.ascontiguousarray(hands_q, dtype=np.int16)
    mv_c = np.ascontiguousarray(moves, dtype=np.int16)
    ow_c = np.ascontiguousarray(owner, dtype=np.int64)
    out_a = np.empty((m, 117), dtype=np.float32)
    fn(hq_c.ctypes.data, mv_c.ctypes.data, ow_c.ctypes.data, m, out_a.ctypes.data)
    return out_a


def solve_perfect_endgame(
    hands: dict[str, list[int]],
    current_pos: str,
    last_move: list[int],
    last_move_pos: str | None,
    bomb_count: int = 0,
    landlord_moves: int = 1,
    peasant_moves: int = 1,
    base_score: int = 1,
    max_multiplier: int | None = 0,
    candidate_actions: list[list[int]] | None = None,
    max_nodes: int = 2_000_000,
    time_limit_ms: int = 500,
    score_mode: int = 1,
) -> EndgameResult:
    """Solve a perfect-information Dou Dizhu endgame using the C++17 alpha-beta solver.

    Args:
        hands: Mapping `{"landlord": [...], "landlord_down": [...], "landlord_up": [...]}`
            of DouZero int card codes (`3..14, 17, 20, 30`).
        current_pos: Acting player position (`"landlord"`, `"landlord_down"`, or `"landlord_up"`).
        last_move: Last non-pass move to beat, or `[]` if leading freely.
        last_move_pos: Position that played `last_move`, or `None` if leading freely.
        bomb_count: Number of bombs/rockets already played prior to this state.
        landlord_moves: Non-pass moves already played by Landlord (for Anti-Spring).
        peasant_moves: Non-pass moves already played by Peasants combined (for Spring).
        base_score: Base stake unit (positive integer).
        max_multiplier: Optional cap on `(2 ** bomb_count) * spring_mult` (`0` or `None` = uncapped).
        candidate_actions: Optional list of root actions to restrict evaluation to; when provided,
            the solver computes exact `landlord_score` for every candidate action.
        max_nodes: Hard alpha-beta node limit.
        time_limit_ms: Hard wall-clock time limit in milliseconds (`<= 0` disables wall limit).
        score_mode: `1` for Classic ADP score (`+/- base_score * 2^bombs * spring`),
            `0` for WP-only (`+/- 1`).

    Returns:
        `EndgameResult` with exact (or best-found on timeout) action, Landlord minimax score,
        per-action scores, node count, and elapsed milliseconds.
    """
    if current_pos not in POS_TO_INT:
        raise ValueError(f"Unknown current_pos: {current_pos!r}")
    if last_move_pos is not None and last_move_pos not in POS_TO_INT:
        raise ValueError(f"Unknown last_move_pos: {last_move_pos!r}")

    lib = _load_library()

    h0_arr, h0_len = _to_i32_array(hands["landlord"])
    h1_arr, h1_len = _to_i32_array(hands["landlord_down"])
    h2_arr, h2_len = _to_i32_array(hands["landlord_up"])
    lm_arr, lm_len = _to_i32_array(last_move or [])
    lpos_int = POS_TO_INT[last_move_pos] if (last_move_pos is not None and lm_len > 0) else -1

    # Pack optional candidate actions
    if candidate_actions is not None and len(candidate_actions) > 0:
        flat_cands: list[int] = []
        offsets: list[int] = [0]
        for act in candidate_actions:
            flat_cands.extend(int(c) for c in act)
            offsets.append(len(flat_cands))
        num_cands = len(candidate_actions)
        cand_cards_arr = (ctypes.c_int32 * len(flat_cands))(*flat_cands) if flat_cands else None
        cand_offsets_arr = (ctypes.c_int32 * len(offsets))(*offsets)
        act_cap = max(num_cands, 64)
    else:
        num_cands = 0
        cand_cards_arr = None
        cand_offsets_arr = None
        act_cap = 2048

    act_cards_cap = act_cap * 20
    out_best_cards = (ctypes.c_int32 * 24)()
    out_best_len = ctypes.c_int32(0)
    out_best_score = ctypes.c_int64(0)
    out_num_actions = ctypes.c_int32(0)
    out_act_cards = (ctypes.c_int32 * act_cards_cap)()
    out_act_offsets = (ctypes.c_int32 * (act_cap + 1))()
    out_act_scores = (ctypes.c_int64 * act_cap)()
    out_act_solved = (ctypes.c_int8 * act_cap)()
    out_nodes = ctypes.c_uint64(0)
    out_elapsed_ms = ctypes.c_double(0.0)

    rc = lib.solve_endgame(
        h0_arr, h0_len,
        h1_arr, h1_len,
        h2_arr, h2_len,
        POS_TO_INT[current_pos],
        lm_arr, lm_len,
        lpos_int,
        int(bomb_count),
        int(landlord_moves),
        int(peasant_moves),
        int(base_score),
        int(max_multiplier or 0),
        int(score_mode),
        cand_cards_arr,
        cand_offsets_arr,
        int(num_cands),
        int(max_nodes),
        int(time_limit_ms),
        out_best_cards,
        ctypes.byref(out_best_len),
        ctypes.byref(out_best_score),
        ctypes.byref(out_num_actions),
        out_act_cards,
        act_cards_cap,
        out_act_offsets,
        out_act_scores,
        out_act_solved,
        act_cap,
        ctypes.byref(out_nodes),
        ctypes.byref(out_elapsed_ms),
    )

    if rc < 0:
        raise ValueError(f"solve_endgame returned error code {rc}")

    best_action = [out_best_cards[i] for i in range(out_best_len.value)]
    action_scores: list[EndgameActionScore] = []
    for i in range(out_num_actions.value):
        s = out_act_offsets[i]
        e = out_act_offsets[i + 1]
        cards = [out_act_cards[j] for j in range(s, e)]
        action_scores.append(
            EndgameActionScore(
                action=cards,
                landlord_score=float(out_act_scores[i]),
                solved=bool(out_act_solved[i]),
            )
        )

    return EndgameResult(
        solved=(rc == 1),
        best_action=best_action,
        landlord_score=float(out_best_score.value),
        action_scores=action_scores,
        nodes_searched=int(out_nodes.value),
        elapsed_ms=float(out_elapsed_ms.value),
    )
