// High-speed, thread-safe, re-entrant C++17 Exact Endgame Alpha-Beta Solver
// for Classic Dou Dizhu (14 move types matching DouZero/AlphaDou exactly).
//
// Zero global mutable state: all search state, transposition tables, move
// buffers, and counters live inside a per-call `Solver` instance.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace ddz {

// ---------------------------------------------------------------------------
// Card Encoding
// ---------------------------------------------------------------------------
// External DouZero int codes:
//   3, 4, 5, 6, 7, 8, 9, 10, 11(J), 12(Q), 13(K), 14(A), 17(2), 20(BJ), 30(RJ)
// Dense internal ranks 0..14:
//   0..11 -> 3..A  (only these 12 ranks can form continuous sequences)
//   12    -> 2 (17)
//   13    -> BJ (20)
//   14    -> RJ (30)

static constexpr int NUM_RANKS = 15;
static constexpr int MAX_SEQ_RANK = 11; // A
static constexpr int RANK_TWO = 12;
static constexpr int RANK_BJ = 13;
static constexpr int RANK_RJ = 14;

static constexpr int32_t RANK_TO_CODE[NUM_RANKS] = {
    3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 17, 20, 30
};

static inline int code_to_rank(int32_t code) {
    if (code >= 3 && code <= 14) return code - 3;
    if (code == 17) return 12;
    if (code == 20) return 13;
    if (code == 30) return 14;
    return -1;
}

static inline uint64_t bit_pack(int rank, int cnt) {
    return static_cast<uint64_t>(cnt) << (3 * rank);
}

static inline int bit_get(uint64_t bits, int rank) {
    return static_cast<int>((bits >> (3 * rank)) & 7ULL);
}

// ---------------------------------------------------------------------------
// Move Types & Representation
// ---------------------------------------------------------------------------
enum MoveType : uint8_t {
    MT_PASS = 0,
    MT_SINGLE = 1,
    MT_PAIR = 2,
    MT_TRIPLE = 3,
    MT_BOMB = 4,
    MT_ROCKET = 5,
    MT_3_1 = 6,
    MT_3_2 = 7,
    MT_STRAIGHT = 8,
    MT_PAIR_CHAIN = 9,
    MT_AIRPLANE = 10,
    MT_AIRPLANE_1 = 11,
    MT_AIRPLANE_2 = 12,
    MT_4_2 = 13,
    MT_4_22 = 14,
    MT_WRONG = 15,
};

struct Move {
    uint64_t bits;   // 3 bits per rank 0..14 (total 45 bits); 0 == PASS
    uint8_t type;    // MoveType
    uint8_t rank;    // comparison rank (for MT_AIRPLANE_1: max rank with cnt==3)
    uint8_t len;     // serial length (1 for non-serial, L for serial types)
    uint8_t ncards;  // total cards in move (0..20)
};

static constexpr int8_t POS_NONE = 3;
static constexpr int NEXT_POS[3] = {1, 2, 0}; // landlord -> down -> up -> landlord
static constexpr int64_t INF_SCORE = (1LL << 60);

// ---------------------------------------------------------------------------
// Deterministic Read-Only Zobrist Tables (C++11 thread-safe static init)
// ---------------------------------------------------------------------------
struct ZobristTables {
    uint64_t hand[3][NUM_RANKS][5];
    uint64_t pos[3];
    uint64_t last_type[16];
    uint64_t last_rank[16];
    uint64_t last_len[16];
    uint64_t last_pos[4];
    uint64_t bombs[16];
    uint64_t spring[6]; // min(landlord_moves, 2)*2 + min(peasant_moves, 1)

    static uint64_t splitmix64(uint64_t& x) {
        uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    ZobristTables() {
        uint64_t seed = 0xD00D120020261226ULL;
        for (int p = 0; p < 3; ++p)
            for (int r = 0; r < NUM_RANKS; ++r)
                for (int c = 0; c < 5; ++c)
                    hand[p][r][c] = splitmix64(seed);
        for (int p = 0; p < 3; ++p) pos[p] = splitmix64(seed);
        for (int i = 0; i < 16; ++i) last_type[i] = splitmix64(seed);
        for (int i = 0; i < 16; ++i) last_rank[i] = splitmix64(seed);
        for (int i = 0; i < 16; ++i) last_len[i] = splitmix64(seed);
        for (int i = 0; i < 4; ++i) last_pos[i] = splitmix64(seed);
        for (int i = 0; i < 16; ++i) bombs[i] = splitmix64(seed);
        for (int i = 0; i < 6; ++i) spring[i] = splitmix64(seed);
    }
};

static inline const ZobristTables& zobrist() {
    static const ZobristTables tables;
    return tables;
}

// ---------------------------------------------------------------------------
// Move Type Detection (100% matching DouZero move_detector.py + selector)
// ---------------------------------------------------------------------------
struct DetectedMove {
    uint8_t type;
    uint8_t rank;
    uint8_t len;
    bool gen_valid; // true if MovesGener can actually generate this card multiset
};

static inline bool is_continuous_ranks(const uint8_t* arr, int n) {
    if (n <= 0) return false;
    if (arr[n - 1] > MAX_SEQ_RANK) return false; // 2, BJ, RJ cannot be in sequence
    for (int i = 0; i + 1 < n; ++i) {
        if (arr[i + 1] != arr[i] + 1) return false;
    }
    return true;
}

static DetectedMove detect_move_type(const uint8_t cnt[NUM_RANKS], int ncards) {
    if (ncards == 0) return {MT_PASS, 0, 0, true};

    uint8_t distinct_ranks[NUM_RANKS];
    int num_distinct = 0;
    uint8_t r1[NUM_RANKS], r2[NUM_RANKS], r3[NUM_RANKS], r4[NUM_RANKS];
    int n1 = 0, n2 = 0, n3 = 0, n4 = 0;

    for (int r = 0; r < NUM_RANKS; ++r) {
        uint8_t c = cnt[r];
        if (c == 0) continue;
        distinct_ranks[num_distinct++] = static_cast<uint8_t>(r);
        if (c == 1) r1[n1++] = static_cast<uint8_t>(r);
        else if (c == 2) r2[n2++] = static_cast<uint8_t>(r);
        else if (c == 3) r3[n3++] = static_cast<uint8_t>(r);
        else if (c == 4) r4[n4++] = static_cast<uint8_t>(r);
        else return {MT_WRONG, 0, 0, false};
    }

    if (ncards == 1) {
        return {MT_SINGLE, distinct_ranks[0], 1, true};
    }
    if (ncards == 2) {
        if (n2 == 1) return {MT_PAIR, r2[0], 1, true};
        if (cnt[RANK_BJ] == 1 && cnt[RANK_RJ] == 1) return {MT_ROCKET, RANK_BJ, 1, true};
        return {MT_WRONG, 0, 0, false};
    }
    if (ncards == 3) {
        if (n3 == 1) return {MT_TRIPLE, r3[0], 1, true};
        return {MT_WRONG, 0, 0, false};
    }
    if (ncards == 4) {
        if (n4 == 1) return {MT_BOMB, r4[0], 1, true};
        if (n3 == 1 && n1 == 1) return {MT_3_1, r3[0], 1, true};
        return {MT_WRONG, 0, 0, false};
    }
    // Straight: 5+ consecutive single cards in 3..A
    if (n1 == ncards && is_continuous_ranks(r1, n1)) {
        return {MT_STRAIGHT, r1[0], static_cast<uint8_t>(ncards), true};
    }
    if (ncards == 5) {
        if (n3 == 1 && n2 == 1) return {MT_3_2, r3[0], 1, true};
        return {MT_WRONG, 0, 0, false};
    }
    if (ncards == 6) {
        if (n4 == 1 && (n2 == 1 || n1 == 2)) {
            return {MT_4_2, r4[0], 1, true};
        }
    }
    if (ncards == 8) {
        if (n4 == 1 && n2 == 2) {
            return {MT_4_22, r4[0], 1, true};
        }
        if (n4 == 2) {
            // move_detector accepts two 4s as TYPE_14_4_22, though MovesGener never generates it
            return {MT_4_22, r4[1], 1, false};
        }
    }
    // Pair chain: 3+ consecutive pairs in 3..A
    if (num_distinct == n2 && n2 >= 3 && is_continuous_ranks(r2, n2)) {
        return {MT_PAIR_CHAIN, r2[0], static_cast<uint8_t>(n2), true};
    }
    // Pure airplane: 2+ consecutive triples in 3..A
    if (num_distinct == n3 && n3 >= 2 && is_continuous_ranks(r3, n3)) {
        return {MT_AIRPLANE, r3[0], static_cast<uint8_t>(n3), true};
    }
    // Airplane + singles (MT_AIRPLANE_1) or Airplane + pairs (MT_AIRPLANE_2)
    if (n3 >= 2 && n4 == 0) {
        if (is_continuous_ranks(r3, n3)) {
            if (n3 == n1 + 2 * n2) {
                // DouZero filter_type_11_serial_3_1 compares max rank with count == 3
                return {MT_AIRPLANE_1, r3[n3 - 1], static_cast<uint8_t>(n3), true};
            }
            if (n3 == n2 && n1 == 0) {
                return {MT_AIRPLANE_2, r3[0], static_cast<uint8_t>(n3), true};
            }
        }
    }
    // General Airplane + L singles where kickers themselves form a triple or quad
    // (e.g., 333 444 555 + JJJ, or 333 444 555 666 + 9 + JJJ, or 333 444 555 666 + JJJJ).
    if (n3 >= 2 && ncards >= 8 && (ncards % 4 == 0)) {
        int L = ncards / 4;
        if (n3 >= L) {
            int run = 0, best_run = 0;
            for (int r = 0; r <= MAX_SEQ_RANK; ++r) {
                if (cnt[r] == 3) {
                    if (++run > best_run) best_run = run;
                } else {
                    run = 0;
                }
            }
            if (best_run >= L) {
                return {MT_AIRPLANE_1, r3[n3 - 1], static_cast<uint8_t>(L), true};
            }
        }
    }
    return {MT_WRONG, 0, 0, false};
}

// ---------------------------------------------------------------------------
// Complete 14-Type DouZero-Exact Move Generator
// ---------------------------------------------------------------------------
static inline void push_unique_bits(std::vector<Move>& buf, size_t start_idx, const Move& m) {
    for (size_t i = start_idx; i < buf.size(); ++i) {
        if (buf[i].bits == m.bits) return;
    }
    buf.push_back(m);
}

static void gen_airplane1_kickers(
    std::vector<Move>& buf,
    size_t dedup_start,
    bool need_dedup,
    const uint8_t avail[NUM_RANKS],
    const uint8_t suffix_sum[NUM_RANKS + 1],
    int idx,
    int rem,
    uint64_t cur_bits,
    uint8_t base_max3,
    uint8_t len,
    bool following,
    uint8_t rival_rank,
    uint8_t ncards
) {
    if (rem == 0) {
        if (following && base_max3 <= rival_rank) return;
        Move m{cur_bits, MT_AIRPLANE_1, base_max3, len, ncards};
        if (need_dedup) push_unique_bits(buf, dedup_start, m);
        else buf.push_back(m);
        return;
    }
    if (idx >= NUM_RANKS || suffix_sum[idx] < rem) return;

    int max_take = std::min(static_cast<int>(avail[idx]), rem);
    // Prune when we can't skip without running out of remaining cards
    int min_take = std::max(0, rem - static_cast<int>(suffix_sum[idx + 1]));
    for (int take = min_take; take <= max_take; ++take) {
        uint8_t next_max3 = (take == 3 && idx > base_max3) ? static_cast<uint8_t>(idx) : base_max3;
        gen_airplane1_kickers(
            buf, dedup_start, need_dedup, avail, suffix_sum,
            idx + 1, rem - take,
            cur_bits + bit_pack(idx, take),
            next_max3, len, following, rival_rank, ncards
        );
    }
}

static void gen_airplane2_kickers(
    std::vector<Move>& buf,
    const uint8_t pair_ranks[NUM_RANKS],
    int num_pairs,
    int idx,
    int rem,
    uint64_t cur_bits,
    uint8_t start_rank,
    uint8_t len,
    uint8_t ncards
) {
    if (rem == 0) {
        buf.push_back(Move{cur_bits, MT_AIRPLANE_2, start_rank, len, ncards});
        return;
    }
    if (idx + rem > num_pairs) return;
    for (int i = idx; i <= num_pairs - rem; ++i) {
        gen_airplane2_kickers(
            buf, pair_ranks, num_pairs,
            i + 1, rem - 1,
            cur_bits + bit_pack(pair_ranks[i], 2),
            start_rank, len, ncards
        );
    }
}

static void generate_moves(
    const uint8_t hand[NUM_RANKS],
    int total_cards,
    uint8_t last_type,
    uint8_t last_rank,
    uint8_t last_len,
    std::vector<Move>& buf
) {
    const size_t base_idx = buf.size();

    if (last_type == MT_PASS) {
        // Leading freely: generate all 14 move types
        // 1. Single
        for (int r = 0; r < NUM_RANKS; ++r) {
            if (hand[r] >= 1) {
                buf.push_back(Move{bit_pack(r, 1), MT_SINGLE, static_cast<uint8_t>(r), 1, 1});
            }
        }
        // 2. Pair
        for (int r = 0; r <= RANK_TWO; ++r) {
            if (hand[r] >= 2) {
                buf.push_back(Move{bit_pack(r, 2), MT_PAIR, static_cast<uint8_t>(r), 1, 2});
            }
        }
        // 3. Triple
        for (int r = 0; r <= RANK_TWO; ++r) {
            if (hand[r] >= 3) {
                buf.push_back(Move{bit_pack(r, 3), MT_TRIPLE, static_cast<uint8_t>(r), 1, 3});
            }
        }
        // 4. Bomb
        for (int r = 0; r <= RANK_TWO; ++r) {
            if (hand[r] == 4) {
                buf.push_back(Move{bit_pack(r, 4), MT_BOMB, static_cast<uint8_t>(r), 1, 4});
            }
        }
        // 5. Rocket
        if (hand[RANK_BJ] >= 1 && hand[RANK_RJ] >= 1) {
            buf.push_back(Move{bit_pack(RANK_BJ, 1) + bit_pack(RANK_RJ, 1), MT_ROCKET, RANK_BJ, 1, 2});
        }
        // 6. Triple + 1
        if (total_cards >= 4) {
            for (int t = 0; t <= RANK_TWO; ++t) {
                if (hand[t] < 3) continue;
                uint64_t tb = bit_pack(t, 3);
                for (int k = 0; k < NUM_RANKS; ++k) {
                    if (k != t && hand[k] >= 1) {
                        buf.push_back(Move{tb + bit_pack(k, 1), MT_3_1, static_cast<uint8_t>(t), 1, 4});
                    }
                }
            }
        }
        // 7. Triple + 2
        if (total_cards >= 5) {
            for (int t = 0; t <= RANK_TWO; ++t) {
                if (hand[t] < 3) continue;
                uint64_t tb = bit_pack(t, 3);
                for (int k = 0; k <= RANK_TWO; ++k) {
                    if (k != t && hand[k] >= 2) {
                        buf.push_back(Move{tb + bit_pack(k, 2), MT_3_2, static_cast<uint8_t>(t), 1, 5});
                    }
                }
            }
        }
        // 8. Straight (len >= 5, ranks 0..11)
        if (total_cards >= 5) {
            int r = 0;
            while (r <= MAX_SEQ_RANK) {
                if (hand[r] < 1) { ++r; continue; }
                int s = r;
                while (r <= MAX_SEQ_RANK && hand[r] >= 1) ++r;
                int run_len = r - s;
                if (run_len >= 5) {
                    for (int L = 5; L <= run_len; ++L) {
                        for (int a = s; a + L <= r; ++a) {
                            uint64_t b = 0;
                            for (int k = a; k < a + L; ++k) b += bit_pack(k, 1);
                            buf.push_back(Move{b, MT_STRAIGHT, static_cast<uint8_t>(a), static_cast<uint8_t>(L), static_cast<uint8_t>(L)});
                        }
                    }
                }
            }
        }
        // 9. Pair chain (len >= 3 pairs, ranks 0..11)
        if (total_cards >= 6) {
            int r = 0;
            while (r <= MAX_SEQ_RANK) {
                if (hand[r] < 2) { ++r; continue; }
                int s = r;
                while (r <= MAX_SEQ_RANK && hand[r] >= 2) ++r;
                int run_len = r - s;
                if (run_len >= 3) {
                    for (int L = 3; L <= run_len; ++L) {
                        for (int a = s; a + L <= r; ++a) {
                            uint64_t b = 0;
                            for (int k = a; k < a + L; ++k) b += bit_pack(k, 2);
                            buf.push_back(Move{b, MT_PAIR_CHAIN, static_cast<uint8_t>(a), static_cast<uint8_t>(L), static_cast<uint8_t>(2 * L)});
                        }
                    }
                }
            }
        }
        // 10, 11, 12. Airplane (len >= 2 triples, ranks 0..11) + wings
        if (total_cards >= 6) {
            // Collect all pure airplane segments (a, L)
            struct PlaneSeg { uint8_t a; uint8_t L; uint64_t bits; };
            PlaneSeg segs[64];
            int num_segs = 0;
            int r = 0;
            while (r <= MAX_SEQ_RANK) {
                if (hand[r] < 3) { ++r; continue; }
                int s = r;
                while (r <= MAX_SEQ_RANK && hand[r] >= 3) ++r;
                int run_len = r - s;
                if (run_len >= 2) {
                    for (int L = 2; L <= run_len; ++L) {
                        for (int a = s; a + L <= r; ++a) {
                            uint64_t b = 0;
                            for (int k = a; k < a + L; ++k) b += bit_pack(k, 3);
                            buf.push_back(Move{b, MT_AIRPLANE, static_cast<uint8_t>(a), static_cast<uint8_t>(L), static_cast<uint8_t>(3 * L)});
                            segs[num_segs++] = {static_cast<uint8_t>(a), static_cast<uint8_t>(L), b};
                        }
                    }
                }
            }
            // 11. Airplane + L singles
            for (int si = 0; si < num_segs; ++si) {
                uint8_t a = segs[si].a;
                uint8_t L = segs[si].L;
                if (total_cards < 4 * L) continue;
                uint8_t avail[NUM_RANKS];
                uint8_t suffix_sum[NUM_RANKS + 1];
                suffix_sum[NUM_RANKS] = 0;
                for (int k = NUM_RANKS - 1; k >= 0; --k) {
                    avail[k] = (k >= a && k < a + L) ? 0 : hand[k];
                    suffix_sum[k] = static_cast<uint8_t>(suffix_sum[k + 1] + avail[k]);
                }
                if (suffix_sum[0] < L) continue;
                gen_airplane1_kickers(
                    buf, base_idx, /*need_dedup=*/(L >= 3),
                    avail, suffix_sum, 0, L, segs[si].bits,
                    static_cast<uint8_t>(a + L - 1), L,
                    /*following=*/false, 0, static_cast<uint8_t>(4 * L)
                );
            }
            // 12. Airplane + L pairs
            for (int si = 0; si < num_segs; ++si) {
                uint8_t a = segs[si].a;
                uint8_t L = segs[si].L;
                if (total_cards < 5 * L) continue;
                uint8_t pair_ranks[NUM_RANKS];
                int np = 0;
                for (int k = 0; k <= RANK_TWO; ++k) {
                    if ((k < a || k >= a + L) && hand[k] >= 2) {
                        pair_ranks[np++] = static_cast<uint8_t>(k);
                    }
                }
                if (np < L) continue;
                gen_airplane2_kickers(
                    buf, pair_ranks, np, 0, L, segs[si].bits,
                    a, L, static_cast<uint8_t>(5 * L)
                );
            }
        }
        // 13. 4 + 2 singles (kickers may be same rank or two distinct ranks)
        if (total_cards >= 6) {
            for (int q = 0; q <= RANK_TWO; ++q) {
                if (hand[q] != 4) continue;
                uint64_t qb = bit_pack(q, 4);
                // Pair kicker
                for (int k = 0; k <= RANK_TWO; ++k) {
                    if (k != q && hand[k] >= 2) {
                        buf.push_back(Move{qb + bit_pack(k, 2), MT_4_2, static_cast<uint8_t>(q), 1, 6});
                    }
                }
                // Two distinct single kickers
                for (int k1 = 0; k1 < NUM_RANKS; ++k1) {
                    if (k1 == q || hand[k1] < 1) continue;
                    uint64_t qb1 = qb + bit_pack(k1, 1);
                    for (int k2 = k1 + 1; k2 < NUM_RANKS; ++k2) {
                        if (k2 == q || hand[k2] < 1) continue;
                        buf.push_back(Move{qb1 + bit_pack(k2, 1), MT_4_2, static_cast<uint8_t>(q), 1, 6});
                    }
                }
            }
        }
        // 14. 4 + 2 distinct pairs
        if (total_cards >= 8) {
            for (int q = 0; q <= RANK_TWO; ++q) {
                if (hand[q] != 4) continue;
                uint64_t qb = bit_pack(q, 4);
                for (int p1 = 0; p1 <= RANK_TWO; ++p1) {
                    if (p1 == q || hand[p1] < 2) continue;
                    uint64_t qb1 = qb + bit_pack(p1, 2);
                    for (int p2 = p1 + 1; p2 <= RANK_TWO; ++p2) {
                        if (p2 == q || hand[p2] < 2) continue;
                        buf.push_back(Move{qb1 + bit_pack(p2, 2), MT_4_22, static_cast<uint8_t>(q), 1, 8});
                    }
                }
            }
        }
        return;
    }

    // Following a non-pass rival move!
    if (last_type == MT_ROCKET) {
        buf.push_back(Move{0ULL, MT_PASS, 0, 0, 0});
        return;
    }

    if (last_type == MT_BOMB) {
        for (int r = last_rank + 1; r <= RANK_TWO; ++r) {
            if (hand[r] == 4) {
                buf.push_back(Move{bit_pack(r, 4), MT_BOMB, static_cast<uint8_t>(r), 1, 4});
            }
        }
        if (hand[RANK_BJ] >= 1 && hand[RANK_RJ] >= 1) {
            buf.push_back(Move{bit_pack(RANK_BJ, 1) + bit_pack(RANK_RJ, 1), MT_ROCKET, RANK_BJ, 1, 2});
        }
        buf.push_back(Move{0ULL, MT_PASS, 0, 0, 0});
        return;
    }

    // Same-type higher-rank responses
    switch (last_type) {
        case MT_SINGLE:
            for (int r = last_rank + 1; r < NUM_RANKS; ++r) {
                if (hand[r] >= 1) {
                    buf.push_back(Move{bit_pack(r, 1), MT_SINGLE, static_cast<uint8_t>(r), 1, 1});
                }
            }
            break;

        case MT_PAIR:
            if (total_cards >= 2) {
                for (int r = last_rank + 1; r <= RANK_TWO; ++r) {
                    if (hand[r] >= 2) {
                        buf.push_back(Move{bit_pack(r, 2), MT_PAIR, static_cast<uint8_t>(r), 1, 2});
                    }
                }
            }
            break;

        case MT_TRIPLE:
            if (total_cards >= 3) {
                for (int r = last_rank + 1; r <= RANK_TWO; ++r) {
                    if (hand[r] >= 3) {
                        buf.push_back(Move{bit_pack(r, 3), MT_TRIPLE, static_cast<uint8_t>(r), 1, 3});
                    }
                }
            }
            break;

        case MT_3_1:
            if (total_cards >= 4) {
                for (int t = last_rank + 1; t <= RANK_TWO; ++t) {
                    if (hand[t] < 3) continue;
                    uint64_t tb = bit_pack(t, 3);
                    for (int k = 0; k < NUM_RANKS; ++k) {
                        if (k != t && hand[k] >= 1) {
                            buf.push_back(Move{tb + bit_pack(k, 1), MT_3_1, static_cast<uint8_t>(t), 1, 4});
                        }
                    }
                }
            }
            break;

        case MT_3_2:
            if (total_cards >= 5) {
                for (int t = last_rank + 1; t <= RANK_TWO; ++t) {
                    if (hand[t] < 3) continue;
                    uint64_t tb = bit_pack(t, 3);
                    for (int k = 0; k <= RANK_TWO; ++k) {
                        if (k != t && hand[k] >= 2) {
                            buf.push_back(Move{tb + bit_pack(k, 2), MT_3_2, static_cast<uint8_t>(t), 1, 5});
                        }
                    }
                }
            }
            break;

        case MT_STRAIGHT:
            if (total_cards >= last_len) {
                for (int a = last_rank + 1; a + last_len <= MAX_SEQ_RANK + 1; ++a) {
                    bool ok = true;
                    uint64_t b = 0;
                    for (int k = a; k < a + last_len; ++k) {
                        if (hand[k] < 1) { ok = false; break; }
                        b += bit_pack(k, 1);
                    }
                    if (ok) {
                        buf.push_back(Move{b, MT_STRAIGHT, static_cast<uint8_t>(a), last_len, last_len});
                    }
                }
            }
            break;

        case MT_PAIR_CHAIN:
            if (total_cards >= 2 * last_len) {
                for (int a = last_rank + 1; a + last_len <= MAX_SEQ_RANK + 1; ++a) {
                    bool ok = true;
                    uint64_t b = 0;
                    for (int k = a; k < a + last_len; ++k) {
                        if (hand[k] < 2) { ok = false; break; }
                        b += bit_pack(k, 2);
                    }
                    if (ok) {
                        buf.push_back(Move{b, MT_PAIR_CHAIN, static_cast<uint8_t>(a), last_len, static_cast<uint8_t>(2 * last_len)});
                    }
                }
            }
            break;

        case MT_AIRPLANE:
            if (total_cards >= 3 * last_len) {
                for (int a = last_rank + 1; a + last_len <= MAX_SEQ_RANK + 1; ++a) {
                    bool ok = true;
                    uint64_t b = 0;
                    for (int k = a; k < a + last_len; ++k) {
                        if (hand[k] < 3) { ok = false; break; }
                        b += bit_pack(k, 3);
                    }
                    if (ok) {
                        buf.push_back(Move{b, MT_AIRPLANE, static_cast<uint8_t>(a), last_len, static_cast<uint8_t>(3 * last_len)});
                    }
                }
            }
            break;

        case MT_AIRPLANE_1:
            if (total_cards >= 4 * last_len) {
                // Check if any rank > last_rank has count >= 3 (only matters if L >= 3)
                bool has_higher_triple = false;
                if (last_len >= 3) {
                    for (int r = last_rank + 1; r <= RANK_TWO; ++r) {
                        if (hand[r] >= 3) { has_higher_triple = true; break; }
                    }
                }
                for (int a = 0; a + last_len <= MAX_SEQ_RANK + 1; ++a) {
                    uint8_t top = static_cast<uint8_t>(a + last_len - 1);
                    if (top <= last_rank && !has_higher_triple) continue;
                    bool ok = true;
                    uint64_t b = 0;
                    for (int k = a; k < a + last_len; ++k) {
                        if (hand[k] < 3) { ok = false; break; }
                        b += bit_pack(k, 3);
                    }
                    if (!ok) continue;
                    uint8_t avail[NUM_RANKS];
                    uint8_t suffix_sum[NUM_RANKS + 1];
                    suffix_sum[NUM_RANKS] = 0;
                    for (int k = NUM_RANKS - 1; k >= 0; --k) {
                        avail[k] = (k >= a && k < a + last_len) ? 0 : hand[k];
                        suffix_sum[k] = static_cast<uint8_t>(suffix_sum[k + 1] + avail[k]);
                    }
                    if (suffix_sum[0] < last_len) continue;
                    gen_airplane1_kickers(
                        buf, base_idx, /*need_dedup=*/(last_len >= 3),
                        avail, suffix_sum, 0, last_len, b,
                        top, last_len,
                        /*following=*/true, last_rank, static_cast<uint8_t>(4 * last_len)
                    );
                }
            }
            break;

        case MT_AIRPLANE_2:
            if (total_cards >= 5 * last_len) {
                for (int a = last_rank + 1; a + last_len <= MAX_SEQ_RANK + 1; ++a) {
                    bool ok = true;
                    uint64_t b = 0;
                    for (int k = a; k < a + last_len; ++k) {
                        if (hand[k] < 3) { ok = false; break; }
                        b += bit_pack(k, 3);
                    }
                    if (!ok) continue;
                    uint8_t pair_ranks[NUM_RANKS];
                    int np = 0;
                    for (int k = 0; k <= RANK_TWO; ++k) {
                        if ((k < a || k >= a + last_len) && hand[k] >= 2) {
                            pair_ranks[np++] = static_cast<uint8_t>(k);
                        }
                    }
                    if (np < last_len) continue;
                    gen_airplane2_kickers(
                        buf, pair_ranks, np, 0, last_len, b,
                        static_cast<uint8_t>(a), last_len, static_cast<uint8_t>(5 * last_len)
                    );
                }
            }
            break;

        case MT_4_2:
            if (total_cards >= 6) {
                for (int q = last_rank + 1; q <= RANK_TWO; ++q) {
                    if (hand[q] != 4) continue;
                    uint64_t qb = bit_pack(q, 4);
                    for (int k = 0; k <= RANK_TWO; ++k) {
                        if (k != q && hand[k] >= 2) {
                            buf.push_back(Move{qb + bit_pack(k, 2), MT_4_2, static_cast<uint8_t>(q), 1, 6});
                        }
                    }
                    for (int k1 = 0; k1 < NUM_RANKS; ++k1) {
                        if (k1 == q || hand[k1] < 1) continue;
                        uint64_t qb1 = qb + bit_pack(k1, 1);
                        for (int k2 = k1 + 1; k2 < NUM_RANKS; ++k2) {
                            if (k2 == q || hand[k2] < 1) continue;
                            buf.push_back(Move{qb1 + bit_pack(k2, 1), MT_4_2, static_cast<uint8_t>(q), 1, 6});
                        }
                    }
                }
            }
            break;

        case MT_4_22:
            if (total_cards >= 8) {
                for (int q = last_rank + 1; q <= RANK_TWO; ++q) {
                    if (hand[q] != 4) continue;
                    uint64_t qb = bit_pack(q, 4);
                    for (int p1 = 0; p1 <= RANK_TWO; ++p1) {
                        if (p1 == q || hand[p1] < 2) continue;
                        uint64_t qb1 = qb + bit_pack(p1, 2);
                        for (int p2 = p1 + 1; p2 <= RANK_TWO; ++p2) {
                            if (p2 == q || hand[p2] < 2) continue;
                            buf.push_back(Move{qb1 + bit_pack(p2, 2), MT_4_22, static_cast<uint8_t>(q), 1, 8});
                        }
                    }
                }
            }
            break;

        default:
            break;
    }

    // Bombs & Rocket beat all non-bomb, non-rocket moves
    for (int r = 0; r <= RANK_TWO; ++r) {
        if (hand[r] == 4) {
            buf.push_back(Move{bit_pack(r, 4), MT_BOMB, static_cast<uint8_t>(r), 1, 4});
        }
    }
    if (hand[RANK_BJ] >= 1 && hand[RANK_RJ] >= 1) {
        buf.push_back(Move{bit_pack(RANK_BJ, 1) + bit_pack(RANK_RJ, 1), MT_ROCKET, RANK_BJ, 1, 2});
    }
    // Pass is always legal when following
    buf.push_back(Move{0ULL, MT_PASS, 0, 0, 0});
}

// ---------------------------------------------------------------------------
// Transposition Table (2-way set-associative, per-Solver)
// ---------------------------------------------------------------------------
enum TTFlag : uint8_t {
    TT_EMPTY = 0,
    TT_EXACT = 1,
    TT_LOWER = 2,
    TT_UPPER = 3,
};

struct TTEntry {
    uint64_t key;
    uint64_t best_move_bits;
    int64_t value;
    uint32_t gen;
    uint8_t flag;
    uint8_t _pad[3];
};

struct ThreadLocalTT {
    std::vector<TTEntry> entries;
    uint32_t gen = 0;

    size_t prepare(size_t num_entries) {
        if (entries.size() < num_entries) {
            entries.assign(num_entries, TTEntry{0, 0, 0, 0, TT_EMPTY, {}});
            gen = 1;
        } else {
            ++gen;
            if (gen == 0) {
                std::memset(entries.data(), 0, entries.size() * sizeof(TTEntry));
                gen = 1;
            }
        }
        return (num_entries / 2) - 1;
    }
};

static inline ThreadLocalTT& thread_tt() {
    thread_local ThreadLocalTT t;
    return t;
}

static inline size_t next_pow2(size_t v) {
    if (v <= 1) return 1;
    size_t p = 1;
    while (p < v) p <<= 1;
    return p;
}

// ---------------------------------------------------------------------------
// Thread-Safe Per-Call Solver
// ---------------------------------------------------------------------------
struct Solver {
    uint8_t hand[3][NUM_RANKS];
    uint8_t card_cnt[3];
    uint8_t bombs_in_hand[3];
    uint64_t hand_bits[3];
    uint64_t hash;

    int32_t base_score;
    int32_t max_multiplier;
    int32_t score_mode; // 0 = WP (+/-1), 1 = Classic ADP

    uint64_t nodes;
    uint64_t max_nodes;
    bool has_time_limit;
    std::chrono::steady_clock::time_point start_time;
    std::chrono::steady_clock::time_point deadline;
    bool aborted;

    TTEntry* tt;
    size_t tt_mask; // number of buckets (each bucket has 2 slots) - 1
    uint32_t tt_gen;

    static constexpr int MAX_KILLER_DEPTH = 64;
    uint64_t killers[MAX_KILLER_DEPTH][2];
    int32_t history[3][16][16];

    std::vector<Move> move_buf;
    std::vector<int32_t> score_buf;

    Solver(
        const uint8_t init_hand[3][NUM_RANKS],
        const uint8_t init_cnt[3],
        int32_t base_score_,
        int32_t max_mult_,
        int32_t score_mode_,
        int64_t max_nodes_,
        int32_t time_limit_ms_
    )
        : base_score(base_score_ > 0 ? base_score_ : 1),
          max_multiplier(max_mult_ > 0 ? max_mult_ : 0),
          score_mode(score_mode_),
          nodes(0),
          max_nodes(max_nodes_ > 0 ? static_cast<uint64_t>(max_nodes_) : 2000000ULL),
          has_time_limit(time_limit_ms_ > 0),
          start_time(std::chrono::steady_clock::now()),
          deadline(start_time + std::chrono::milliseconds(time_limit_ms_ > 0 ? time_limit_ms_ : 0)),
          aborted(false)
    {
        const auto& Z = zobrist();
        hash = 0;
        int total_cards = 0;
        for (int p = 0; p < 3; ++p) {
            card_cnt[p] = init_cnt[p];
            total_cards += init_cnt[p];
            hand_bits[p] = 0;
            for (int r = 0; r < NUM_RANKS; ++r) {
                hand[p][r] = init_hand[p][r];
                hand_bits[p] += bit_pack(r, hand[p][r]);
                hash ^= Z.hand[p][r][hand[p][r]];
            }
            bombs_in_hand[p] = static_cast<uint8_t>(count_bombs(p));
        }

        // Reuse thread-local TT with generation counter (avoids 8 MB zero-init per world)
        size_t target_entries = 1ULL << 18; // 262,144 entries (8 MB)
        if (total_cards <= 12) target_entries = 1ULL << 14;
        else if (total_cards <= 18) target_entries = 1ULL << 16;
        size_t budget_cap = next_pow2(static_cast<size_t>(std::min<uint64_t>(max_nodes, 1ULL << 18)));
        if (budget_cap < (1ULL << 12)) budget_cap = 1ULL << 12;
        size_t num_entries = std::min(target_entries, budget_cap);
        if (num_entries < 4) num_entries = 4;
        auto& tlt = thread_tt();
        tt_mask = tlt.prepare(num_entries);
        tt = tlt.entries.data();
        tt_gen = tlt.gen;

        for (int d = 0; d < MAX_KILLER_DEPTH; ++d) {
            killers[d][0] = UINT64_MAX;
            killers[d][1] = UINT64_MAX;
        }
        std::memset(history, 0, sizeof(history));

        move_buf.reserve(4096);
        score_buf.reserve(4096);
    }

    inline int count_bombs(int p) const {
        int b = 0;
        const uint8_t* h = hand[p];
        for (int r = 0; r <= RANK_TWO; ++r) {
            if (h[r] == 4) ++b;
        }
        if (h[RANK_BJ] >= 1 && h[RANK_RJ] >= 1) ++b;
        return b;
    }

    inline int64_t terminal_score(int winner, int bomb_count, int landlord_moves, int peasant_moves) const {
        if (score_mode == 0) {
            return (winner == 0) ? 1LL : -1LL;
        }
        int64_t spring_mult = 1;
        if (winner == 0) {
            if (peasant_moves == 0) spring_mult = 2;
        } else {
            if (landlord_moves <= 1) spring_mult = 2;
        }
        int bc = bomb_count < 30 ? bomb_count : 30;
        int64_t mult = (1LL << bc) * spring_mult;
        if (max_multiplier > 0 && mult > max_multiplier) {
            mult = max_multiplier;
        }
        int64_t payoff = static_cast<int64_t>(base_score) * mult;
        return (winner == 0) ? payoff : -payoff;
    }

    inline uint64_t make_state_key(
        int pos,
        uint8_t last_type,
        uint8_t last_rank,
        uint8_t last_len,
        int8_t last_pos,
        int bomb_count,
        int landlord_moves,
        int peasant_moves
    ) const {
        const auto& Z = zobrist();
        uint64_t k = hash
            ^ Z.pos[pos]
            ^ Z.last_type[last_type]
            ^ Z.last_rank[last_rank]
            ^ Z.last_len[last_len]
            ^ Z.last_pos[last_pos];
        if (score_mode != 0) {
            int bc = bomb_count < 15 ? bomb_count : 15;
            int sp = (landlord_moves >= 2 ? 2 : landlord_moves) * 2 + (peasant_moves >= 1 ? 1 : 0);
            k ^= Z.bombs[bc] ^ Z.spring[sp];
        }
        return k;
    }

    inline void apply_move_hand(int p, uint64_t bits, uint8_t ncards) {
        const auto& Z = zobrist();
        const bool had_rocket = (hand[p][RANK_BJ] >= 1 && hand[p][RANK_RJ] >= 1);
        uint64_t rem = bits;
        int r = 0;
        while (rem) {
            uint64_t c = rem & 7ULL;
            if (c) {
                uint8_t old_c = hand[p][r];
                uint8_t new_c = static_cast<uint8_t>(old_c - c);
                if (old_c == 4 && r <= RANK_TWO) --bombs_in_hand[p];
                hand[p][r] = new_c;
                hash ^= Z.hand[p][r][old_c] ^ Z.hand[p][r][new_c];
            }
            rem >>= 3;
            ++r;
        }
        if (had_rocket && !(hand[p][RANK_BJ] >= 1 && hand[p][RANK_RJ] >= 1)) {
            --bombs_in_hand[p];
        }
        hand_bits[p] -= bits;
        card_cnt[p] = static_cast<uint8_t>(card_cnt[p] - ncards);
    }

    inline void unapply_move_hand(int p, uint64_t bits, uint8_t ncards) {
        const auto& Z = zobrist();
        const bool had_rocket = (hand[p][RANK_BJ] >= 1 && hand[p][RANK_RJ] >= 1);
        uint64_t rem = bits;
        int r = 0;
        while (rem) {
            uint64_t c = rem & 7ULL;
            if (c) {
                uint8_t old_c = hand[p][r];
                uint8_t new_c = static_cast<uint8_t>(old_c + c);
                if (new_c == 4 && r <= RANK_TWO) ++bombs_in_hand[p];
                hand[p][r] = new_c;
                hash ^= Z.hand[p][r][old_c] ^ Z.hand[p][r][new_c];
            }
            rem >>= 3;
            ++r;
        }
        if (!had_rocket && (hand[p][RANK_BJ] >= 1 && hand[p][RANK_RJ] >= 1)) {
            ++bombs_in_hand[p];
        }
        hand_bits[p] += bits;
        card_cnt[p] = static_cast<uint8_t>(card_cnt[p] + ncards);
    }

    inline bool check_budget() {
        ++nodes;
        if ((nodes & 1023ULL) == 0) {
            if (nodes >= max_nodes) {
                aborted = true;
                return true;
            }
            if (has_time_limit && std::chrono::steady_clock::now() >= deadline) {
                aborted = true;
                return true;
            }
        }
        return false;
    }

    inline bool can_beat(const DetectedMove& dm, uint8_t last_type, uint8_t last_rank, uint8_t last_len) const {
        if (!dm.gen_valid || dm.type == MT_WRONG || dm.type == MT_PASS) return false;
        if (last_type == MT_PASS) return true;
        if (last_type == MT_ROCKET) return false;
        if (dm.type == MT_ROCKET) return true;
        if (dm.type == MT_BOMB) {
            return (last_type != MT_BOMB) || (dm.rank > last_rank);
        }
        return (dm.type == last_type && dm.len == last_len && dm.rank > last_rank);
    }

    inline int32_t score_move_order(
        const Move& m,
        int pos,
        uint8_t last_type,
        int8_t last_pos,
        uint64_t tt_best_bits,
        int depth = -1
    ) const {
        if (tt_best_bits != UINT64_MAX && m.bits == tt_best_bits) {
            return 10000000;
        }
        if (m.ncards == card_cnt[pos] && m.type != MT_PASS) {
            int bonus = (m.type == MT_BOMB || m.type == MT_ROCKET) ? 20000 : 0;
            return 5000000 + bonus;
        }
        if (depth >= 0 && depth < MAX_KILLER_DEPTH) {
            if (m.bits == killers[depth][0]) return 1500000;
            if (m.bits == killers[depth][1]) return 1400000;
        }
        int32_t hist_bonus = history[pos][m.type & 15][m.rank & 15];
        if (hist_bonus > 200000) hist_bonus = 200000;
        const uint8_t* h = hand[pos];
        if (last_type == MT_PASS) {
            // Leading: shed most cards first, keep bombs/rockets for later unless nearly empty
            if (m.type == MT_BOMB || m.type == MT_ROCKET) {
                if (card_cnt[pos] - m.ncards <= 2) return 400000;
                return -50000 - m.rank + (hist_bonus >> 2);
            }
            int32_t s = static_cast<int32_t>(m.ncards) * 1000 + (hist_bonus >> 1);
            if (m.type != MT_SINGLE) s += 500;
            s -= static_cast<int32_t>(m.rank) * 20;
            // Preserve intact pairs/triples/bombs & prefer lowest isolated kickers!
            if (m.type == MT_SINGLE) {
                if (h[m.rank] > 1) s -= 600 * static_cast<int32_t>(h[m.rank] - 1);
                if (m.rank >= RANK_BJ && h[RANK_BJ] && h[RANK_RJ]) s -= 2000;
            } else if (m.type == MT_PAIR) {
                if (h[m.rank] > 2) s -= 600 * static_cast<int32_t>(h[m.rank] - 2);
            } else if (m.type == MT_TRIPLE) {
                if (h[m.rank] == 4) s -= 1200;
            } else if (m.type == MT_3_1 || m.type == MT_3_2) {
                if (h[m.rank] == 4) s -= 1200;
                // Extract kicker rank from bits without triple
                uint64_t kbits = m.bits - bit_pack(m.rank, 3);
                int kr = (__builtin_ctzll(kbits)) / 3;
                int kc = (m.type == MT_3_1) ? 1 : 2;
                s -= kr * 25;
                if (h[kr] > kc) s -= 500 * static_cast<int32_t>(h[kr] - kc);
            }
            // If rival has 1 card left and we lead single, prefer higher single!
            bool rival_one = false;
            if (pos == 0) rival_one = (card_cnt[1] == 1 || card_cnt[2] == 1);
            else rival_one = (card_cnt[0] == 1);
            if (rival_one && m.type == MT_SINGLE) {
                s += static_cast<int32_t>(m.rank) * 50;
            }
            return s;
        } else {
            // Following
            bool following_partner = (pos != 0 && last_pos != 0 && last_pos != POS_NONE);
            if (m.type == MT_PASS) {
                return (following_partner ? 200000 : -100000) + (hist_bonus >> 1);
            }
            if (m.type == MT_BOMB || m.type == MT_ROCKET) {
                return -50000 - static_cast<int32_t>(m.rank) * 10 + (hist_bonus >> 2);
            }
            int32_t s = 50000 + static_cast<int32_t>(m.ncards) * 200 - static_cast<int32_t>(m.rank) * 50 + (hist_bonus >> 1);
            if (m.type == MT_SINGLE && h[m.rank] > 1) s -= 600 * static_cast<int32_t>(h[m.rank] - 1);
            else if (m.type == MT_PAIR && h[m.rank] > 2) s -= 600 * static_cast<int32_t>(h[m.rank] - 2);
            else if (m.type == MT_3_1 || m.type == MT_3_2) {
                uint64_t kbits = m.bits - bit_pack(m.rank, 3);
                int kr = (__builtin_ctzll(kbits)) / 3;
                int kc = (m.type == MT_3_1) ? 1 : 2;
                s -= kr * 25;
                if (h[kr] > kc) s -= 500 * static_cast<int32_t>(h[kr] - kc);
            }
            return s;
        }
    }

    int64_t alphabeta(
        int pos,
        uint8_t last_type,
        uint8_t last_rank,
        uint8_t last_len,
        int8_t last_pos,
        int bomb_count,
        int landlord_moves,
        int peasant_moves,
        int64_t alpha,
        int64_t beta,
        int depth = 0
    ) {
        if (check_budget()) return 0;

        // Normalize lead reset if control returned to last_pos
        if (last_pos == pos) {
            last_type = MT_PASS;
            last_rank = 0;
            last_len = 0;
            last_pos = POS_NONE;
        }

        const bool is_max = (pos == 0);

        // 0. Exact Per-Team Bomb-Owner Bound Clamping (O(1)):
        // Under optimal minimax play, a losing side is never forced to play a bomb
        // (PASS is always legal when following; single-card lead is always legal unless
        // the bomb/rocket empties the hand for an immediate win).
        // Therefore a Landlord win can use at most bombs_in_hand[0] more bombs, and
        // a Peasant win can use at most bombs_in_hand[1] + bombs_in_hand[2] more bombs!
        const int64_t orig_alpha = alpha;
        const int64_t orig_beta = beta;
        if (score_mode != 0) {
            const int b_ll = static_cast<int>(bombs_in_hand[0]);
            const int b_fm = static_cast<int>(bombs_in_hand[1]) + static_cast<int>(bombs_in_hand[2]);
            int64_t max_ll = terminal_score(0, bomb_count + b_ll, landlord_moves + 1, peasant_moves);
            int64_t min_ll = terminal_score(1, bomb_count + b_fm, landlord_moves, peasant_moves + 1);
            if (min_ll >= beta) return min_ll;
            if (max_ll <= alpha) return max_ll;
            if (min_ll > alpha) alpha = min_ll;
            if (max_ll < beta) beta = max_ll;
        }

        // 1. O(15) One-Shot Win Check BEFORE TT & Move Generation
        {
            DetectedMove whole = detect_move_type(hand[pos], card_cnt[pos]);
            if (can_beat(whole, last_type, last_rank, last_len)) {
                int b_move = (whole.type == MT_BOMB || whole.type == MT_ROCKET) ? 1 : 0;
                int n_lm = landlord_moves + (is_max ? 1 : 0);
                int n_pm = peasant_moves + (is_max ? 0 : 1);
                int64_t win_val = terminal_score(pos, bomb_count + b_move, n_lm, n_pm);

                if (score_mode == 0) {
                    return win_val;
                }
                // Provably optimal check in ADP mode:
                // Can winning team score strictly higher by playing additional bombs?
                int team_bombs = is_max
                    ? static_cast<int>(bombs_in_hand[0])
                    : (static_cast<int>(bombs_in_hand[1]) + static_cast<int>(bombs_in_hand[2]));
                bool capped = false;
                if (max_multiplier > 0) {
                    int64_t sp = (is_max ? (n_pm == 0 ? 2 : 1) : (n_lm <= 1 ? 2 : 1));
                    int bc = std::min(bomb_count + b_move, 30);
                    if ((1LL << bc) * sp >= max_multiplier) capped = true;
                }
                if (team_bombs <= b_move || capped) {
                    return win_val;
                }
                // Even if not provably max-bomb, we already guarantee at least win_val!
                if (is_max) {
                    if (win_val >= beta) return win_val;
                    if (win_val > alpha) alpha = win_val;
                } else {
                    if (win_val <= alpha) return win_val;
                    if (win_val < beta) beta = win_val;
                }
            }
        }

        // Fast-path: following Rocket -> forced Pass (no TT overhead needed)
        if (last_type == MT_ROCKET) {
            return alphabeta(
                NEXT_POS[pos], last_type, last_rank, last_len, last_pos,
                bomb_count, landlord_moves, peasant_moves, alpha, beta, depth + 1
            );
        }

        // 2. Transposition Table Probe (2-way bucket)
        const uint64_t state_key = make_state_key(
            pos, last_type, last_rank, last_len, last_pos,
            bomb_count, landlord_moves, peasant_moves
        );
        const size_t bucket = (static_cast<size_t>(state_key) & tt_mask) << 1;
        uint64_t tt_best_bits = UINT64_MAX;

        for (size_t s = 0; s < 2; ++s) {
            const TTEntry& e = tt[bucket + s];
            if (e.gen == tt_gen && e.flag != TT_EMPTY && e.key == state_key) {
                tt_best_bits = e.best_move_bits;
                if (e.flag == TT_EXACT) return e.value;
                if (e.flag == TT_LOWER) {
                    if (e.value >= beta) return e.value;
                    if (e.value > alpha) alpha = e.value;
                } else if (e.flag == TT_UPPER) {
                    if (e.value <= alpha) return e.value;
                    if (e.value < beta) beta = e.value;
                }
                if (alpha >= beta) return e.value;
                break;
            }
        }

        // 3. Generate Legal Moves into reusable stack buffer
        const size_t m_start = move_buf.size();
        generate_moves(hand[pos], card_cnt[pos], last_type, last_rank, last_len, move_buf);
        const size_t m_end = move_buf.size();
        const size_t m_count = m_end - m_start;

        // Forced single legal move fast path (typically forced Pass): skip scoring & TT pollution!
        if (m_count == 1) {
            const Move m = move_buf[m_start];
            move_buf.resize(m_start);
            if (m.type == MT_PASS) {
                return alphabeta(
                    NEXT_POS[pos], last_type, last_rank, last_len, last_pos,
                    bomb_count, landlord_moves, peasant_moves, alpha, beta, depth + 1
                );
            }
            const int b_add = (m.type == MT_BOMB || m.type == MT_ROCKET) ? 1 : 0;
            const int n_bombs = bomb_count + b_add;
            const int n_lm = landlord_moves + (is_max ? 1 : 0);
            const int n_pm = peasant_moves + (is_max ? 0 : 1);
            if (m.ncards == card_cnt[pos]) {
                return terminal_score(pos, n_bombs, n_lm, n_pm);
            }
            apply_move_hand(pos, m.bits, m.ncards);
            int64_t val = alphabeta(
                NEXT_POS[pos], m.type, m.rank, m.len, static_cast<int8_t>(pos),
                n_bombs, n_lm, n_pm, alpha, beta, depth + 1
            );
            unapply_move_hand(pos, m.bits, m.ncards);
            return val;
        }

        // Score moves for lazy selection ordering
        if (score_buf.size() < m_end) score_buf.resize(m_end);
        for (size_t i = m_start; i < m_end; ++i) {
            score_buf[i] = score_move_order(move_buf[i], pos, last_type, last_pos, tt_best_bits, depth);
        }

        int64_t best_val = is_max ? -INF_SCORE : INF_SCORE;
        uint64_t best_bits = move_buf[m_start].bits;

        for (size_t k = 0; k < m_count; ++k) {
            // Lazy selection: pick highest-scoring remaining move
            size_t best_i = m_start + k;
            int32_t best_s = score_buf[best_i];
            for (size_t j = best_i + 1; j < m_end; ++j) {
                if (score_buf[j] > best_s) {
                    best_s = score_buf[j];
                    best_i = j;
                }
            }
            if (best_i != m_start + k) {
                std::swap(move_buf[m_start + k], move_buf[best_i]);
                std::swap(score_buf[m_start + k], score_buf[best_i]);
            }

            const Move m = move_buf[m_start + k];
            int64_t val;

            if (m.type == MT_PASS) {
                val = alphabeta(
                    NEXT_POS[pos], last_type, last_rank, last_len, last_pos,
                    bomb_count, landlord_moves, peasant_moves, alpha, beta, depth + 1
                );
            } else {
                const int b_add = (m.type == MT_BOMB || m.type == MT_ROCKET) ? 1 : 0;
                const int n_bombs = bomb_count + b_add;
                const int n_lm = landlord_moves + (is_max ? 1 : 0);
                const int n_pm = peasant_moves + (is_max ? 0 : 1);

                if (m.ncards == card_cnt[pos]) {
                    val = terminal_score(pos, n_bombs, n_lm, n_pm);
                } else {
                    apply_move_hand(pos, m.bits, m.ncards);
                    // Handle rare L>=3 airplane+1 edge case where kickers form an adjacent triple
                    uint8_t nt = m.type, nr = m.rank, nl = m.len;
                    if (nt == MT_AIRPLANE_1 && nl >= 3) {
                        uint8_t mcnt[NUM_RANKS];
                        for (int r = 0; r < NUM_RANKS; ++r) mcnt[r] = static_cast<uint8_t>(bit_get(m.bits, r));
                        DetectedMove dm = detect_move_type(mcnt, m.ncards);
                        if (dm.type != MT_WRONG) {
                            nt = dm.type; nr = dm.rank; nl = dm.len;
                        }
                    }
                    val = alphabeta(
                        NEXT_POS[pos], nt, nr, nl, static_cast<int8_t>(pos),
                        n_bombs, n_lm, n_pm, alpha, beta, depth + 1
                    );
                    unapply_move_hand(pos, m.bits, m.ncards);
                }
            }

            if (aborted) {
                move_buf.resize(m_start);
                return 0;
            }

            if (is_max) {
                if (val > best_val) {
                    best_val = val;
                    best_bits = m.bits;
                }
                if (val > alpha) alpha = val;
                if (alpha >= beta) {
                    if (depth < MAX_KILLER_DEPTH && killers[depth][0] != m.bits) {
                        killers[depth][1] = killers[depth][0];
                        killers[depth][0] = m.bits;
                    }
                    int32_t& h = history[pos][m.type & 15][m.rank & 15];
                    h += 64;
                    if (h > 400000) h = 400000;
                    break;
                }
            } else {
                if (val < best_val) {
                    best_val = val;
                    best_bits = m.bits;
                }
                if (val < beta) beta = val;
                if (alpha >= beta) {
                    if (depth < MAX_KILLER_DEPTH && killers[depth][0] != m.bits) {
                        killers[depth][1] = killers[depth][0];
                        killers[depth][0] = m.bits;
                    }
                    int32_t& h = history[pos][m.type & 15][m.rank & 15];
                    h += 64;
                    if (h > 400000) h = 400000;
                    break;
                }
            }
        }

        move_buf.resize(m_start);

        // 4. Store in Transposition Table
        TTFlag flag = TT_EXACT;
        if (best_val <= orig_alpha) flag = TT_UPPER;
        else if (best_val >= orig_beta) flag = TT_LOWER;

        // Replace matching key, else stale/empty slot, else non-exact slot, else slot 1
        size_t slot = bucket;
        if (tt[bucket].gen == tt_gen && tt[bucket].key == state_key) {
            slot = bucket;
        } else if (tt[bucket + 1].gen == tt_gen && tt[bucket + 1].key == state_key) {
            slot = bucket + 1;
        } else if (tt[bucket].gen != tt_gen || tt[bucket].flag == TT_EMPTY) {
            slot = bucket;
        } else if (tt[bucket + 1].gen != tt_gen || tt[bucket + 1].flag == TT_EMPTY) {
            slot = bucket + 1;
        } else if (tt[bucket].flag != TT_EXACT) {
            slot = bucket;
        } else {
            slot = bucket + 1;
        }
        tt[slot].key = state_key;
        tt[slot].best_move_bits = best_bits;
        tt[slot].value = best_val;
        tt[slot].gen = tt_gen;
        tt[slot].flag = flag;

        return best_val;
    }

    // Evaluate a single root move with exact score via aspiration window
    int64_t eval_root_move_exact(
        const Move& m,
        int pos,
        uint8_t last_type,
        uint8_t last_rank,
        uint8_t last_len,
        int8_t last_pos,
        int bomb_count,
        int landlord_moves,
        int peasant_moves
    ) {
        const bool is_max = (pos == 0);
        if (m.type != MT_PASS && m.ncards == card_cnt[pos]) {
            int b_add = (m.type == MT_BOMB || m.type == MT_ROCKET) ? 1 : 0;
            return terminal_score(pos, bomb_count + b_add, landlord_moves + (is_max ? 1 : 0), peasant_moves + (is_max ? 0 : 1));
        }

        auto run_window = [&](int64_t a, int64_t b) -> int64_t {
            if (m.type == MT_PASS) {
                return alphabeta(
                    NEXT_POS[pos], last_type, last_rank, last_len, last_pos,
                    bomb_count, landlord_moves, peasant_moves, a, b
                );
            }
            int b_add = (m.type == MT_BOMB || m.type == MT_ROCKET) ? 1 : 0;
            apply_move_hand(pos, m.bits, m.ncards);
            uint8_t nt = m.type, nr = m.rank, nl = m.len;
            if (nt == MT_AIRPLANE_1 && nl >= 3) {
                uint8_t mcnt[NUM_RANKS];
                for (int r = 0; r < NUM_RANKS; ++r) mcnt[r] = static_cast<uint8_t>(bit_get(m.bits, r));
                DetectedMove dm = detect_move_type(mcnt, m.ncards);
                if (dm.type != MT_WRONG) {
                    nt = dm.type; nr = dm.rank; nl = dm.len;
                }
            }
            int64_t v = alphabeta(
                NEXT_POS[pos], nt, nr, nl, static_cast<int8_t>(pos),
                bomb_count + b_add,
                landlord_moves + (is_max ? 1 : 0),
                peasant_moves + (is_max ? 0 : 1),
                a, b
            );
            unapply_move_hand(pos, m.bits, m.ncards);
            return v;
        };

        if (score_mode == 0) {
            return run_window(-1, 1);
        }

        // Discrete Null-Window MTD Ladder over exact Classic Dou Dizhu payoffs:
        // No terminal score is 0 (every payoff is <= -base*2^b or >= +base*2^b).
        // Step 1: Null-window probe (0, 1) solves win/loss at pure WP-mode speed!
        // Step 2: Only if additional bombs or spring can scale the winning side's payoff,
        //         step upward (or downward) with null windows (cur, cur+1) using warm TT!
        int b_add = (m.type == MT_BOMB || m.type == MT_ROCKET) ? 1 : 0;
        int n_bombs = bomb_count + b_add;
        int n_lm = landlord_moves + (is_max && m.type != MT_PASS ? 1 : 0);
        int n_pm = peasant_moves + (!is_max && m.type != MT_PASS ? 1 : 0);

        // Compute per-team remaining bombs AFTER applying root move m
        int b_ll_after, b_fm_after;
        if (m.type == MT_PASS) {
            b_ll_after = static_cast<int>(bombs_in_hand[0]);
            b_fm_after = static_cast<int>(bombs_in_hand[1]) + static_cast<int>(bombs_in_hand[2]);
        } else {
            apply_move_hand(pos, m.bits, m.ncards);
            b_ll_after = static_cast<int>(bombs_in_hand[0]);
            b_fm_after = static_cast<int>(bombs_in_hand[1]) + static_cast<int>(bombs_in_hand[2]);
            unapply_move_hand(pos, m.bits, m.ncards);
        }

        int64_t min_pos = terminal_score(0, n_bombs, n_lm + 1, n_pm > 0 ? n_pm : 1);
        int64_t max_pos = terminal_score(0, n_bombs + b_ll_after, n_lm + 1, n_pm);
        int64_t max_neg = terminal_score(1, n_bombs, n_lm >= 2 ? n_lm : 2, n_pm + 1);
        int64_t min_neg = terminal_score(1, n_bombs + b_fm_after, n_lm, n_pm + 1);

        int64_t v = run_window(0, 1);
        if (aborted) return 0;

        if (v >= 1) {
            // Landlord wins! True value is in [max(v, min_pos), max_pos].
            int64_t cur = v > min_pos ? v : min_pos;
            while (cur < max_pos) {
                int64_t v2 = run_window(cur, cur + 1);
                if (aborted) return 0;
                if (v2 <= cur) return cur;
                cur = v2;
            }
            return cur;
        } else {
            // Peasants win! True value is in [min_neg, min(v, max_neg)].
            int64_t cur = v < max_neg ? v : max_neg;
            while (cur > min_neg) {
                int64_t v2 = run_window(cur - 1, cur);
                if (aborted) return 0;
                if (v2 >= cur) return cur;
                cur = v2;
            }
            return cur;
        }
    }
};

static inline int unpack_move_cards(uint64_t bits, int32_t* out) {
    int n = 0;
    for (int r = 0; r < NUM_RANKS; ++r) {
        int c = bit_get(bits, r);
        for (int i = 0; i < c; ++i) {
            out[n++] = RANK_TO_CODE[r];
        }
    }
    return n;
}

static inline bool parse_cards_to_counts(const int32_t* cards, int32_t len, uint8_t cnt[NUM_RANKS]) {
    std::memset(cnt, 0, NUM_RANKS);
    if (len < 0) return false;
    for (int32_t i = 0; i < len; ++i) {
        int r = code_to_rank(cards[i]);
        if (r < 0) return false;
        ++cnt[r];
        if (r <= RANK_TWO && cnt[r] > 4) return false;
        if (r >= RANK_BJ && cnt[r] > 1) return false;
    }
    return true;
}

} // namespace ddz

// ---------------------------------------------------------------------------
// C ABI Exports
// ---------------------------------------------------------------------------
extern "C" {

int generate_legal_moves_c(
    const int32_t* hand_cards, int32_t hand_len,
    const int32_t* last_move_cards, int32_t last_move_len,
    int32_t* out_cards, int32_t out_cards_cap,
    int32_t* out_offsets, int32_t out_moves_cap
) {
    using namespace ddz;
    if (!out_offsets || out_moves_cap < 0 || out_cards_cap < 0) return -1;
    if (hand_len > 0 && !hand_cards) return -1;
    if (last_move_len > 0 && !last_move_cards) return -1;

    uint8_t hand[NUM_RANKS];
    if (!parse_cards_to_counts(hand_cards, hand_len, hand)) return -1;

    uint8_t last_type = MT_PASS, last_rank = 0, last_len = 0;
    if (last_move_len > 0) {
        uint8_t lcnt[NUM_RANKS];
        if (!parse_cards_to_counts(last_move_cards, last_move_len, lcnt)) return -1;
        DetectedMove dm = detect_move_type(lcnt, last_move_len);
        if (dm.type == MT_WRONG) return -1;
        last_type = dm.type;
        last_rank = dm.rank;
        last_len = dm.len;
    }

    std::vector<Move> moves;
    moves.reserve(256);
    generate_moves(hand, hand_len, last_type, last_rank, last_len, moves);

    int32_t num_moves = static_cast<int32_t>(moves.size());
    if (num_moves > out_moves_cap) return -2;

    int32_t pos = 0;
    for (int32_t i = 0; i < num_moves; ++i) {
        out_offsets[i] = pos;
        if (pos + moves[i].ncards > out_cards_cap) return -2;
        if (moves[i].ncards > 0) {
            if (!out_cards) return -1;
            int written = unpack_move_cards(moves[i].bits, out_cards + pos);
            pos += written;
        }
    }
    out_offsets[num_moves] = pos;
    return num_moves;
}

// Legal moves for many games. `hands` and `lasts` hold n_games rows of 15 rank counts.
// Moves are written to `out` as rank-count rows; game g owns rows offsets[g]..offsets[g+1].
// Returns the number of moves, -1 on invalid input, or -2 if out_cap (in rows) is too small.
int generate_legal_moves_batch_c(
    const uint8_t* hands, const uint8_t* lasts, int32_t n_games,
    uint8_t* out, int32_t out_cap, int32_t* offsets
) {
    using namespace ddz;
    if (!hands || !lasts || !out || !offsets || n_games < 0) return -1;

    std::vector<Move> moves;
    moves.reserve(256);
    int32_t total = 0;
    offsets[0] = 0;
    for (int32_t g = 0; g < n_games; ++g) {
        const uint8_t* hand = hands + g * NUM_RANKS;
        const uint8_t* last = lasts + g * NUM_RANKS;
        int hand_len = 0, last_len = 0;
        for (int r = 0; r < NUM_RANKS; ++r) {
            const int limit = r >= RANK_BJ ? 1 : 4;
            if (hand[r] > limit || last[r] > limit) return -1;
            hand_len += hand[r];
            last_len += last[r];
        }
        DetectedMove dm{};
        dm.type = MT_PASS;
        if (last_len > 0) {
            dm = detect_move_type(last, last_len);
            if (dm.type == MT_WRONG) return -1;
        }
        moves.clear();
        generate_moves(hand, hand_len, dm.type, dm.rank, dm.len, moves);
        if (static_cast<int64_t>(total) + static_cast<int64_t>(moves.size()) > out_cap) return -2;
        for (const Move& m : moves) {
            uint8_t* row = out + static_cast<size_t>(total++) * NUM_RANKS;
            for (int r = 0; r < NUM_RANKS; ++r) row[r] = static_cast<uint8_t>(bit_get(m.bits, r));
        }
        offsets[g + 1] = total;
    }
    return total;
}

int solve_endgame(
    const int32_t* hand0, int32_t len0,
    const int32_t* hand1, int32_t len1,
    const int32_t* hand2, int32_t len2,
    int32_t current_pos,
    const int32_t* last_move_cards, int32_t last_move_len,
    int32_t last_move_pos,
    int32_t bomb_count,
    int32_t landlord_moves,
    int32_t peasant_moves,
    int32_t base_score,
    int32_t max_multiplier,
    int32_t score_mode,
    const int32_t* cand_cards,
    const int32_t* cand_offsets,
    int32_t num_cands,
    int64_t max_nodes,
    int32_t time_limit_ms,
    int32_t* out_best_cards,
    int32_t* out_best_len,
    int64_t* out_best_score,
    int32_t* out_num_actions,
    int32_t* out_act_cards,
    int32_t act_cards_cap,
    int32_t* out_act_offsets,
    int64_t* out_act_scores,
    int8_t* out_act_solved,
    int32_t act_cap,
    uint64_t* out_nodes_searched,
    double* out_elapsed_ms
) {
    using namespace ddz;
    const auto t0 = std::chrono::steady_clock::now();

    if (current_pos < 0 || current_pos > 2) return -1;
    if (bomb_count < 0 || landlord_moves < 0 || peasant_moves < 0) return -1;

    uint8_t init_hand[3][NUM_RANKS];
    uint8_t init_cnt[3];
    if (!parse_cards_to_counts(hand0, len0, init_hand[0])) return -1;
    if (!parse_cards_to_counts(hand1, len1, init_hand[1])) return -1;
    if (!parse_cards_to_counts(hand2, len2, init_hand[2])) return -1;
    init_cnt[0] = static_cast<uint8_t>(len0);
    init_cnt[1] = static_cast<uint8_t>(len1);
    init_cnt[2] = static_cast<uint8_t>(len2);

    Solver solver(init_hand, init_cnt, base_score, max_multiplier, score_mode, max_nodes, time_limit_ms);

    // Handle already-terminal position defensively
    for (int p = 0; p < 3; ++p) {
        if (init_cnt[p] == 0) {
            int64_t sc = solver.terminal_score(p, bomb_count, landlord_moves, peasant_moves);
            if (out_best_len) *out_best_len = 0;
            if (out_best_score) *out_best_score = sc;
            if (out_num_actions) *out_num_actions = 0;
            if (out_act_offsets && act_cap >= 0) out_act_offsets[0] = 0;
            if (out_nodes_searched) *out_nodes_searched = 0;
            if (out_elapsed_ms) *out_elapsed_ms = 0.0;
            return 1;
        }
    }

    // Parse last move
    uint8_t last_type = MT_PASS, last_rank = 0, last_len = 0;
    int8_t lpos = POS_NONE;
    if (last_move_len > 0 && last_move_pos >= 0 && last_move_pos <= 2 && last_move_pos != current_pos) {
        uint8_t lcnt[NUM_RANKS];
        if (!parse_cards_to_counts(last_move_cards, last_move_len, lcnt)) return -1;
        DetectedMove dm = detect_move_type(lcnt, last_move_len);
        if (dm.type == MT_WRONG) return -1;
        last_type = dm.type;
        last_rank = dm.rank;
        last_len = dm.len;
        lpos = static_cast<int8_t>(last_move_pos);
    }

    // Generate all legal root moves
    std::vector<Move> all_legal;
    all_legal.reserve(128);
    generate_moves(solver.hand[current_pos], solver.card_cnt[current_pos], last_type, last_rank, last_len, all_legal);
    if (all_legal.empty()) return -1;

    // Build root move list (either restricted to candidate_actions or all legal moves)
    std::vector<Move> root_moves;
    const bool exact_all_root = (num_cands > 0);
    if (num_cands > 0 && cand_offsets) {
        root_moves.reserve(static_cast<size_t>(num_cands));
        for (int32_t i = 0; i < num_cands; ++i) {
            int32_t s = cand_offsets[i];
            int32_t e = cand_offsets[i + 1];
            uint64_t cbits = 0;
            bool ok = true;
            for (int32_t j = s; j < e; ++j) {
                int r = code_to_rank(cand_cards[j]);
                if (r < 0) { ok = false; break; }
                cbits += bit_pack(r, 1);
            }
            if (!ok) continue;
            // Find matching legal move and avoid duplicates
            bool already = false;
            for (const auto& rm : root_moves) {
                if (rm.bits == cbits) { already = true; break; }
            }
            if (already) continue;
            for (const auto& lm : all_legal) {
                if (lm.bits == cbits) {
                    root_moves.push_back(lm);
                    break;
                }
            }
        }
    }
    if (root_moves.empty()) {
        root_moves = all_legal;
    }

    // Order root moves for best alpha-beta efficiency
    if (!exact_all_root) {
        std::sort(root_moves.begin(), root_moves.end(), [&](const Move& a, const Move& b) {
            int32_t sa = solver.score_move_order(a, current_pos, last_type, lpos, UINT64_MAX);
            int32_t sb = solver.score_move_order(b, current_pos, last_type, lpos, UINT64_MAX);
            return sa > sb;
        });
    }

    const bool is_max = (current_pos == 0);
    const size_t nroot = root_moves.size();
    std::vector<int64_t> scores(nroot, 0);
    std::vector<int8_t> solved_flags(nroot, 0);

    int64_t best_val = is_max ? -INF_SCORE : INF_SCORE;
    size_t best_idx = 0;
    bool have_any = false;

    if (exact_all_root) {
        // PIMC mode: compute exact landlord_score for EVERY candidate root move
        for (size_t i = 0; i < nroot; ++i) {
            int64_t v = solver.eval_root_move_exact(
                root_moves[i], current_pos, last_type, last_rank, last_len, lpos,
                bomb_count, landlord_moves, peasant_moves
            );
            if (solver.aborted) break;
            scores[i] = v;
            solved_flags[i] = 1;
            if (!have_any || (is_max ? (v > best_val) : (v < best_val))) {
                best_val = v;
                best_idx = i;
                have_any = true;
            }
        }
    } else {
        // Full-root alpha-beta search: find exact best_action and landlord_score ASAP
        int64_t alpha = -INF_SCORE;
        int64_t beta = INF_SCORE;
        if (score_mode == 0) {
            alpha = -1;
            beta = 1;
        }
        for (size_t i = 0; i < nroot; ++i) {
            const Move& m = root_moves[i];
            int64_t v;
            bool is_exact = false;

            if (m.type != MT_PASS && m.ncards == solver.card_cnt[current_pos]) {
                int b_add = (m.type == MT_BOMB || m.type == MT_ROCKET) ? 1 : 0;
                v = solver.terminal_score(
                    current_pos, bomb_count + b_add,
                    landlord_moves + (is_max ? 1 : 0),
                    peasant_moves + (is_max ? 0 : 1)
                );
                is_exact = true;
            } else {
                // First move uses exact aspiration window; subsequent moves use alpha-beta window
                if (i == 0) {
                    v = solver.eval_root_move_exact(
                        m, current_pos, last_type, last_rank, last_len, lpos,
                        bomb_count, landlord_moves, peasant_moves
                    );
                    is_exact = !solver.aborted;
                } else {
                    int64_t a = is_max ? (best_val > -INF_SCORE ? best_val : alpha) : -INF_SCORE;
                    int64_t b = is_max ? INF_SCORE : (best_val < INF_SCORE ? best_val : beta);
                    if (score_mode == 0) {
                        a = -1;
                        b = 1;
                    }
                    if (m.type == MT_PASS) {
                        v = solver.alphabeta(
                            NEXT_POS[current_pos], last_type, last_rank, last_len, lpos,
                            bomb_count, landlord_moves, peasant_moves, a, b
                        );
                    } else {
                        int b_add = (m.type == MT_BOMB || m.type == MT_ROCKET) ? 1 : 0;
                        solver.apply_move_hand(current_pos, m.bits, m.ncards);
                        uint8_t nt = m.type, nr = m.rank, nl = m.len;
                        if (nt == MT_AIRPLANE_1 && nl >= 3) {
                            uint8_t mcnt[NUM_RANKS];
                            for (int r = 0; r < NUM_RANKS; ++r) mcnt[r] = static_cast<uint8_t>(bit_get(m.bits, r));
                            DetectedMove dm = detect_move_type(mcnt, m.ncards);
                            if (dm.type != MT_WRONG) {
                                nt = dm.type; nr = dm.rank; nl = dm.len;
                            }
                        }
                        v = solver.alphabeta(
                            NEXT_POS[current_pos], nt, nr, nl, static_cast<int8_t>(current_pos),
                            bomb_count + b_add,
                            landlord_moves + (is_max ? 1 : 0),
                            peasant_moves + (is_max ? 0 : 1),
                            a, b
                        );
                        solver.unapply_move_hand(current_pos, m.bits, m.ncards);
                    }
                    if (!solver.aborted) {
                        if (score_mode == 0) {
                            is_exact = true;
                        } else if (is_max) {
                            is_exact = (v > a);
                        } else {
                            is_exact = (v < b);
                        }
                    }
                }
            }

            if (solver.aborted) break;

            scores[i] = v;
            solved_flags[i] = is_exact ? 1 : 0;

            if (!have_any || (is_max ? (v > best_val) : (v < best_val))) {
                best_val = v;
                best_idx = i;
                have_any = true;
            }
            if (is_max) {
                if (best_val > alpha) alpha = best_val;
                if (score_mode == 0 && best_val == 1) {
                    // Landlord already has a forced win in WP mode -> exact optimal found!
                    break;
                }
            } else {
                if (best_val < beta) beta = best_val;
                if (score_mode == 0 && best_val == -1) {
                    // Peasants already have a forced win in WP mode -> exact optimal found!
                    break;
                }
            }
        }
    }

    const int fully_solved = (!solver.aborted && have_any) ? 1 : 0;

    // Populate best action outputs
    if (out_best_len && out_best_cards) {
        if (root_moves[best_idx].ncards > 0) {
            *out_best_len = unpack_move_cards(root_moves[best_idx].bits, out_best_cards);
        } else {
            *out_best_len = 0;
        }
    }
    if (out_best_score) {
        *out_best_score = have_any ? best_val : 0;
    }

    // Populate per-action scores
    int32_t report_n = static_cast<int32_t>(std::min<size_t>(nroot, act_cap > 0 ? static_cast<size_t>(act_cap) : 0));
    int32_t card_pos = 0;
    int32_t written_actions = 0;
    if (out_act_offsets && out_act_scores && out_act_solved && report_n > 0) {
        for (int32_t i = 0; i < report_n; ++i) {
            if (card_pos + root_moves[i].ncards > act_cards_cap) break;
            out_act_offsets[i] = card_pos;
            if (root_moves[i].ncards > 0 && out_act_cards) {
                card_pos += unpack_move_cards(root_moves[i].bits, out_act_cards + card_pos);
            }
            out_act_scores[i] = scores[i];
            out_act_solved[i] = solved_flags[i];
            ++written_actions;
        }
        out_act_offsets[written_actions] = card_pos;
    } else if (out_act_offsets && act_cap >= 0) {
        out_act_offsets[0] = 0;
    }
    if (out_num_actions) *out_num_actions = written_actions;
    if (out_nodes_searched) *out_nodes_searched = solver.nodes;

    const auto t1 = std::chrono::steady_clock::now();
    if (out_elapsed_ms) {
        *out_elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    return fully_solved;
}

int solve_endgame_value_batch_c(
    const uint8_t* hands,       // (n_games, 3, 15)
    const uint8_t* lasts,       // (n_games, 15)
    const int32_t* last_seats,  // (n_games,), -1 for none
    const int32_t* bombs,       // (n_games,)
    const int32_t* lmoves,      // (n_games,)
    const int32_t* pmoves,      // (n_games,)
    int32_t current_pos,
    int32_t n_games,
    int32_t max_multiplier,
    int64_t max_nodes,
    int32_t time_limit_ms,
    int64_t* out_scores,        // (n_games,)
    int8_t* out_solved          // (n_games,)
) {
    using namespace ddz;
    if (!hands || !lasts || !last_seats || !bombs || !lmoves || !pmoves || !out_scores || !out_solved) {
        return -1;
    }
    if (current_pos < 0 || current_pos > 2 || n_games < 0) return -1;

    int32_t solved_count = 0;
    for (int32_t g = 0; g < n_games; ++g) {
        out_scores[g] = 0;
        out_solved[g] = 0;

        uint8_t init_hand[3][NUM_RANKS];
        uint8_t init_cnt[3] = {0, 0, 0};
        bool ok = true;
        const uint8_t* gh = hands + static_cast<size_t>(g) * 3 * NUM_RANKS;
        for (int p = 0; p < 3; ++p) {
            int s = 0;
            for (int r = 0; r < NUM_RANKS; ++r) {
                uint8_t c = gh[p * NUM_RANKS + r];
                int lim = r >= RANK_BJ ? 1 : 4;
                if (c > lim) { ok = false; break; }
                init_hand[p][r] = c;
                s += c;
            }
            if (!ok || s == 0) { ok = false; break; }
            init_cnt[p] = static_cast<uint8_t>(s);
        }
        if (!ok) continue;

        const uint8_t* gl = lasts + static_cast<size_t>(g) * NUM_RANKS;
        int last_len = 0;
        for (int r = 0; r < NUM_RANKS; ++r) {
            int lim = r >= RANK_BJ ? 1 : 4;
            if (gl[r] > lim) { ok = false; break; }
            last_len += gl[r];
        }
        if (!ok) continue;

        uint8_t last_type = MT_PASS, last_rank = 0, l_len = 0;
        int8_t last_pos = POS_NONE;
        if (last_len > 0) {
            DetectedMove dm = detect_move_type(gl, last_len);
            if (dm.type == MT_WRONG) continue;
            last_type = dm.type;
            last_rank = dm.rank;
            l_len = dm.len;
            int32_t ls = last_seats[g];
            if (ls >= 0 && ls <= 2) last_pos = static_cast<int8_t>(ls);
        }
        if (last_pos == current_pos) {
            last_type = MT_PASS;
            last_rank = 0;
            l_len = 0;
            last_pos = POS_NONE;
        }

        const int bc = bombs[g] >= 0 ? bombs[g] : 0;
        const int lm = lmoves[g] >= 0 ? lmoves[g] : 0;
        const int pm = pmoves[g] >= 0 ? pmoves[g] : 0;

        Solver solver(init_hand, init_cnt, 1, max_multiplier, /*score_mode=*/1, max_nodes, time_limit_ms);
        const int b_ll = static_cast<int>(solver.bombs_in_hand[0]);
        const int b_fm = static_cast<int>(solver.bombs_in_hand[1]) + static_cast<int>(solver.bombs_in_hand[2]);
        const int64_t min_pos = solver.terminal_score(0, bc, lm + 1, pm > 0 ? pm : 1);
        const int64_t max_pos = solver.terminal_score(0, bc + b_ll, lm + 1, pm);
        const int64_t max_neg = solver.terminal_score(1, bc, lm >= 2 ? lm : 2, pm + 1);
        const int64_t min_neg = solver.terminal_score(1, bc + b_fm, lm, pm + 1);

        int64_t v = solver.alphabeta(current_pos, last_type, last_rank, l_len, last_pos, bc, lm, pm, 0, 1);
        if (solver.aborted) continue;

        int64_t exact_v;
        if (v >= 1) {
            int64_t cur = v > min_pos ? v : min_pos;
            while (cur < max_pos) {
                int64_t v2 = solver.alphabeta(current_pos, last_type, last_rank, l_len, last_pos, bc, lm, pm, cur, cur + 1);
                if (solver.aborted) break;
                if (v2 <= cur) break;
                cur = v2;
            }
            exact_v = cur;
        } else {
            int64_t cur = v < max_neg ? v : max_neg;
            while (cur > min_neg) {
                int64_t v2 = solver.alphabeta(current_pos, last_type, last_rank, l_len, last_pos, bc, lm, pm, cur - 1, cur);
                if (solver.aborted) break;
                if (v2 >= cur) break;
                cur = v2;
            }
            exact_v = cur;
        }
        if (!solver.aborted) {
            out_scores[g] = exact_v;
            out_solved[g] = 1;
            ++solved_count;
        }
    }
    return solved_count;
}

static inline void write_therm4_f32(float* dst, int v) {
    dst[0] = (v >= 1) ? 1.0f : 0.0f;
    dst[1] = (v >= 2) ? 1.0f : 0.0f;
    dst[2] = (v >= 3) ? 1.0f : 0.0f;
    dst[3] = (v >= 4) ? 1.0f : 0.0f;
}

/**
 * Bit-exact zero-copy C++ feature encoder for `FastRolloutStudent` states.
 * Matches `encode_student_state_counts` in `doudizhu_ai/rollout_student.py` to 0.00e+00 (~6.7x faster).
 */
void encode_student_state_c(
    const int16_t* hand,       // (B, 15)
    const int16_t* played,     // (B, 3, 15)
    const int16_t* last,       // (B, 15)
    const int16_t* last_by,    // (B, 3, 15)
    const int16_t* seq15,      // (B, 15, 15)
    const int16_t* cards_left, // (B, 3)
    const int16_t* bombs,      // (B,)
    const int16_t* bottom,     // (B, 15) or nullptr
    int32_t B,
    float* out_rank,           // (B, 15, 66 or 70)
    float* out_global          // (B, 90 or 91)
) {
    static const int DECK_CNT[15] = {4,4,4,4,4,4,4,4,4,4,4,4,4,1,1};
    const bool use_bot = (bottom != nullptr);
    const int c_tot = use_bot ? 70 : 66;
    const int g_tot = use_bot ? 91 : 90;

    for (int b = 0; b < B; ++b) {
        const int16_t* h = hand + b * 15;
        const int16_t* p0 = played + b * 45;
        const int16_t* p1 = p0 + 15;
        const int16_t* p2 = p0 + 30;
        const int16_t* lm = last + b * 15;
        const int16_t* lb0 = last_by + b * 45;
        const int16_t* lb1 = lb0 + 15;
        const int16_t* lb2 = lb0 + 30;
        const int16_t* sq = seq15 + b * 225;
        const int16_t* bot = use_bot ? (bottom + b * 15) : nullptr;

        float* rbase = out_rank + static_cast<size_t>(b) * 15 * c_tot;
        int hand_sum = 0;
        int played_sum = 0;
        int last_sum = 0;
        int bot_sum = 0;

        for (int r = 0; r < 15; ++r) {
            int hv = h[r];
            int pv0 = p0[r], pv1 = p1[r], pv2 = p2[r];
            int ps = pv0 + pv1 + pv2;
            int ov = DECK_CNT[r] - hv - ps;
            if (ov < 0) ov = 0; else if (ov > 4) ov = 4;
            int lmv = lm[r];

            hand_sum += hv;
            played_sum += ps;
            last_sum += lmv;

            float* dst = rbase + r * c_tot;
            write_therm4_f32(dst + 0,  hv);
            write_therm4_f32(dst + 4,  ov);
            write_therm4_f32(dst + 8,  pv0);
            write_therm4_f32(dst + 12, pv1);
            write_therm4_f32(dst + 16, pv2);
            write_therm4_f32(dst + 20, lmv);
            write_therm4_f32(dst + 24, lb0[r]);
            write_therm4_f32(dst + 28, lb1[r]);
            write_therm4_f32(dst + 32, lb2[r]);

            for (int t = 0; t < 15; ++t) {
                int sv = sq[t * 15 + r];
                dst[36 + t] = static_cast<float>(sv) * 0.25f;
                dst[51 + t] = (sv > 0) ? 1.0f : 0.0f;
            }
            if (use_bot) {
                int bv = bot[r];
                if (bv < 0) bv = 0; else if (bv > 4) bv = 4;
                bot_sum += bv;
                write_therm4_f32(dst + 66, bv);
            }
        }

        float* g = out_global + static_cast<size_t>(b) * g_tot;
        std::memset(g, 0, sizeof(float) * g_tot);
        int cl0 = cards_left[b * 3 + 0];
        int cl1 = cards_left[b * 3 + 1];
        int cl2 = cards_left[b * 3 + 2];
        if (cl0 >= 1 && cl0 <= 20) g[0 + cl0 - 1] = 1.0f;
        if (cl1 >= 1 && cl1 <= 17) g[20 + cl1 - 1] = 1.0f;
        if (cl2 >= 1 && cl2 <= 17) g[37 + cl2 - 1] = 1.0f;
        g[54] = static_cast<float>(cl0) * 0.05f;
        g[55] = static_cast<float>(cl1) * 0.05f;
        g[56] = static_cast<float>(cl2) * 0.05f;
        int bm = bombs[b];
        if (bm > 14) bm = 14;
        if (bm >= 0) g[57 + bm] = 1.0f;
        g[72] = (last_sum == 0) ? 1.0f : 0.0f;
        for (int t = 0; t < 15; ++t) {
            int s = 0;
            const int16_t* row = sq + t * 15;
            for (int r = 0; r < 15; ++r) s += row[r];
            g[73 + t] = (s == 0) ? 1.0f : 0.0f;
        }
        g[88] = static_cast<float>(hand_sum) * 0.05f;
        g[89] = static_cast<float>(played_sum) / 54.0f;
        if (use_bot) g[90] = static_cast<float>(bot_sum) / 3.0f;
    }
}

/**
 * Bit-exact zero-copy C++ feature encoder for `FastRolloutStudent` actions.
 * Indexes `hands_q[owner[m]]` directly without Python array duplication.
 */
void encode_student_actions_c(
    const int16_t* hands_q, // (Q, 15)
    const int16_t* moves,   // (M, 15)
    const int64_t* owner,   // (M,)
    int32_t M,
    float* out_act          // (M, 117)
) {
    for (int m = 0; m < M; ++m) {
        const int16_t* h = hands_q + owner[m] * 15;
        const int16_t* mv = moves + m * 15;
        float* dst = out_act + static_cast<size_t>(m) * 117;

        int act_sum = 0, act_max = 0, after_sum = 0;
        int c1 = 0, c2 = 0, c3 = 0, c4 = 0;
        for (int r = 0; r < 13; ++r) {
            int v = mv[r];
            int a = h[r] - v;
            act_sum += v;
            if (v > act_max) act_max = v;
            after_sum += a;
            if (a == 1) ++c1; else if (a == 2) ++c2; else if (a == 3) ++c3; else if (a == 4) ++c4;
            write_therm4_f32(dst + r * 4, v);
            write_therm4_f32(dst + 54 + r * 4, a);
        }
        int v13 = mv[13], v14 = mv[14];
        int a13 = h[13] - v13, a14 = h[14] - v14;
        act_sum += v13 + v14;
        if (v13 > act_max) act_max = v13;
        if (v14 > act_max) act_max = v14;
        after_sum += a13 + a14;
        if (a13 == 1) ++c1; else if (a13 == 2) ++c2; else if (a13 == 3) ++c3; else if (a13 == 4) ++c4;
        if (a14 == 1) ++c1; else if (a14 == 2) ++c2; else if (a14 == 3) ++c3; else if (a14 == 4) ++c4;
        dst[52] = static_cast<float>(v13);
        dst[53] = static_cast<float>(v14);
        dst[106] = static_cast<float>(a13);
        dst[107] = static_cast<float>(a14);

        bool is_bomb = ((act_sum == 4 && act_max == 4) || (act_sum == 2 && v13 > 0 && v14 > 0));
        dst[108] = static_cast<float>(act_sum) * 0.05f;
        dst[109] = (act_sum == 0) ? 1.0f : 0.0f;
        dst[110] = is_bomb ? 1.0f : 0.0f;
        dst[111] = static_cast<float>(after_sum) * 0.05f;
        dst[112] = static_cast<float>(c1) / 15.0f;
        dst[113] = static_cast<float>(c2) / 10.0f;
        dst[114] = static_cast<float>(c3) / 6.0f;
        dst[115] = static_cast<float>(c4) / 4.0f;
        dst[116] = (a13 > 0 && a14 > 0) ? 1.0f : 0.0f;
    }
}

} // extern "C"
