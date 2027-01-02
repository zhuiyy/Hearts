// Rollout kernel for standard four-player Hearts. CDHS, each suit 2..A.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>
using namespace std;
using U = uint64_t;
using Rand = mt19937_64;
constexpr U bit(int c) { return U(1) << c; }
constexpr U suit(int s) { return U(8191) << (s * 13); }
constexpr U ALL = bit(52) - 1, H = suit(2), Q = bit(49), S = suit(3);
inline int pop(U x) { return __builtin_popcountll(x); }
inline int first(U x) { return __builtin_ctzll(x); }
inline double coin(Rand &rng) { return (rng() >> 11) * 0x1.0p-53; }
constexpr int D = 64;
struct State {
    U hand[4] = {}, played = 0;
    int points[4] = {}, seat = 0, n = 0, lead = -1, high = -1, owner = -1, pot = 0;
    U legal() const {
        U h = hand[seat];
        if (!played) return 1;
        if (n == 0) return (!(played & H) && (h & ~H)) ? h & ~H : h;
        if (h & suit(lead)) return h & suit(lead);
        if (pop(played) < 4 && (h & ~(H | Q))) return h & ~(H | Q);
        return h;
    }
    void play(int c) {
        int s = c / 13;
        hand[seat] ^= bit(c);
        played |= bit(c);
        if (!n) {
            lead = s;
            high = -1;
        }
        if (s == lead && c > high) {
            owner = seat;
            high = c;
        }
        pot += int(s == 2) + 13 * int(c == 49);
        seat = (seat + 1) % 4;
        if (++n == 4) {
            points[owner] += pot;
            seat = owner;
            n = pot = 0;
            lead = high = -1;
        }
    }
};
// A separate learned scoring function for passing, leading, following and discarding.
// Features contain no other hand and no rules about preferred moves.
inline int describe(const State &st, int c, U hand, bool pass, double *f) {
    int s = c / 13;
    U same = suit(s), mine = hand & same, other = same & ~(hand | st.played);
    int below = pop(other & (bit(c) - 1)), above = pop(other) - below;
    double rank = (c % 13) / 12., danger = double(below) / (1 + below + above);
    bool queen = (c == 49), spade = s == 3, outstanding = !(st.played & Q);
    f[0] = rank;
    f[1] = queen;
    f[2] = s == 2;
    f[3] = spade && outstanding;
    f[4] = pop(mine) * .2;
    f[5] = pop(mine) == 1;
    f[6] = danger;
    f[7] = above == 0;
    f[8] = below == 0;
    f[9] = (c > 49 && outstanding);
    f[10] = (hand & Q) && spade;
    f[11] = pop(mine & (bit(c) - 1)) * .2;
    f[12] = below * .12;
    f[13] = above * .12;
    f[14] = below > 0 && above == 0;
    f[15] = (s == 2) * rank;
    if (pass) return 0;
    if (!st.n) return 16;
    if (st.lead != s) return 48;
    bool take = c > st.high;
    f[2] = take;
    f[3] = take * (st.pot > 0);
    f[4] = take * (st.pot >= 13);
    f[5] = take && st.n == 3;
    f[8] = take && spade && outstanding;
    f[10] = take && s == 2;
    f[11] = take * rank;
    f[12] = take && st.n == 3 && st.pot == 0;
    f[13] = take && pop(st.played) < 4;
    f[14] = queen && take;
    f[15] = take && (st.n == 2);
    return 32;
}
int pick(const State &st, U legal, U hand, bool pass, const double *w, double u, double temp) {
    if (!(legal & (legal - 1))) return first(legal);
    double f[13][16], p[13], mx = -1e100, sum = 0;
    int ids[13], count = 0, k = 0;
    for (U m = legal; m; m &= m - 1) {
        int c = first(m);
        ids[count] = c;
        k = describe(st, c, hand, pass, f[count]);
        double v = 0;
        for (int j = 0; j < 16; j++)
            v += w[k + j] * f[count][j];
        p[count++] = v;
        mx = max(mx, v);
    }
    for (int i = 0; i < count; i++)
        sum += p[i] = exp((p[i] - mx) / temp);
    int a = 0;
    u *= sum;
    while (a + 1 < count && (u -= p[a]) > 0)
        a++;
    return ids[a];
}
inline int choose_settlement(const int *scores, int me) {
    int best = 10000, worst = -10000;
    for (int i = 0; i < 4; i++)
        if (i != me) {
            best = min(best, scores[i]);
            worst = max(worst, scores[i]);
        }
    return worst >= 74 && scores[me] <= best + 26;
}
inline void settle(const State &st, int *sc) {
    for (int i = 0; i < 4; i++)
        if (st.points[i] == 26) {
            int add = choose_settlement(sc, i) * 26;
            for (int j = 0; j < 4; j++)
                sc[j] += add - 26 * (i == j);
            return;
        }
    for (int i = 0; i < 4; i++)
        sc[i] += st.points[i];
}
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

// Conditional action probabilities under a fixed unmodified rollout policy.
double chance(const State &b, U choices, U hand, bool passing, const double *w, int card) {
    double value[13], chosen = 0, mx = -1e100, sum = 0;
    int n = 0;
    for (U m = choices; m; m &= m - 1) {
        double f[16], v = 0;
        int c = first(m), k = describe(b, c, hand, passing, f);
        for (int i = 0; i < 16; i++)
            v += w[k + i] * f[i];
        if (c == card) chosen = v;
        value[n++] = v;
        mx = max(mx, v);
    }
    for (int i = 0; i < n; i++)
        sum += exp(value[i] - mx);
    return exp(chosen - mx) / sum;
}

// Continuations use policies whose inputs are each seat's own hand and the public board.
struct Scenario {
    const double *policy[4];
    double noise[13][4], t[4];
    Scenario(Rand &rng, const double *w, int me) {
        for (int i = 0; i < 4; i++) {
            policy[i] = w + D * ((i == me ? 0 : 4) + (rng() % 4));
            t[i] = (i == me ? .32 : .35 + .75 * coin(rng));
            for (auto &row : noise)
                row[i] = coin(rng);
        }
    }
    void finish(State &b) const {
        while (b.played != ALL) {
            int s = b.seat;
            b.play(pick(b, b.legal(), b.hand[s], false, policy[s], noise[pop(b.played) / 4][s], t[s]));
        }
    }
};
using Score = array<int, 4>;
struct Future {
    struct Step {
        Score delta;
        int moon;
    };
    vector<Step> steps;
    void generate(const int *scores, Rand &rng, const double *w, int dir, int me) {
        // A current hand can subtract at most 26. Generate until even that
        // branch ends. A moon that closes the match is handled in equity().
        Score running{};
        for (int k = 0;; k++) {
            int deck[52];
            for (int j = 0; j < 52; j++)
                deck[j] = j;
            shuffle(deck, deck + 52, rng);
            State b;
            for (int j = 0; j < 52; j++)
                b.hand[j % 4] |= bit(deck[j]);
            Scenario scene(rng, w, me);
            int d = (dir + k + 1) % 4;
            d = d == 2 ? 3 : d == 3 ? 2 : d;
            if (d) {
                U out[4] = {};
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 3; j++) {
                        U h = b.hand[i] ^ out[i];
                        out[i] |= bit(pick(b, h, h, true, scene.policy[i], coin(rng), .8));
                    }
                for (int i = 0; i < 4; i++)
                    b.hand[i] = (b.hand[i] ^ out[i]) | out[(i + 4 - d) % 4];
            }
            while (!(b.hand[b.seat] & 1))
                b.seat++;
            scene.finish(b);
            const auto &points = b.points;
            bool stop = false;
            int moon = -1;
            for (int i = 0; i < 4; i++) {
                if (points[i] == 26) moon = i;
                running[i] += points[i] == 26 ? -26 : points[i];
                if (scores[i] + running[i] >= 126) stop = true;
            }
            steps.push_back({running, moon});
            if (stop) break;
        }
    }
    double equity(const int *sc, int me) const {
        for (const auto &step : steps) {
            const Score &d = step.delta;
            int end[4] = {sc[0] + d[0], sc[1] + d[1], sc[2] + d[2], sc[3] + d[3]};
            int worst = *max_element(end, end + 4);
            // Adding 26 to the other seats shifts all four scores by 26
            // compared to self-subtraction, leaving rankings identical.
            if (worst < 100 &&
                !(step.moon >= 0 && worst >= 74 && end[step.moon] == *min_element(end, end + 4)))
                continue;
            int best = *min_element(end, end + 4);
            return double(end[me] == best) / count(end, end + 4, best);
        }
        return NAN; // unreachable: generate() covered every starting score
    }
};

double pass_chance(const State &b, U hand, U out, const double *w) {
    if (!out) return 1.;
    double p = 0;
    for (U m = out; m; m &= m - 1) {
        int c = first(m);
        p += chance(b, hand, hand, true, w, c) * pass_chance(b, hand ^ bit(c), out ^ bit(c), w);
    }
    return p;
}
void reference_probs(const State &root, int me, bool pass, const U *actions, int n, const double *ref,
                     double *out) {
    U choices = 0, hand = root.hand[me];
    for (int a = 0; a < n; a++)
        choices |= actions[a];
    for (int a = 0; a < n; a++) {
        double p = 0;
        for (int k = 0; k < 4; k++) {
            const double *w = ref + D * k;
            p += .25 * (pass ? pass_chance(root, hand, actions[a], w)
                             : chance(root, choices, hand, false, w, first(actions[a])));
        }
        out[a] = p;
    }
}
API void search(const double *w, const signed char *owners, int worlds, const int *meta, const U *actions,
                int count, U seed, double *out, double *reference) {
    Rand rng(seed);
    const int me = meta[0], dir = meta[1];
    const int *scores = meta + 2;
    Future futures[96];
    for (auto &fut : futures)
        fut.generate(scores, rng, w, dir, me);
    for (int idx = 0; idx < worlds; idx++) {
        State root;
        for (int j = 0; j < 52; j++) {
            int seat = owners[52 * idx + j];
            if (seat < 0)
                root.played |= bit(j);
            else
                root.hand[seat] |= bit(j);
        }
        for (int i = 0; i < 4; i++)
            root.points[i] = meta[6 + i];
        root.seat = me;
        root.n = meta[10];
        root.lead = meta[11];
        root.high = meta[12];
        root.owner = meta[13];
        root.pot = meta[14];
        if (idx == 0) reference_probs(root, me, meta[15], actions, count, w + 4 * D, reference);
        Scenario scene(rng, w, me);
        int offset = dir == 2 ? 3 : dir == 3 ? 2 : dir;
        U pass[4] = {};
        if (meta[15])
            for (int i = 0; i < 4; i++)
                if (i != me)
                    for (int j = 0; j < 3; j++) {
                        U h = root.hand[i] ^ pass[i];
                        pass[i] |= bit(pick(root, h, h, true, scene.policy[i], coin(rng), .85));
                    }
        for (int a = 0; a < count; a++) {
            State b = root;
            if (meta[15]) {
                pass[me] = actions[a];
                b.seat = 0;
                for (int i = 0; i < 4; i++)
                    b.hand[i] = (root.hand[i] ^ pass[i]) | pass[(i + 4 - offset) % 4];
                while (!(b.hand[b.seat] & 1))
                    b.seat++;
            } else
                b.play(first(actions[a]));
            scene.finish(b);
            int sc[4];
            copy(scores, scores + 4, sc);
            settle(b, sc);
            int best = *min_element(sc, sc + 4), worst = *max_element(sc, sc + 4);
            double eq = 0;
            if (worst >= 100)
                eq = double(sc[me] == best) / std::count(sc, sc + 4, best);
            else
                for (int j = 0; j < 16; j++)
                    eq += futures[(idx * 17 + j) % 96].equity(sc, me) / 16;
            double rel = 0;
            for (int i = 0; i < 4; i++)
                rel += .25 * (sc[i] - scores[i]);
            rel -= sc[me] - scores[me];
            out[(a * worlds + idx) * 2] = eq;
            out[(a * worlds + idx) * 2 + 1] = rel;
        }
    }
}
API void pass_candidates(const double *w, U hand, U seed, U *output, int count) {
    Rand rng(seed);
    State st;
    for (int k = 0; k < count; k++) {
        U h = hand;
        for (int j = 0; j < 3; j++)
            h ^= bit(pick(st, h, h, true, w + 64 * (k % 4), coin(rng), .45 + 3 * coin(rng)));
        output[k] = h ^ hand;
    }
}
