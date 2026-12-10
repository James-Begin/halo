// Byte-level BPE for raw-document bakes (byte_level_bpe.py): the Tekken split regex of Mistral and Nemotron
// tokenizer.json files, the o200k one of gpt-oss and its kin or Qwen's, an optional NFC normalizer, ByteLevel without
// its own regex, optional ignore_merges, and added tokens matched leftmost-longest before the split, as Hugging Face
// Tokenizers does. It also encodes SentencePiece-style BPE files (Gemma): spaces replaced by U+2581, no split, raw
// UTF-8 vocabulary with byte fallback. Plain C and pthreads, compiled at import.
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif

#include "unicode_classes.h"

// ---------------------------------------------------------------- character classes
enum { C_LU = 1, C_LL = 2, C_LT = 4, C_LM = 8, C_LO = 16, C_M = 32, C_N = 64, C_WS = 128 };
#define C_L (C_LU | C_LL | C_LT | C_LM | C_LO)
#define C_U (C_LU | C_LT | C_LM | C_LO | C_M)  // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
#define C_W (C_LL | C_LM | C_LO | C_M)         // [\p{Ll}\p{Lm}\p{Lo}\p{M}]
#define F_CRLF 0x100
#define F_SPACE 0x200
#define F_SLASH 0x400
#define F_APOS 0x800
// Bits 12-14: which letter of a contraction suffix ('s|'t|'re|'ve|'m|'ll|'d, any case) a char can be.
enum { K_STMD = 1, K_R, K_E, K_V, K_L };
enum { SPLIT_TEKKEN, SPLIT_O200K, SPLIT_QWEN, SPLIT_NONE };  // SPLIT_NONE: SentencePiece-style
#define KIND(fl) ((fl) >> 12 & 7)
enum { A_UP = 1, A_LO = 2, A_DIG = 4, A_WS = 8, A_CRLF = 16, A_PUNCT = 32, A_HI = 64 };
#define A_LET (A_UP | A_LO)

static uint8_t g_bmp[65536];  // classes of the Basic Multilingual Plane
static uint8_t g_asc[256];    // ASCII byte classes; A_HI for any byte of a multi-byte character
static int16_t g_inv[324];    // byte-level alphabet code point -> byte, -1 outside it
static uint8_t g_kind[128];   // ASCII char -> its contraction letter kind
static uint8_t g_ccc[65536];  // canonical combining classes of the Basic Multilingual Plane
static uint8_t g_unsafe[8192];  // bit per BMP code point that fails NFC's quick check
static pthread_once_t g_once = PTHREAD_ONCE_INIT;

static uint8_t class_slow(uint32_t cp) {
    int lo = 0, hi = UNICODE_CLASS_RANGES - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) / 2;
        if (UNICODE_CLASSES[mid][0] <= cp) lo = mid; else hi = mid - 1;
    }
    return (uint8_t)UNICODE_CLASSES[lo][2];
}
static inline uint8_t class_of(uint32_t cp) { return cp < 65536 ? g_bmp[cp] : class_slow(cp); }

static uint8_t ccc_slow(uint32_t cp) {
    int lo = 0, hi = UNICODE_CCC_COUNT - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        if (UNICODE_CCC[mid][0] == cp) return (uint8_t)UNICODE_CCC[mid][1];
        if (UNICODE_CCC[mid][0] < cp) lo = mid + 1; else hi = mid - 1;
    }
    return 0;
}
static int unsafe_slow(uint32_t cp) {
    int lo = 0, hi = UNICODE_NFC_UNSAFE_COUNT - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        if (cp < UNICODE_NFC_UNSAFE[mid][0]) hi = mid - 1;
        else if (cp > UNICODE_NFC_UNSAFE[mid][1]) lo = mid + 1;
        else return 1;
    }
    return 0;
}
static inline uint8_t ccc_of(uint32_t cp) { return cp < 65536 ? g_ccc[cp] : ccc_slow(cp); }
static inline int unsafe_of(uint32_t cp) { return cp < 65536 ? g_unsafe[cp >> 3] >> (cp & 7) & 1 : unsafe_slow(cp); }

static void init_tables(void) {
    for (uint32_t cp = 0; cp < 65536; ++cp) {
        g_bmp[cp] = class_slow(cp); g_ccc[cp] = ccc_slow(cp);
        if (unsafe_slow(cp)) g_unsafe[cp >> 3] |= (uint8_t)(1 << (cp & 7));
    }
    for (int c = 0; c < 256; ++c) {
        if (c >= 128) { g_asc[c] = A_HI; continue; }
        uint8_t k = g_bmp[c], f = 0;
        if (k & C_LU) f |= A_UP;
        if (k & C_LL) f |= A_LO;
        if (k & C_N) f |= A_DIG;
        if (k & C_WS) f |= A_WS;
        if (c == '\r' || c == '\n') f |= A_CRLF;
        if (!(k & (C_WS | C_L | C_N))) f |= A_PUNCT;
        g_asc[c] = f;
    }
    const char* kinds[] = {"stmd", "r", "e", "v", "l"};
    for (int k = 0; k < 5; ++k)
        for (const char* c = kinds[k]; *c; ++c) g_kind[(int)*c] = g_kind[*c - 32] = (uint8_t)(k + 1);
    // GPT-2's bytes_to_unicode: printable Latin-1 bytes spell themselves, the rest take code points from 256 up.
    for (int i = 0; i < 324; ++i) g_inv[i] = -1;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        int keep = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        g_inv[keep ? b : 256 + n++] = (int16_t)b;
    }
}

// ---------------------------------------------------------------- hashing and tables
static inline uint64_t hash_bytes(const uint8_t* p, size_t n) {
    uint64_t h = 1469598103934665603ull ^ n;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) { uint64_t w; memcpy(&w, p + i, 8); h = (h ^ w) * 0x100000001b3ull; h ^= h >> 32; }
    for (; i < n; ++i) h = (h ^ p[i]) * 1099511628211ull;
    h ^= h >> 29; h *= 0xbf58476d1ce4e5b9ull; h ^= h >> 32;
    return h;
}
static inline uint64_t mix(uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ull; x ^= x >> 33;
    return x;
}
// Up to 8 bytes as one little-endian word; reads 8 bytes when at least 8 are readable.
static inline uint64_t pack8(const uint8_t* p, size_t m, size_t avail) {
    uint64_t k = 0;
    if (avail >= 8) { memcpy(&k, p, 8); return m == 8 ? k : k & ((1ull << (8 * m)) - 1); }
    for (size_t i = 0; i < m; ++i) k |= (uint64_t)p[i] << (8 * i);
    return k;
}

static inline uint32_t utf8_at(const uint8_t* s, size_t len, size_t i, size_t* l) {
    uint32_t c = s[i];
    size_t m = c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
    if (i + m > len) m = 1;
    if (m == 2) c = (c & 31) << 6 | (s[i + 1] & 63);
    else if (m == 3) c = (c & 15) << 12 | (s[i + 1] & 63) << 6 | (s[i + 2] & 63);
    else if (m == 4) c = (c & 7) << 18 | (s[i + 1] & 63) << 12 | (s[i + 2] & 63) << 6 | (s[i + 3] & 63);
    *l = m;
    return c;
}
// U+2581 LOWER ONE EIGHTH BLOCK, SentencePiece's space, at p.
static inline int is_lower_block(const uint8_t* p) { return p[0] == 0xE2 && p[1] == 0x96 && p[2] == 0x81; }
// Whether a SentencePiece entry holds a byte fallback name such as <0x0A>: merges of those build no text substring.
static int has_fallback_name(const uint8_t* k, size_t n) {
    for (size_t q = 0; q + 3 <= n; ++q) if (!memcmp(k + q, "<0x", 3)) return 1;
    return 0;
}

typedef struct { uint8_t* p; size_t n, cap; } Buf;
static inline void bput(Buf* b, const void* s, size_t n) {
    if (!n) return;
    if (b->n + n > b->cap) {
        b->cap = (b->n + n) * 2 + 64;
        uint8_t* next = (uint8_t*)realloc(b->p, b->cap);
        if (!next) abort();
        b->p = next;
    }
    memcpy(b->p + b->n, s, n); b->n += n;
}
static inline void bchar(Buf* b, uint8_t c) { bput(b, &c, 1); }

// Bytes -> id over an arena; one 32-byte slot per entry, keys of up to 23 bytes inline.
typedef struct { uint32_t hlo; int32_t id; uint8_t len; uint8_t key[23]; } VSlot;
typedef struct { Buf arena; uint32_t *off, *len; VSlot* slots; size_t mask; } Table;

static inline int32_t table_find(const Table* t, const uint8_t* p, size_t n) {
    uint64_t h = hash_bytes(p, n); uint32_t hlo = (uint32_t)(h >> 40) | 1;
    for (size_t i = h & t->mask;; i = (i + 1) & t->mask) {
        const VSlot* s = &t->slots[i];
        if (!s->hlo) return -1;
        if (s->hlo != hlo) continue;
        if (n <= 23 ? (s->len == n && !memcmp(s->key, p, n))
                    : (s->len == 255 && t->len[s->id] == n && !memcmp(t->arena.p + t->off[s->id], p, n)))
            return s->id;
    }
}
// Zeroed memory for a large table, from its own mapping on 2 MB boundaries advised as huge pages: in 4 KB pages the
// first touches of a fresh process fault thousands of times. huge_free takes the same size.
static void* huge_zalloc(size_t bytes) {
    size_t huge = 2u << 20, len = (bytes + 4095) & ~(size_t)4095;
    uint8_t* map = mmap(0, len + huge, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (map == MAP_FAILED) abort();
    uint8_t* a = (uint8_t*)(((uintptr_t)map + huge - 1) & ~(uintptr_t)(huge - 1));
    if (a > map) munmap(map, (size_t)(a - map));
    if (map + huge > a) munmap(a + len, (size_t)(map + huge - a));
#ifdef MADV_HUGEPAGE
    madvise(a, len, MADV_HUGEPAGE);
#endif
    return a;
}
static void huge_free(void* p, size_t bytes) { if (p) munmap(p, (bytes + 4095) & ~(size_t)4095); }

// Entries (id, offset, length) into t->arena; ids may repeat a key only once (the first wins).
static void table_build(Table* t, uint32_t max_id, const uint32_t* ids, size_t count, const uint32_t* offs, const uint32_t* lens) {
    t->off = (uint32_t*)calloc(max_id + 1, 4); t->len = (uint32_t*)calloc(max_id + 1, 4);
    size_t cap = 16; while (cap < count * 2) cap <<= 1;
    t->slots = (VSlot*)huge_zalloc(cap * sizeof(VSlot)); t->mask = cap - 1;
    for (size_t i = 0; i < count; ++i) {
        const uint8_t* k = t->arena.p + offs[i];
        if (table_find(t, k, lens[i]) >= 0) continue;
        t->off[ids[i]] = offs[i]; t->len[ids[i]] = lens[i];
        uint64_t h = hash_bytes(k, lens[i]);
        for (size_t j = h & t->mask;; j = (j + 1) & t->mask)
            if (!t->slots[j].hlo) {
                VSlot* s = &t->slots[j];
                s->hlo = (uint32_t)(h >> 40) | 1; s->id = (int32_t)ids[i];
                if (lens[i] <= 23) { s->len = (uint8_t)lens[i]; memcpy(s->key, k, lens[i]); } else s->len = 255;
                break;
            }
    }
}

typedef struct { uint64_t key; uint32_t len; int32_t id; } ShortSlot;  // vocab entries of up to 8 bytes
#define PIECE_BITS 18  // pieces of up to 16 bytes with up to 3 ids, direct-mapped, one cache for all threads
// seq is odd while a thread writes the slot; a reader keeps what it read only if seq was even and unchanged around it.
typedef struct { uint64_t k0, k1; uint16_t seq; uint8_t len, n; int32_t tok[3]; } PieceSlot;
typedef struct { uint64_t key, val; } MergeSlot;  // (left + 1) << 32 | (right + 1) -> rank << 32 | merged id

typedef struct {
    Table vocab, special;
    ShortSlot* short_slots; size_t short_mask;
    MergeSlot* merges; size_t merge_mask;
    int32_t byte_id[256];
    int ignore_merges, split, nfc;
    uint8_t sp_first[256], sp_last[256], sp_pair[8192];
    size_t sp_min, sp_max;
    int sp_distinct; uint8_t sp_byte[2];
    long n_vocab, n_merges, n_unresolved, n_outside_alphabet, n_special;
    uint32_t max_id, max_len;   // the largest vocab id and entry length
    int64_t* merge_spans;       // per rank: start, end of its JSON entry from the merges array's '['
    int32_t* merge_result;      // per rank: the merged id, -1 when unresolved
    int64_t merges_close;       // offset of the merges array's ']'
    // SentencePiece-style: vocab entries with a U+2581 after another char, and that char's end in each.
    uint32_t* cross_ids; uint32_t* cross_at; int n_cross;
    long n_spm_unsafe;  // no U+2581 entry, or a spanning entry built from a byte fallback token: the split is unsound
    // Entries spanning a char boundary next to an ASCII non-letter, by the byte pair there; used when no merge builds
    // a byte fallback name.
    uint32_t *pair_start, *pair_ids, *pair_at; int fine_split;
    PieceSlot* pieces;   // shared by the threads of every call: per-thread copies would crowd each other out of L3
    void* workers[256];  // per-thread caches, kept across calls
    pthread_mutex_t lock;
} Tok;

static inline int32_t short_find(const Tok* t, uint64_t k, uint32_t m) {
    for (size_t i = mix(k ^ ((uint64_t)m << 59)) & t->short_mask;; i = (i + 1) & t->short_mask) {
        const ShortSlot* s = &t->short_slots[i];
        if (!s->len) return -1;
        if (s->key == k && s->len == m) return s->id;
    }
}
static inline int merge_find(const Tok* t, uint32_t a, uint32_t b, uint64_t* v) {
    uint64_t k = ((uint64_t)(a + 1) << 32) | (b + 1);
    for (size_t i = mix(k) & t->merge_mask;; i = (i + 1) & t->merge_mask) {
        if (!t->merges[i].key) return 0;
        if (t->merges[i].key == k) { *v = t->merges[i].val; return 1; }
    }
}

// ---------------------------------------------------------------- JSON strings
static inline int hex_digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}
static inline int parse_hex4(const char* p, uint32_t* out) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
        int d = hex_digit(p[i]);
        if (d < 0) return 0;
        v = (v << 4) | (uint32_t)d;
    }
    *out = v;
    return 1;
}
static void put_utf8(Buf* o, uint32_t c) {
    if (c < 0x80) bchar(o, (uint8_t)c);
    else if (c < 0x800) { bchar(o, 0xC0 | c >> 6); bchar(o, 0x80 | (c & 63)); }
    else if (c < 0x10000) { bchar(o, 0xE0 | c >> 12); bchar(o, 0x80 | (c >> 6 & 63)); bchar(o, 0x80 | (c & 63)); }
    else { bchar(o, 0xF0 | c >> 18); bchar(o, 0x80 | (c >> 12 & 63)); bchar(o, 0x80 | (c >> 6 & 63)); bchar(o, 0x80 | (c & 63)); }
}
// The JSON string at *pp (on its opening quote) into out, leaving *pp past the closing quote; 0 when the payload's
// terminating NUL comes first (a parse that started inside a string).
static int parse_string(const char** pp, Buf* out) {
    const char* p = *pp + 1; out->n = 0;
    for (;;) {
        const char* s = p;
        while (*p != '"' && *p != '\\' && *p) ++p;
        bput(out, s, p - s);
        if (*p == '"') { *pp = p + 1; return 1; }
        if (!*p || !p[1]) return 0;
        ++p; char e = *p++;
        switch (e) {
            case 'n': bchar(out, '\n'); break; case 't': bchar(out, '\t'); break; case 'r': bchar(out, '\r'); break;
            case 'b': bchar(out, '\b'); break; case 'f': bchar(out, '\f'); break;
            case 'u': {
                uint32_t c = 0;
                if (!p[0] || !p[1] || !p[2] || !p[3] || !parse_hex4(p, &c)) return 0;
                p += 4;
                if (c >= 0xD800 && c < 0xDC00 && p[0] == '\\' && p[1] == 'u' && p[2] && p[3] && p[4] && p[5]) {
                    uint32_t lo = 0;
                    if (!parse_hex4(p + 2, &lo) || lo < 0xDC00 || lo > 0xDFFF) return 0;
                    c = 0x10000 + ((c - 0xD800) << 10) + (lo - 0xDC00);
                    p += 6;
                }
                put_utf8(out, c); break;
            }
            default: bchar(out, (uint8_t)e);
        }
    }
}
static inline void skip_space(const char** p) { while (**p == ' ' || **p == '\n' || **p == '\r' || **p == '\t') ++*p; }

// A token spelled in the byte-level alphabet -> its raw bytes; 0 when a code point lies outside the alphabet.
static int to_raw(const Buf* key, Buf* raw) {
    raw->n = 0;
    const uint8_t* p = key->p; const uint8_t* e = p + key->n;
    while (p < e) {
        uint32_t c = *p;
        if (c < 0x80) p += 1;
        else if (c < 0xE0) { if (p + 2 > e) return 0; c = (c & 31) << 6 | (p[1] & 63); p += 2; }
        else if (c < 0xF0) { if (p + 3 > e) return 0; c = (c & 15) << 12 | (p[1] & 63) << 6 | (p[2] & 63); p += 3; }
        else { if (p + 4 > e) return 0; c = (c & 7) << 18 | (p[1] & 63) << 12 | (p[2] & 63) << 6 | (p[3] & 63); p += 4; }
        if (c >= 324 || g_inv[c] < 0) return 0;
        bchar(raw, (uint8_t)g_inv[c]);
    }
    return 1;
}

// One chunk of the merges array: the entries that start before stop (the array's end when stop is 0), with their JSON
// spans from the array's '[' and their ids, result -1 when unresolved.
#define MAX_LOAD_THREADS 16
typedef struct {
    const Tok* t; const char *merges, *begin, *stop, *next;
    size_t n, cap; int64_t* spans; int32_t *left, *right, *result;
    int bad;  // malformed, as a chunk that starts inside a string reads
} MergeChunk;

static int expect(const char** p, char c) {
    skip_space(p);
    if (**p != c) return 0;
    ++*p; skip_space(p);
    return 1;
}

static void* parse_merges(void* arg) {
    MergeChunk* c = (MergeChunk*)arg; const Tok* t = c->t;
    Buf a = {0}, b = {0}, ra = {0}, rb = {0}, ab = {0};
    const char* p = c->begin;
    while ((!c->stop || p < c->stop) && (*p == '[' || *p == '"')) {
        if (c->n == c->cap) {
            c->cap = c->cap * 2 + 4096;
            c->spans = realloc(c->spans, c->cap * 16); c->left = realloc(c->left, c->cap * 4);
            c->right = realloc(c->right, c->cap * 4); c->result = realloc(c->result, c->cap * 4);
        }
        size_t i = c->n++;
        c->spans[2 * i] = p - c->merges; c->result[i] = -1;
        int pair;
        if (*p == '[') {
            ++p; skip_space(&p);
            if (!(*p == '"' && parse_string(&p, &a) && expect(&p, ',') && *p == '"' && parse_string(&p, &b) && expect(&p, ']'))) {
                c->bad = 1; break;
            }
            pair = 1;
        } else {
            if (!parse_string(&p, &ab)) { c->bad = 1; break; }
            uint8_t* sp = memchr(ab.p, ' ', ab.n);
            if ((pair = sp != 0)) { a.n = 0; bput(&a, ab.p, sp - ab.p); b.n = 0; bput(&b, sp + 1, ab.n - (sp - ab.p) - 1); }
        }
        c->spans[2 * i + 1] = p - c->merges;
        skip_space(&p); if (*p == ',') { ++p; skip_space(&p); }
        if (!pair) continue;
        int ok = t->split == SPLIT_NONE ? (ra.n = 0, bput(&ra, a.p, a.n), rb.n = 0, bput(&rb, b.p, b.n), 1)
                                        : to_raw(&a, &ra) && to_raw(&b, &rb);
        int32_t ia = ok ? table_find(&t->vocab, ra.p, ra.n) : -1, ib = ok ? table_find(&t->vocab, rb.p, rb.n) : -1;
        ab.n = 0; bput(&ab, ra.p, ra.n); bput(&ab, rb.p, rb.n);
        int32_t im = ok ? table_find(&t->vocab, ab.p, ab.n) : -1;
        if (ia >= 0 && ib >= 0 && im >= 0) { c->left[i] = ia; c->right[i] = ib; c->result[i] = im; }
    }
    c->next = p;
    free(a.p); free(b.p); free(ra.p); free(rb.p); free(ab.p);
    return 0;
}

// The start of the first entry after the closing ']' (or '"') of one at or past p, or 0; a guess, since the bytes
// could sit inside a string: parse_merges proves it.
static const char* guess_entry(const char* p, const char* end, char open) {
    char close = open == '[' ? ']' : '"';
    while (p < end && (p = memchr(p, close, (size_t)(end - p)))) {
        const char* q = p + 1;
        if (expect(&q, ',') && *q == open) return q;
        ++p;
    }
    return 0;
}

// The merges array (on its '[') parsed in up to `threads` chunks that start at guessed entries; each chunk must end
// where the next one starts, or the whole array is parsed again on one thread. Merges insert in rank order, so the
// lowest rank of a pair wins.
static void load_merges(Tok* t, const char* merges, size_t vocab_count, int threads) {
    const char* first = merges + 1;
    skip_space(&first);
    const char* starts[MAX_LOAD_THREADS + 1];
    int n = 1;
    starts[0] = first;
    if (threads < 1) threads = 1;
    if (threads > MAX_LOAD_THREADS) threads = MAX_LOAD_THREADS;
    if (threads > 1 && (*first == '[' || *first == '"')) {
        size_t len = strlen(first);
        for (int k = 1; k < threads; ++k) {
            const char* q = guess_entry(first + len * k / threads, first + len, *first);
            if (q && q > starts[n - 1]) starts[n++] = q;
        }
    }
    MergeChunk c[MAX_LOAD_THREADS];
    pthread_t tid[MAX_LOAD_THREADS];
    memset(c, 0, sizeof(c));
    for (int i = 0; i < n; ++i) {
        c[i].t = t; c[i].merges = merges; c[i].begin = starts[i]; c[i].stop = i + 1 < n ? starts[i + 1] : 0;
    }
    for (int i = 1; i < n; ++i) pthread_create(&tid[i], 0, parse_merges, &c[i]);
    parse_merges(&c[0]);
    for (int i = 1; i < n; ++i) pthread_join(tid[i], 0);
    // A chunk that stops on the array's ']' ends it: starts guessed past it, in the rest of the file, are dropped.
    int ok = 1, used = n;
    for (int i = 0; i < n; ++i) {
        if (c[i].bad) { ok = 0; break; }
        if (*c[i].next == ']') { used = i + 1; break; }
        if (i + 1 == n || c[i].next != starts[i + 1]) { ok = 0; break; }
    }
    for (int i = used; i < n; ++i) { free(c[i].spans); free(c[i].left); free(c[i].right); free(c[i].result); }
    n = used;
    if (!ok) {
        for (int i = 1; i < n; ++i) { free(c[i].spans); free(c[i].left); free(c[i].right); free(c[i].result); }
        MergeChunk whole = {.t = t, .merges = merges, .begin = first, .spans = c[0].spans, .left = c[0].left,
                            .right = c[0].right, .result = c[0].result, .cap = c[0].cap};
        c[0] = whole; n = 1;
        parse_merges(&c[0]);
    }
    t->n_unresolved += c[n - 1].bad || *c[n - 1].next != ']';  // a malformed entry, or an element that is no merge, ends the parse early
    size_t total = 0;
    for (int i = 0; i < n; ++i) total += c[i].n;
    size_t need = vocab_count * 4;
    if (total * 2 > need) need = total * 2;
    size_t merge_cap = 16; while (merge_cap < need) merge_cap <<= 1;
    t->merges = huge_zalloc(merge_cap * sizeof(MergeSlot)); t->merge_mask = merge_cap - 1;
    t->merge_spans = malloc(total * 16 + 16); t->merge_result = malloc(total * 4 + 4);
    uint32_t rank = 0;
    for (int i = 0; i < n; ++i) {
        if (c[i].n) {
            memcpy(t->merge_spans + 2 * rank, c[i].spans, c[i].n * 16);
            memcpy(t->merge_result + rank, c[i].result, c[i].n * 4);
        }
        for (size_t e = 0; e < c[i].n; ++e, ++rank) {
            int32_t im = c[i].result[e];
            if (im < 0) { ++t->n_unresolved; continue; }
            uint64_t k = ((uint64_t)(c[i].left[e] + 1) << 32) | (uint32_t)(c[i].right[e] + 1);
            for (size_t j = mix(k) & t->merge_mask;; j = (j + 1) & t->merge_mask) {
                if (!t->merges[j].key) { t->merges[j].key = k; t->merges[j].val = ((uint64_t)rank << 32) | (uint32_t)im; break; }
                if (t->merges[j].key == k) break;  // the lowest rank wins
            }
        }
        free(c[i].spans); free(c[i].left); free(c[i].right); free(c[i].result);
    }
    t->n_merges = rank;
    t->merges_close = c[n - 1].next - merges;
}

// A text byte next to which the SentencePiece-style word may split: ASCII, not a letter.
static inline int cut_byte(uint8_t c) { return c < 0x80 && !((c | 32) >= 'a' && (c | 32) <= 'z'); }
#define PAIR_LIMIT 8  // a boundary whose byte pair more entries span stays whole

// Every char boundary inside a vocab entry with a cut_byte on either side, by the byte pair there (pair_start holds
// 65,537 offsets into pair_ids and pair_at). A merge that takes a byte fallback token builds a name such as <0x0A>;
// with none, every merge builds text, and none joins the two sides of a text boundary that no entry of its byte pair
// spans in place.
static void index_pair_spans(Tok* t) {
    t->fine_split = 1;
    for (long r = 0; r < t->n_merges && t->fine_split; ++r) {
        int32_t im = t->merge_result[r];
        if (im >= 0 && has_fallback_name(t->vocab.arena.p + t->vocab.off[im], t->vocab.len[im])) t->fine_split = 0;
    }
    uint32_t* start = t->pair_start = calloc(65537, 4);
    uint32_t* fill = 0;
    for (int pass = 0; pass < 2; ++pass) {
        for (uint32_t id = 0; id <= t->max_id; ++id) {
            if (!t->vocab.len[id]) continue;
            const uint8_t* k = t->vocab.arena.p + t->vocab.off[id];
            for (uint32_t j = 1; j < t->vocab.len[id]; ++j) {
                if ((k[j] & 0xC0) == 0x80 || !(cut_byte(k[j]) || cut_byte(k[j - 1]))) continue;
                unsigned b = (unsigned)k[j - 1] << 8 | k[j];
                if (!pass) { ++start[b + 1]; continue; }
                uint32_t e = fill[b]++;
                t->pair_ids[e] = id; t->pair_at[e] = j;
            }
        }
        if (pass) break;
        for (int b = 1; b <= 65536; ++b) start[b] += start[b - 1];
        t->pair_ids = malloc((size_t)start[65536] * 4 + 4); t->pair_at = malloc((size_t)start[65536] * 4 + 4);
        fill = malloc(65536 * 4); memcpy(fill, start, 65536 * 4);
    }
    free(fill);
}

// ---------------------------------------------------------------- load
// vocab: the model's "vocab" object (on its '{'); merges: its "merges" array (on its '['). Added tokens come as
// raw bytes back to back (special_offsets has special_count + 1 entries). The caller checks bpe_stat before use.
void* bpe_load(const char* vocab, const char* merges, int ignore_merges, int split, int nfc,
               const uint8_t* special_data, const int64_t* special_offsets, const int32_t* special_ids,
               int special_count, int threads) {
    if (!vocab || !merges || *vocab != '{' || *merges != '[' || special_count < 0) return 0;
    if (special_count > 0 && (!special_data || !special_offsets || !special_ids)) return 0;
    pthread_once(&g_once, init_tables);
    Tok* t = (Tok*)calloc(1, sizeof(Tok));
    if (!t) return 0;
    pthread_mutex_init(&t->lock, 0);
    t->ignore_merges = ignore_merges;
    t->split = split; t->nfc = nfc;
    Buf key = {0}, raw = {0};
    {
        uint32_t max_id = 0;
        uint32_t *ids = malloc((size_t)(special_count + 1) * 4), *offs = malloc((size_t)(special_count + 1) * 4), *lens = malloc((size_t)(special_count + 1) * 4);
        for (int i = 0; i < special_count; ++i) {
            if (special_ids[i] < 0 || special_ids[i] > (1 << 26) || special_offsets[i] < 0 || special_offsets[i + 1] < special_offsets[i]) {
                ++t->n_unresolved;
                continue;
            }
            const uint8_t* s = special_data + special_offsets[i];
            size_t n = (size_t)(special_offsets[i + 1] - special_offsets[i]);
            if (!n) continue;
            ids[t->n_special] = (uint32_t)special_ids[i]; offs[t->n_special] = (uint32_t)t->special.arena.n; lens[t->n_special] = (uint32_t)n;
            ++t->n_special;
            if ((uint32_t)special_ids[i] > max_id) max_id = (uint32_t)special_ids[i];
            bput(&t->special.arena, s, n);
            t->sp_first[s[0]] = 1; t->sp_last[s[n - 1]] = 1;
            if (n >= 2) { unsigned pq = s[0] << 8 | s[1]; t->sp_pair[pq >> 3] |= 1 << (pq & 7); }
            if (!t->sp_min || n < t->sp_min) t->sp_min = n;
            if (n > t->sp_max) t->sp_max = n;
        }
        table_build(&t->special, max_id, ids, (size_t)t->n_special, offs, lens);
        free(ids); free(offs); free(lens);
        for (int c = 0; c < 256; ++c)
            if (t->sp_first[c]) { if (t->sp_distinct < 2) t->sp_byte[t->sp_distinct] = (uint8_t)c; ++t->sp_distinct; }
    }
    const char* p = vocab + 1;
    skip_space(&p);
    size_t cap = 1 << 16, count = 0;
    uint32_t *offs = malloc(cap * 4), *lens = malloc(cap * 4), *ids = malloc(cap * 4);
    uint32_t max_id = 0;
    while (*p == '"') {
        if (!parse_string(&p, &key)) { ++t->n_unresolved; break; }
        skip_space(&p);
        if (*p != ':') { ++t->n_unresolved; break; }
        ++p; skip_space(&p);
        char* endptr = 0;
        long id = strtol(p, &endptr, 10);
        if (endptr == p || id < 0 || id > (1L << 26)) { ++t->n_unresolved; break; }
        p = endptr;
        if (split == SPLIT_NONE) { raw.n = 0; bput(&raw, key.p, key.n); }
        else if (!to_raw(&key, &raw)) { ++t->n_outside_alphabet; raw.n = 0; bput(&raw, key.p, key.n); }
        if (count == cap) { cap *= 2; offs = realloc(offs, cap * 4); lens = realloc(lens, cap * 4); ids = realloc(ids, cap * 4); }
        offs[count] = (uint32_t)t->vocab.arena.n; lens[count] = (uint32_t)raw.n; ids[count] = (uint32_t)id; ++count;
        if ((uint32_t)id > max_id) max_id = (uint32_t)id;
        if (raw.n > t->max_len) t->max_len = (uint32_t)raw.n;
        bput(&t->vocab.arena, raw.p, raw.n);
        skip_space(&p); if (*p == ',') { ++p; skip_space(&p); }
    }
    if (*p != '}' || (merges >= vocab && p >= merges)) ++t->n_unresolved;
    table_build(&t->vocab, max_id, ids, count, offs, lens);
    t->n_vocab = (long)count;
    t->max_id = max_id;
    size_t short_cap = 16; while (short_cap < count * 2) short_cap <<= 1;
    t->short_slots = (ShortSlot*)huge_zalloc(short_cap * sizeof(ShortSlot)); t->short_mask = short_cap - 1;
    for (size_t i = 0; i < count; ++i) {
        uint32_t m = lens[i];
        if (!m || m > 8) continue;
        uint64_t k = pack8(t->vocab.arena.p + offs[i], m, 0);
        for (size_t j = mix(k ^ ((uint64_t)m << 59)) & t->short_mask;; j = (j + 1) & t->short_mask)
            if (!t->short_slots[j].len) { t->short_slots[j].key = k; t->short_slots[j].len = m; t->short_slots[j].id = (int32_t)ids[i]; break; }
            else if (t->short_slots[j].key == k && t->short_slots[j].len == m) break;
    }
    free(offs); free(lens); free(ids);
    for (int b = 0; b < 256; ++b) {  // byte-level ids, or SentencePiece byte fallback tokens <0x00> to <0xFF>
        char name[8]; uint8_t c = (uint8_t)b;
        static const char hex[] = "0123456789ABCDEF";
        memcpy(name, "<0x", 3); name[3] = hex[b >> 4]; name[4] = hex[b & 15]; name[5] = '>';
        t->byte_id[b] = split == SPLIT_NONE ? table_find(&t->vocab, (const uint8_t*)name, 6) : table_find(&t->vocab, &c, 1);
    }
    if (split == SPLIT_NONE)  // entries a merge could build across the start of a U+2581 run
        for (uint32_t id = 0; id <= max_id; ++id) {
            uint32_t n = t->vocab.len[id];
            if (!n) continue;
            const uint8_t* k = t->vocab.arena.p + t->vocab.off[id];
            for (uint32_t j = 1; j + 3 <= n; ++j)
                if (is_lower_block(k + j) && !(j >= 3 && is_lower_block(k + j - 3))) {
                    t->cross_ids = realloc(t->cross_ids, (t->n_cross + 1) * 4); t->cross_at = realloc(t->cross_at, (t->n_cross + 1) * 4);
                    t->cross_ids[t->n_cross] = id; t->cross_at[t->n_cross] = j; ++t->n_cross;
                    t->n_spm_unsafe += has_fallback_name(k, n);
                }
        }
    if (split == SPLIT_NONE) t->n_spm_unsafe += table_find(&t->vocab, (const uint8_t*)"\xE2\x96\x81", 3) < 0;
    load_merges(t, merges, count, threads);
    if (split == SPLIT_NONE) index_pair_spans(t);
    free(key.p); free(raw.p);
    return t;
}

// 0 vocab entries, 1 merges, 2 merges whose parts or result are not in the vocab, 3 vocab entries outside the
// byte-level alphabet, 4 added tokens, 5 bytes with no vocab entry (no byte fallback token when SentencePiece-style),
// 6 vocab entries that span the start of a U+2581 run, 7 reasons the SentencePiece-style word split is unsound.
long bpe_stat(void* h, int which) {
    if (!h) return -1;
    Tok* t = (Tok*)h;
    switch (which) {
        case 0: return t->n_vocab; case 1: return t->n_merges; case 2: return t->n_unresolved;
        case 3: return t->n_outside_alphabet; case 4: return t->n_special; case 6: return t->n_cross; case 7: return t->n_spm_unsafe;
        default: { long m = 0; for (int b = 0; b < 256; ++b) m += t->byte_id[b] < 0; return m; }
    }
}

// ---------------------------------------------------------------- per-thread worker
typedef struct { int32_t* p; size_t n, cap; } I32;
static inline void ipush(I32* v, int32_t x) {
    if (v->n == v->cap) { v->cap = v->cap * 2 + 256; v->p = (int32_t*)realloc(v->p, v->cap * 4); }
    v->p[v->n++] = x;
}

#define WORD_BITS 18  // longer results, open addressing over arenas
typedef struct { uint64_t h; uint32_t koff, klen, ioff, ilen; } WordSlot;

typedef struct {
    const Tok* t;
    uint16_t* fl; uint32_t* off; size_t fcap;
    int32_t *ids, *nx, *pv; uint64_t* heap; size_t icap;
    PieceSlot* pieces;
    WordSlot* words; size_t words_used; Buf word_keys; I32 word_ids;
    uint32_t* cps; size_t cps_cap; Buf norm;  // a segment's code points and NFC bytes
    I32* out;
    uint32_t me, threads;  // this thread's index in the current call, and the call's thread count
} Worker;

// The caches sit in huge pages: in 4 KB pages a call's first window ran twice as slow.
#define WORKER_TABLES (sizeof(WordSlot) << WORD_BITS)
#define PIECE_TABLE (sizeof(PieceSlot) << PIECE_BITS)
static Worker* worker_new(const Tok* t) {
    Worker* w = (Worker*)calloc(1, sizeof(Worker));
    w->t = t;
    w->pieces = t->pieces;
    w->words = (WordSlot*)huge_zalloc(WORKER_TABLES);
    return w;
}
static void worker_free(Worker* w) {
    free(w->fl); free(w->off); free(w->ids); free(w->nx); free(w->pv); free(w->heap);
    huge_free(w->words, WORKER_TABLES); free(w->word_keys.p); free(w->word_ids.p); free(w->cps); free(w->norm.p); free(w);
}

static void heap_push(uint64_t* h, size_t* n, uint64_t x) {
    size_t i = (*n)++;
    while (i) { size_t p = (i - 1) / 2; if (h[p] <= x) break; h[i] = h[p]; i = p; }
    h[i] = x;
}
static uint64_t heap_pop(uint64_t* h, size_t* n) {
    uint64_t top = h[0], x = h[--*n];
    size_t i = 0;
    for (;;) {
        size_t c = 2 * i + 1;
        if (c >= *n) break;
        if (c + 1 < *n && h[c + 1] < h[c]) ++c;
        if (h[c] >= x) break;
        h[i] = h[c]; i = c;
    }
    h[i] = x;
    return top;
}
static void ensure_ids(Worker* w, size_t m) {
    if (m <= w->icap) return;
    w->icap = m * 2;
    w->ids = realloc(w->ids, w->icap * 4); w->nx = realloc(w->nx, w->icap * 4); w->pv = realloc(w->pv, w->icap * 4);
    w->heap = realloc(w->heap, w->icap * 2 * 8);
}

// Merges the byte ids of one piece, lowest rank first and leftmost among equals, appending the result to w->out.
static void merge_piece(Worker* w, const uint8_t* s, size_t m) {
    const Tok* t = w->t;
    ensure_ids(w, m + 1);
    int32_t* ids = w->ids;
    size_t n = 0;
    if (t->split == SPLIT_NONE)  // a vocab entry per char, else byte fallback tokens for its bytes
        for (size_t i = 0, l; i < m; i += l) {
            utf8_at(s, m, i, &l);
            int32_t id = short_find(t, pack8(s + i, l, m - i), (uint32_t)l);
            if (id >= 0) ids[n++] = id;
            else for (size_t k = 0; k < l; ++k) ids[n++] = t->byte_id[s[i + k]];
        }
    else for (size_t i = 0; i < m; ++i) { int32_t b = t->byte_id[s[i]]; if (b >= 0) ids[n++] = b; }
    uint64_t v;
    if (n <= 64) {  // the rank of every adjacent pair in an array; a merge refreshes its two neighbours
        uint64_t pr[64];
        for (size_t i = 0; i + 1 < n; ++i) pr[i] = merge_find(t, (uint32_t)ids[i], (uint32_t)ids[i + 1], &v) ? v : ~0ull;
        while (n > 1) {
            uint64_t best = pr[0]; size_t at = 0;
            for (size_t i = 1; i + 1 < n; ++i) if (pr[i] < best) { best = pr[i]; at = i; }
            if (best == ~0ull) break;
            ids[at] = (int32_t)(uint32_t)best;
            memmove(ids + at + 1, ids + at + 2, (n - at - 2) * 4);
            memmove(pr + at + 1, pr + at + 2, (n - at - 2) * 8);
            --n;
            if (at > 0) pr[at - 1] = merge_find(t, (uint32_t)ids[at - 1], (uint32_t)ids[at], &v) ? v : ~0ull;
            if (at + 1 < n) pr[at] = merge_find(t, (uint32_t)ids[at], (uint32_t)ids[at + 1], &v) ? v : ~0ull;
        }
        for (size_t i = 0; i < n; ++i) ipush(w->out, ids[i]);
        return;
    }
    int32_t *nx = w->nx, *pv = w->pv; uint64_t* h = w->heap; size_t hn = 0;  // a linked list and a heap
    for (size_t i = 0; i < n; ++i) { nx[i] = i + 1 < n ? (int32_t)(i + 1) : -1; pv[i] = (int32_t)i - 1; }
    for (size_t i = 0; i + 1 < n; ++i)
        if (merge_find(t, (uint32_t)ids[i], (uint32_t)ids[i + 1], &v)) heap_push(h, &hn, (v >> 32) << 32 | i);
    while (hn) {
        uint64_t top = heap_pop(h, &hn);
        uint32_t rank = (uint32_t)(top >> 32), pos = (uint32_t)top;
        if (ids[pos] < 0 || nx[pos] < 0) continue;
        if (!merge_find(t, (uint32_t)ids[pos], (uint32_t)ids[nx[pos]], &v) || (uint32_t)(v >> 32) != rank) continue;
        ids[pos] = (int32_t)(uint32_t)v;
        int32_t r = nx[pos];
        ids[r] = -1; nx[pos] = nx[r]; if (nx[r] >= 0) pv[nx[r]] = (int32_t)pos;
        if (pv[pos] >= 0 && merge_find(t, (uint32_t)ids[pv[pos]], (uint32_t)ids[pos], &v)) heap_push(h, &hn, (v >> 32) << 32 | (uint32_t)pv[pos]);
        if (nx[pos] >= 0 && merge_find(t, (uint32_t)ids[pos], (uint32_t)ids[nx[pos]], &v)) heap_push(h, &hn, (v >> 32) << 32 | pos);
    }
    for (int32_t i = 0; i >= 0 && (size_t)i < n; i = nx[i]) ipush(w->out, ids[i]);
}

// One piece without the piece cache: a whole-vocab hit under ignore_merges, else the word cache, else merging.
static void encode_piece_uncached(Worker* w, const uint8_t* s, size_t m, size_t avail) {
    const Tok* t = w->t;
    if (t->ignore_merges) {
        int32_t id = m <= 8 ? short_find(t, pack8(s, m, avail), (uint32_t)m) : table_find(&t->vocab, s, m);
        if (id >= 0) { ipush(w->out, id); return; }
    }
    const size_t mask = (1u << WORD_BITS) - 1;
    uint64_t hh = 0; size_t slot = 0; int cacheable = m <= 128;
    if (cacheable) {
        hh = hash_bytes(s, m) | 1;
        for (slot = hh & mask;; slot = (slot + 1) & mask) {
            WordSlot* e = &w->words[slot];
            if (!e->h) break;
            if (e->h == hh && e->klen == m && !memcmp(w->word_keys.p + e->koff, s, m)) {
                for (uint32_t i = 0; i < e->ilen; ++i) ipush(w->out, w->word_ids.p[e->ioff + i]);
                return;
            }
        }
    }
    size_t start = w->out->n;
    merge_piece(w, s, m);
    if (!cacheable) return;
    if (w->words_used * 2 > mask) {
        memset(w->words, 0, sizeof(WordSlot) << WORD_BITS); w->words_used = 0; w->word_keys.n = 0; w->word_ids.n = 0;
        for (slot = hh & mask; w->words[slot].h; slot = (slot + 1) & mask) {}
    }
    WordSlot* e = &w->words[slot];
    e->h = hh; e->koff = (uint32_t)w->word_keys.n; e->klen = (uint32_t)m; e->ioff = (uint32_t)w->word_ids.n;
    e->ilen = (uint32_t)(w->out->n - start);
    bput(&w->word_keys, s, m);
    for (size_t i = start; i < w->out->n; ++i) ipush(&w->word_ids, w->out->p[i]);
    ++w->words_used;
}

static inline void encode_piece(Worker* w, const uint8_t* s, size_t m, size_t avail) {
    if (!m) return;
    if (m > 16) { encode_piece_uncached(w, s, m, avail); return; }
    uint64_t k0, k1 = 0;
    if (m <= 8) k0 = pack8(s, m, avail);
    else { k0 = pack8(s, 8, avail); k1 = pack8(s + 8, m - 8, avail - 8); }
    PieceSlot* u = &w->pieces[((k0 ^ (k1 * 0xff51afd7ed558ccdull) ^ m) * 0x9E3779B97F4A7C15ull) >> (64 - PIECE_BITS)];
    I32* o = w->out;
    uint16_t seq = __atomic_load_n(&u->seq, __ATOMIC_ACQUIRE);
    if (!(seq & 1) && __atomic_load_n(&u->len, __ATOMIC_RELAXED) == m && __atomic_load_n(&u->k0, __ATOMIC_RELAXED) == k0 &&
        __atomic_load_n(&u->k1, __ATOMIC_RELAXED) == k1) {
        if (o->n + 3 > o->cap) { o->cap = o->cap * 2 + 256; o->p = (int32_t*)realloc(o->p, o->cap * 4); }
        uint8_t n = __atomic_load_n(&u->n, __ATOMIC_RELAXED);
        for (int i = 0; i < 3; ++i) o->p[o->n + i] = __atomic_load_n(&u->tok[i], __ATOMIC_RELAXED);
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        if (__atomic_load_n(&u->seq, __ATOMIC_RELAXED) == seq) { o->n += n; return; }
    }
    size_t start = o->n;
    encode_piece_uncached(w, s, m, avail);
    size_t n = w->out->n - start;
    // Each slot has one writer per call, so a write needs no lock: other threads' pieces wait in their word caches.
    if (n <= 3 && (size_t)(u - w->pieces) % w->threads == w->me) {
        __atomic_store_n(&u->seq, (uint16_t)(seq + 1), __ATOMIC_RELAXED);
        __atomic_thread_fence(__ATOMIC_RELEASE);
        __atomic_store_n(&u->k0, k0, __ATOMIC_RELAXED); __atomic_store_n(&u->k1, k1, __ATOMIC_RELAXED);
        __atomic_store_n(&u->len, (uint8_t)m, __ATOMIC_RELAXED); __atomic_store_n(&u->n, (uint8_t)n, __ATOMIC_RELAXED);
        for (size_t i = 0; i < 3; ++i) __atomic_store_n(&u->tok[i], i < n ? o->p[start + i] : 0, __ATOMIC_RELAXED);
        __atomic_store_n(&u->seq, (uint16_t)(seq + 2), __ATOMIC_RELEASE);
    }
}

// ---------------------------------------------------------------- the split regexes
// Tekken: [^\r\n\p{L}\p{N}]?[U]*[W]+ | [^\r\n\p{L}\p{N}]?[U]+[W]* | \p{N} | ' '?[^\s\p{L}\p{N}]+[\r\n/]*
//   | \s*[\r\n]+ | \s+(?!\S) | \s+
// with U = [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}] and W = [\p{Ll}\p{Lm}\p{Lo}\p{M}], leftmost-first with backtracking.
// o200k: the same with (?i:'s|'t|'re|'ve|'m|'ll|'d)? after both letter branches and \p{N}{1,3} for \p{N}.
// Qwen: (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N} | ' '?[^\s\p{L}\p{N}]+[\r\n]* | the same three
//   whitespace branches.
// Returns the end char index of the match at char i of f[0, n), or -1; *hit is set when it looked past n.
// The length of (?i:'s|'t|'re|'ve|'m|'ll|'d) at char k, 0 when none matches. U+017F folds to s.
static long contraction(const uint16_t* f, long n, long k, int* hit) {
#define KIND_AT(k) ((k) < n ? KIND(f[k]) : (*hit = 1, 0))
    if (!((k) < n ? (f[k] & F_APOS) : (*hit = 1, 0))) return 0;
    int a = KIND_AT(k + 1);
    if (a == K_STMD) return 2;
    if (a == K_R || a == K_V) return KIND_AT(k + 2) == K_E ? 3 : 0;
    if (a == K_L) return KIND_AT(k + 2) == K_L ? 3 : 0;
    return 0;
#undef KIND_AT
}

static long match_at(const uint16_t* f, long n, long i, int split, int* hit) {
#define IS(k, bits) ((k) < n ? (f[k] & (bits)) : (*hit = 1, 0))
#define KIND_AT(k) ((k) < n ? KIND(f[k]) : (*hit = 1, 0))
#define SUFFIX(k) (split == SPLIT_O200K ? (k) + contraction(f, n, k, hit) : (k))
#define ISP(k) ((k) < n ? !(f[k] & (F_CRLF | C_L | C_N)) : (*hit = 1, 0))
#define ISB(k) ((k) < n ? !(f[k] & (C_WS | C_L | C_N)) : (*hit = 1, 0))
    if (split == SPLIT_QWEN) {
        long c = contraction(f, n, i, hit);
        if (c) return i + c;
        for (int p = ISP(i) ? 1 : 0; p >= 0; --p) {
            long a = i + p;
            while (IS(a, C_L)) ++a;
            if (a > i + p) return a;
        }
    } else for (int p = ISP(i) ? 1 : 0; p >= 0; --p) {
        long s = i + p, a = s;
        while (IS(a, C_U)) ++a;
        for (long k = a; k >= s; --k)
            if (IS(k, C_W)) { long j = k; while (IS(j, C_W)) ++j; return SUFFIX(j); }
    }
    if (split != SPLIT_QWEN) for (int p = ISP(i) ? 1 : 0; p >= 0; --p) {
        long s = i + p, a = s;
        while (IS(a, C_U)) ++a;
        if (a > s) { while (IS(a, C_W)) ++a; return SUFFIX(a); }
    }
    if (IS(i, C_N)) {
        long j = i + 1;
        if (split == SPLIT_O200K) while (j < i + 3 && IS(j, C_N)) ++j;
        return j;
    }
    for (int p = IS(i, F_SPACE) ? 1 : 0; p >= 0; --p) {
        long s = i + p, a = s;
        while (ISB(a)) ++a;
        if (a > s) { while (IS(a, split == SPLIT_QWEN ? F_CRLF : F_CRLF | F_SLASH)) ++a; return a; }
    }
    if (!IS(i, C_WS)) return -1;
    long a = i;
    while (IS(a, C_WS)) ++a;
    for (long k = a - 1; k >= i; --k) if (f[k] & F_CRLF) return k + 1;
    if (a == n) return a;
    if (a - 1 > i) return a - 1;
    return a;
#undef IS
#undef ISP
#undef ISB
#undef KIND_AT
#undef SUFFIX
}

// s[0, len) -> per-char class flags and byte offsets; returns the char count. A truncated sequence counts as one byte.
static long decode(Worker* w, const uint8_t* s, size_t len) {
    if (len + 1 > w->fcap) {
        w->fcap = (len + 1) * 2;
        w->fl = realloc(w->fl, w->fcap * 2); w->off = realloc(w->off, w->fcap * 4);
    }
    long n = 0;
    for (size_t p = 0; p < len;) {
        uint32_t c = s[p]; size_t l = c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
        if (p + l > len) l = 1;
        if (l == 2) c = (c & 31) << 6 | (s[p + 1] & 63);
        else if (l == 3) c = (c & 15) << 12 | (s[p + 1] & 63) << 6 | (s[p + 2] & 63);
        else if (l == 4) c = (c & 7) << 18 | (s[p + 1] & 63) << 12 | (s[p + 2] & 63) << 6 | (s[p + 3] & 63);
        uint16_t fl = c < 0x110000 ? class_of(c) : 0;
        if (c == '\r' || c == '\n') fl |= F_CRLF; else if (c == ' ') fl |= F_SPACE; else if (c == '/') fl |= F_SLASH;
        else if (c == '\'') fl |= F_APOS;
        fl |= (uint16_t)((c < 128 ? g_kind[c] : c == 0x17F ? K_STMD : 0) << 12);
        w->fl[n] = fl; w->off[n] = (uint32_t)p; ++n; p += l;
    }
    w->off[n] = (uint32_t)len;
    return n;
}

// The match at byte i in a decoded window that grows while the match looked past its end.
static size_t slow_match(Worker* w, const uint8_t* s, size_t len, size_t i) {
    for (size_t win = 16;; win *= 4) {
        size_t e = i + win < len ? i + win : len;
        while (e < len && (s[e] & 0xC0) == 0x80) ++e;
        long n = decode(w, s + i, e - i);
        int hit = 0;
        long j = match_at(w->fl, n, 0, w->t->split, &hit);
        if (e == len || !hit) return i + (j < 0 ? w->off[1] : w->off[j]);
    }
}

// The length of an ASCII contraction suffix at s[b], or -1 when a non-ASCII char (U+017F) could be one.
static inline long ascii_contraction(const uint8_t* s, size_t len, size_t b) {
    if (b + 1 >= len || s[b] != '\'') return 0;
    if (s[b + 1] >= 0x80) return -1;
    int a = g_kind[s[b + 1]], c = b + 2 < len && s[b + 2] < 0x80 ? g_kind[s[b + 2]] : 0;
    if (a == K_STMD) return 2;
    if (a == K_R || a == K_V) return c == K_E ? 3 : 0;
    return a == K_L && c == K_L ? 3 : 0;
}

// The same regexes where only ASCII decides them: the match end, or 0 when a non-ASCII byte could change it.
static inline size_t fast_match(const uint8_t* s, size_t len, size_t i, int split) {
    const uint8_t* A = g_asc;
    uint8_t c = A[s[i]];
    if (c & A_HI) return 0;
    if (split == SPLIT_QWEN && s[i] == '\'') {
        long x = ascii_contraction(s, len, i);
        if (x) return x < 0 ? 0 : i + (size_t)x;
    }
    size_t k = i;
    if (!(c & (A_CRLF | A_LET | A_DIG)) && i + 1 < len) {  // [^\r\n\p{L}\p{N}]? ahead of a letter
        uint8_t c1 = A[s[i + 1]];
        if (c1 & A_HI) return 0;
        if (c1 & A_LET) k = i + 1;
    }
    if (A[s[k]] & A_LET) {  // [A-Z]*[a-z]+ or [A-Z]+[a-z]*, or Qwen's [A-Za-z]+
        size_t b = 0;
        if (split == SPLIT_QWEN) {
            b = k;
            while (b < len && (A[s[b]] & A_LET)) ++b;
            return b < len && (A[s[b]] & A_HI) ? 0 : b;
        }
#ifdef __AVX2__
        if (k + 32 <= len) {
            __m256i x = _mm256_loadu_si256((const __m256i*)(s + k));
            __m256i du = _mm256_sub_epi8(x, _mm256_set1_epi8('A')), dl = _mm256_sub_epi8(x, _mm256_set1_epi8('a'));
            uint32_t U = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_min_epu8(du, _mm256_set1_epi8(25)), du));
            uint32_t L = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_min_epu8(dl, _mm256_set1_epi8(25)), dl));
            uint32_t a_off = (uint32_t)__builtin_ctz(~U | 0x80000000u);
            uint32_t rest = ~(L >> a_off) & (0xFFFFFFFFu >> a_off);
            if (a_off < 31 && rest) b = k + a_off + (uint32_t)__builtin_ctz(rest);
        }
#endif
        if (!b) {
            size_t a = k;
            while (a < len && (A[s[a]] & A_UP)) ++a;
            b = a;
            while (b < len && (A[s[b]] & A_LO)) ++b;
        }
        if (b < len && (A[s[b]] & A_HI)) return 0;
        if (split != SPLIT_O200K) return b;
        long x = ascii_contraction(s, len, b);
        return x < 0 ? 0 : b + (size_t)x;
    }
    if (c & A_DIG) {
        if (split != SPLIT_O200K) return i + 1;
        size_t j = i + 1;
        while (j < i + 3 && j < len && (A[s[j]] & A_DIG)) ++j;
        return j < i + 3 && j < len && (A[s[j]] & A_HI) ? 0 : j;
    }
    if (s[i] == ' ' || (c & A_PUNCT)) {  // ' '?[^\s\p{L}\p{N}]+[\r\n/]*
        size_t s0 = s[i] == ' ' ? i + 1 : i, b = s0;
        while (b < len && (A[s[b]] & A_PUNCT)) ++b;
        if (b < len && (A[s[b]] & A_HI)) return 0;
        if (b > s0) {
            while (b < len && ((A[s[b]] & A_CRLF) || (s[b] == '/' && split != SPLIT_QWEN))) ++b;
            return b;
        }
    }
    size_t a = i;  // whitespace
    while (a < len && (A[s[a]] & A_WS)) ++a;
    if (a < len && (A[s[a]] & A_HI)) return 0;
    for (size_t q = a; q > i; --q) if (A[s[q - 1]] & A_CRLF) return q;
    if (a == len) return a;
    if (a - 1 > i) return a - 1;
    return a;
}

static void encode_segment(Worker* w, const uint8_t* s, size_t len) {
    for (size_t i = 0; i < len;) {
        size_t j = fast_match(s, len, i, w->t->split);
        if (!j) j = slow_match(w, s, len, i);
        encode_piece(w, s + i, j - i, len - i);
        i = j;
    }
}

// ---------------------------------------------------------------- NFC

// NFC's quick check: 1 when s[0, len) is NFC as it is, 0 when it may not be.
static int nfc_quick_yes(const uint8_t* s, size_t len) {
    size_t i = 0; uint8_t last = 0;
    while (i < len) {
        if (i + 8 <= len) {
            uint64_t x; memcpy(&x, s + i, 8);
            if (!(x & 0x8080808080808080ull)) { i += 8; last = 0; continue; }
        }
        if (s[i] < 0x80) { ++i; last = 0; continue; }
        size_t l; uint32_t cp = utf8_at(s, len, i, &l);
        if (unsafe_of(cp)) return 0;
        uint8_t c = ccc_of(cp);
        if (c && last > c) return 0;
        last = c; i += l;
    }
    return 1;
}

#define S_BASE 0xAC00
#define L_BASE 0x1100
#define V_BASE 0x1161
#define T_BASE 0x11A7
static void push_cp(Worker* w, size_t* n, uint32_t c) {
    if (*n == w->cps_cap) { w->cps_cap = w->cps_cap * 2 + 256; w->cps = realloc(w->cps, w->cps_cap * 4); }
    w->cps[(*n)++] = c;
}
static void decompose(Worker* w, size_t* n, uint32_t c) {
    if (c >= S_BASE && c < S_BASE + 11172) {
        uint32_t k = c - S_BASE;
        push_cp(w, n, L_BASE + k / 588); push_cp(w, n, V_BASE + k % 588 / 28);
        if (k % 28) push_cp(w, n, T_BASE + k % 28);
        return;
    }
    int lo = 0, hi = UNICODE_DECOMPOSITIONS_COUNT - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        const uint32_t* d = UNICODE_DECOMPOSITIONS[mid];
        if (d[0] == c) { for (uint32_t j = 0; j < d[2]; ++j) push_cp(w, n, UNICODE_DECOMPOSITION_POOL[d[1] + j]); return; }
        if (d[0] < c) lo = mid + 1; else hi = mid - 1;
    }
    push_cp(w, n, c);
}
static int64_t compose(uint32_t a, uint32_t b) {
    if (a >= L_BASE && a < L_BASE + 19 && b >= V_BASE && b < V_BASE + 21) return S_BASE + ((a - L_BASE) * 21 + b - V_BASE) * 28;
    if (a >= S_BASE && a < S_BASE + 11172 && (a - S_BASE) % 28 == 0 && b > T_BASE && b < T_BASE + 28) return a + b - T_BASE;
    int lo = 0, hi = UNICODE_COMPOSITIONS_COUNT - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        const uint32_t* p = UNICODE_COMPOSITIONS[mid];
        if (p[0] == a && p[1] == b) return p[2];
        if (p[0] < a || (p[0] == a && p[1] < b)) lo = mid + 1; else hi = mid - 1;
    }
    return -1;
}

// s[0, len) in NFC into w->norm: canonical decomposition, canonical order, then composition (UAX #15).
static void nfc(Worker* w, const uint8_t* s, size_t len) {
    size_t n = 0;
    for (size_t i = 0, l; i < len; i += l) decompose(w, &n, utf8_at(s, len, i, &l));
    uint32_t* c = w->cps;
    for (size_t i = 1; i < n; ++i) {  // a stable insertion sort of each run of nonzero classes
        uint8_t k = ccc_of(c[i]);
        if (!k) continue;
        for (size_t j = i; j > 0 && ccc_of(c[j - 1]) > k; --j) { uint32_t t = c[j]; c[j] = c[j - 1]; c[j - 1] = t; }
    }
    size_t out = 0;
    if (n) {
        size_t starter = 0; int last = ccc_of(c[0]) ? 256 : 0;
        out = 1;
        for (size_t i = 1; i < n; ++i) {
            int k = ccc_of(c[i]);
            int64_t m = compose(c[starter], c[i]);
            if (m >= 0 && (last < k || last == 0)) { c[starter] = (uint32_t)m; continue; }
            if (!k) starter = out;
            last = k;
            c[out++] = c[i];
        }
    }
    w->norm.n = 0;
    for (size_t i = 0; i < out; ++i) put_utf8(&w->norm, c[i]);
}

// Whether a vocab entry that spans the start of a U+2581 run occurs across byte i of p[0, n).
static int spans_cross(const Tok* t, const uint8_t* p, size_t n, size_t i) {
    for (int c = 0; c < t->n_cross; ++c) {
        uint32_t id = t->cross_ids[c], at = t->cross_at[c], len = t->vocab.len[id];
        if (i >= at && i - at + len <= n && !memcmp(p + i - at, t->vocab.arena.p + t->vocab.off[id], len)) return 1;
    }
    return 0;
}

// A segment as the tokenizer's normalizer leaves it: spaces as U+2581 for SentencePiece-style files, NFC when the
// tokenizer has it and the text may not be NFC already.
static const uint8_t* normalize(Worker* w, const uint8_t* s, size_t* len) {
    Buf* o = &w->norm;
    if (w->t->split == SPLIT_NONE) {
        o->n = 0;
        for (size_t i = 0; i < *len;) {
            const uint8_t* sp = memchr(s + i, ' ', *len - i);
            size_t e = sp ? (size_t)(sp - s) : *len;
            bput(o, s + i, e - i);
            if (sp) { bput(o, "\xE2\x96\x81", 3); ++e; }
            i = e;
        }
    } else if (w->t->nfc && *len && !nfc_quick_yes(s, *len)) nfc(w, s, *len);
    else return s;
    *len = o->n;
    return o->p;
}

// Whether an entry of the byte pair at i occurs across byte i of p[0, n), or the pair has too many to check.
static int spans_pair(const Tok* t, const uint8_t* p, size_t n, size_t i) {
    unsigned b = (unsigned)p[i - 1] << 8 | p[i];
    uint32_t s = t->pair_start[b], e = t->pair_start[b + 1];
    if (e - s > PAIR_LIMIT) return 1;
    for (; s < e; ++s) {
        uint32_t id = t->pair_ids[s], at = t->pair_at[s], len = t->vocab.len[id];
        if (i >= at && i - at + len <= n && !memcmp(p + i - at, t->vocab.arena.p + t->vocab.off[id], len)) return 1;
    }
    return 0;
}

// SentencePiece-style, the whole segment is one BPE word. No merge joins the chars on either side of a point that no
// vocab entry spans in place, so the word splits there and its parts encode (and cache) as pieces, as they would in
// place: at the start of each U+2581 run, and next to ASCII non-letters where pair_start lists few entries.
static void encode_spm(Worker* w, const uint8_t* p, size_t n) {
    const Tok* t = w->t;
    size_t start = 0;
    for (size_t i = 1; i < n; ++i) {
        int cut;
        if (p[i] == 0xE2 && i + 3 <= n && is_lower_block(p + i))
            cut = !(i >= 3 && is_lower_block(p + i - 3)) && !spans_cross(t, p, n, i);
        else
            cut = t->fine_split && (cut_byte(p[i]) || cut_byte(p[i - 1])) && (p[i] & 0xC0) != 0x80 && !spans_pair(t, p, n, i);
        if (cut) {
            encode_piece(w, p + start, i - start, n - start);
            start = i;
        }
    }
    if (n > start) encode_piece(w, p + start, n - start, n - start);
}

// A segment between added tokens: normalized first when the tokenizer has NFC and the text may not be NFC already.
static void encode_text(Worker* w, const uint8_t* s, size_t len) {
    if (!len) return;
    s = normalize(w, s, &len);
    if (!len) return;
    if (w->t->split == SPLIT_NONE) encode_spm(w, s, len);
    else encode_segment(w, s, len);
}

// The JSON spans (start, end from the merges array's '[') of the merges whose result occurs in the normalized
// text[0, len), in rank order, and the offset of the array's ']' after them; returns their count. BPE only tries to merge
// two tokens that sit side by side in a piece, so these are the only merges an encode of that text can use.
int64_t bpe_merges_within(void* h, const uint8_t* text, int64_t len, int64_t* spans, int64_t* close) {
    if (!h || len < 0 || !spans || !close || (len > 0 && !text)) return -1;
    Tok* t = (Tok*)h;
    Worker w = {.t = t};  // normalize needs only the code point and output buffers, not the 6 MB word cache
    size_t m = (size_t)len;
    const uint8_t* s = m ? normalize(&w, text, &m) : text;
    uint8_t* seen = calloc(t->max_id + 1, 1);
    for (size_t i = 0; i < m; ++i)
        for (size_t l = 1; l <= (size_t)t->max_len && i + l <= m; ++l) {
            int32_t id = table_find(&t->vocab, s + i, l);
            if (id >= 0) seen[id] = 1;
        }
    if (t->split == SPLIT_NONE)  // entries built from byte fallback tokens are no substring of any text
        for (uint32_t id = 0; id <= t->max_id; ++id)
            if (t->vocab.len[id]) seen[id] |= has_fallback_name(t->vocab.arena.p + t->vocab.off[id], t->vocab.len[id]);
    int64_t n = 0;
    for (long r = 0; r < t->n_merges; ++r)
        if (t->merge_result[r] >= 0 && seen[t->merge_result[r]]) {
            spans[2 * n] = t->merge_spans[2 * r]; spans[2 * n + 1] = t->merge_spans[2 * r + 1]; ++n;
        }
    *close = t->merges_close;
    free(seen); free(w.cps); free(w.norm.p);
    return n;
}


// The longest added token at s[q], or -1; its length in *l.
static inline int32_t special_at(const Tok* t, const uint8_t* s, size_t len, size_t q, size_t* l) {
    if (t->sp_min >= 2) {
        if (q + 1 >= len) return -1;
        unsigned pq = s[q] << 8 | s[q + 1];
        if (!(t->sp_pair[pq >> 3] & (1 << (pq & 7)))) return -1;
    }
    size_t top = len - q < t->sp_max ? len - q : t->sp_max;
    for (size_t k = top; k >= t->sp_min && k > 0; --k) {
        if (!t->sp_last[s[q + k - 1]]) continue;
        int32_t id = table_find(&t->special, s + q, k);
        if (id >= 0) { *l = k; return id; }
    }
    return -1;
}

static void encode_doc(Worker* w, const uint8_t* s, size_t len) {
    if (!len) return;
    const Tok* t = w->t;
    size_t pos = 0, l;
    if (t->sp_distinct > 0 && t->sp_distinct <= 2) {  // memchr to each first byte an added token can start with
        const uint8_t* n0 = memchr(s, t->sp_byte[0], len);
        const uint8_t* n1 = t->sp_distinct == 2 ? memchr(s, t->sp_byte[1], len) : 0;
        while (n0 || n1) {
            const uint8_t* p = !n1 || (n0 && n0 < n1) ? n0 : n1;
            size_t q = (size_t)(p - s), from = q + 1;
            int32_t id = special_at(t, s, len, q, &l);
            if (id >= 0) {
                encode_text(w, s + pos, q - pos);
                ipush(w->out, id);
                pos = from = q + l;
            }
            if (n0 && n0 < s + from) n0 = from < len ? memchr(s + from, t->sp_byte[0], len - from) : 0;
            if (n1 && n1 < s + from) n1 = from < len ? memchr(s + from, t->sp_byte[1], len - from) : 0;
        }
    } else if (t->sp_distinct) {
        for (size_t q = 0; q < len; ++q) {
            if (!t->sp_first[s[q]]) continue;
            int32_t id = special_at(t, s, len, q, &l);
            if (id >= 0) {
                encode_text(w, s + pos, q - pos);
                ipush(w->out, id);
                pos = q + l; q = pos - 1;
            }
        }
    }
    encode_text(w, s + pos, len - pos);
}

// ---------------------------------------------------------------- batch API
#define CHUNK 32  // documents a thread takes at a time; smaller leaves threads idle at a call's end for less long
typedef struct {
    Tok* t; const uint8_t* data; const int64_t* offs; int64_t n_docs;
    int64_t* counts; I32* chunks; int64_t n_chunks; int64_t next; int wid, threads;
} Job;

static void* run_worker(void* arg) {
    Job* j = (Job*)arg;
    int me = __atomic_fetch_add(&j->wid, 1, __ATOMIC_RELAXED);
    Worker* w = (Worker*)j->t->workers[me];
    if (!w) j->t->workers[me] = w = worker_new(j->t);
    w->me = (uint32_t)me; w->threads = (uint32_t)j->threads;
    for (;;) {
        int64_t c = __atomic_fetch_add(&j->next, 1, __ATOMIC_RELAXED);
        if (c >= j->n_chunks) break;
        // The chunk's output stays in this thread until it is done: chunk records share cache lines.
        I32 local = {0};
        w->out = &local;
        int64_t end = (c + 1) * CHUNK < j->n_docs ? (c + 1) * CHUNK : j->n_docs;
        for (int64_t d = c * CHUNK; d < end; ++d) {
            size_t before = local.n;
            encode_doc(w, j->data + j->offs[d], (size_t)(j->offs[d + 1] - j->offs[d]));
            j->counts[d] = (int64_t)(local.n - before);
        }
        j->chunks[c] = local;
    }
    return 0;
}

// Encodes documents data[offs[d], offs[d + 1]) on `threads` threads; one call at a time per tokenizer.
void* bpe_encode(void* h, const uint8_t* data, const int64_t* offs, int64_t n_docs, int threads) {
    if (!h || n_docs < 0 || (n_docs > 0 && !offs)) return 0;
    for (int64_t d = 0; d < n_docs; ++d) {
        if (offs[d] < 0 || offs[d + 1] < offs[d]) return 0;
        if (offs[d + 1] > offs[d] && !data) return 0;
    }
    Tok* t = (Tok*)h;
    Job* j = (Job*)calloc(1, sizeof(Job));
    if (!j) return 0;
    j->t = t; j->data = data; j->offs = offs; j->n_docs = n_docs;
    j->counts = (int64_t*)calloc((size_t)(n_docs + 1), sizeof(int64_t));
    j->n_chunks = (n_docs + CHUNK - 1) / CHUNK;
    j->chunks = (I32*)calloc((size_t)(j->n_chunks + 1), sizeof(I32));
    if (!j->counts || !j->chunks) { free(j->counts); free(j->chunks); free(j); return 0; }
    if (threads > 256) threads = 256;
    if (threads > j->n_chunks) threads = (int)j->n_chunks;
    if (threads < 1) threads = 1;
    j->threads = threads;
    pthread_t tid[256];
    pthread_mutex_lock(&t->lock);
    if (!t->pieces) t->pieces = (PieceSlot*)huge_zalloc(PIECE_TABLE);
    for (int i = 1; i < threads; ++i) pthread_create(&tid[i], 0, run_worker, j);
    run_worker(j);
    for (int i = 1; i < threads; ++i) pthread_join(tid[i], 0);
    pthread_mutex_unlock(&t->lock);
    return j;
}

int64_t bpe_result_total(void* r) {
    if (!r) return -1;
    Job* j = (Job*)r; int64_t s = 0;
    for (int64_t c = 0; c < j->n_chunks; ++c) s += (int64_t)j->chunks[c].n;
    return s;
}

#define COPY_THREADS 8  // the copy is bound by memory bandwidth, which 8 threads reach
typedef struct { const Job* j; int32_t* ids; int64_t* starts; int64_t next; } Copy;

static void* copy_chunks(void* arg) {
    Copy* c = (Copy*)arg;
    for (;;) {
        int64_t k = __atomic_fetch_add(&c->next, 1, __ATOMIC_RELAXED);
        if (k >= c->j->n_chunks) return 0;
        if (c->j->chunks[k].n) memcpy(c->ids + c->starts[k], c->j->chunks[k].p, c->j->chunks[k].n * 4);
    }
}

// Ids back to back, and n_docs + 1 offsets into them, copied on up to `threads` threads.
void bpe_result_copy(void* r, int32_t* ids, int64_t* offsets, int threads) {
    if (!r || !offsets) return;
    Job* j = (Job*)r;
    offsets[0] = 0;
    for (int64_t d = 0; d < j->n_docs; ++d) offsets[d + 1] = offsets[d] + j->counts[d];
    Copy c = {j, ids, (int64_t*)malloc((size_t)(j->n_chunks + 1) * sizeof(int64_t)), 0};
    for (int64_t k = 0, s = 0; k < j->n_chunks; ++k) { c.starts[k] = s; s += (int64_t)j->chunks[k].n; }
    if (threads > COPY_THREADS) threads = COPY_THREADS;
    if (threads > j->n_chunks) threads = (int)j->n_chunks;
    if (threads < 1) threads = 1;
    pthread_t tid[COPY_THREADS];
    for (int i = 1; i < threads; ++i) pthread_create(&tid[i], 0, copy_chunks, &c);
    copy_chunks(&c);
    for (int i = 1; i < threads; ++i) pthread_join(tid[i], 0);
    free(c.starts);
}

void bpe_result_free(void* r) {
    if (!r) return;
    Job* j = (Job*)r;
    for (int64_t c = 0; c < j->n_chunks; ++c) free(j->chunks[c].p);
    free(j->chunks); free(j->counts); free(j);
}

void bpe_free(void* h) {
    if (!h) return;
    Tok* t = (Tok*)h;
    for (int i = 0; i < 256; ++i) if (t->workers[i]) worker_free((Worker*)t->workers[i]);
    huge_free(t->pieces, PIECE_TABLE);
    Table* tables[2] = {&t->vocab, &t->special};
    for (int i = 0; i < 2; ++i) {
        free(tables[i]->arena.p); free(tables[i]->off); free(tables[i]->len);
        huge_free(tables[i]->slots, (tables[i]->mask + 1) * sizeof(VSlot));
    }
    huge_free(t->short_slots, (t->short_mask + 1) * sizeof(ShortSlot)); huge_free(t->merges, (t->merge_mask + 1) * sizeof(MergeSlot));
    free(t->merge_spans); free(t->merge_result); free(t->cross_ids); free(t->cross_at);
    free(t->pair_start); free(t->pair_ids); free(t->pair_at);
    pthread_mutex_destroy(&t->lock);
    free(t);
}
