// xeno_sidecar.c - minimal sidecar container for xeno-llamacpp.
//
// The PHOTON Rebuilt project (kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver,
// noncommercial) keeps the base GGUF byte-for-byte and stores extra planes in a
// second GGUF inside one container. This is the same idea in miniature:
//
//   magic "XENOSC1\n" (8 bytes)
//   uint64 LE  JSON length N
//   JSON header {format, version, entries:[{name, offset, size, sha256}]}
//   padding to a 4 KiB boundary
//   data region: each payload at its offset, offsets relative to the region
//
// xsc_pack() writes it, xsc_unpack() re-verifies every sha256 (on reuse too,
// not only on write). The self-test at the bottom packs two blobs, reads them
// back bit-exact, then corrupts one byte and asserts the read FAILS.
//
// shortcut: the JSON reader only understands headers written by xsc_pack
// (sequential strstr on our own keys), not arbitrary JSON; upgrade to a real
// parser if the header ever gains nested or reordered fields.
//
// Build: gcc -O3 -Wall -Wextra xeno_sidecar.c -o xeno_sidecar -lm

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { char name[64]; uint64_t offset, size; uint8_t sha[32]; } xsc_entry;

#define XSC_MAX_ENTRIES 16
#define XSC_ALIGN 4096

// --- SHA-256 (reused from XENO-2765 usecases/xeno_wild/wild4.c) ---
typedef struct { uint32_t state[8]; uint64_t bitlen; uint8_t data[64]; size_t datalen; } SHA256_CTX;
static const uint32_t K256[64] = {
  0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
  0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
  0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
  0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
  0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
  0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
  0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
  0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
};
#define ROR32(x,n) (((x)>>(n))|((x)<<(32-(n))))
static void sha256_transform(SHA256_CTX* c, const uint8_t d[]) {
    uint32_t m[64], a, b, cc, dd, e, f, g, h, t1, t2;
    for (int i = 0, j = 0; i < 16; i++, j += 4)
        m[i] = ((uint32_t)d[j] << 24) | ((uint32_t)d[j + 1] << 16) | ((uint32_t)d[j + 2] << 8) | d[j + 3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = ROR32(m[i - 15], 7) ^ ROR32(m[i - 15], 18) ^ (m[i - 15] >> 3);
        uint32_t s1 = ROR32(m[i - 2], 17) ^ ROR32(m[i - 2], 19) ^ (m[i - 2] >> 10);
        m[i] = m[i - 16] + s0 + m[i - 7] + s1;
    }
    a = c->state[0]; b = c->state[1]; cc = c->state[2]; dd = c->state[3];
    e = c->state[4]; f = c->state[5]; g = c->state[6]; h = c->state[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = ROR32(e, 6) ^ ROR32(e, 11) ^ ROR32(e, 25), ch = (e & f) ^ ((~e) & g);
        t1 = h + S1 + ch + K256[i] + m[i];
        uint32_t S0 = ROR32(a, 2) ^ ROR32(a, 13) ^ ROR32(a, 22), maj = (a & b) ^ (a & cc) ^ (b & cc);
        t2 = S0 + maj; h = g; g = f; f = e; e = dd + t1; dd = cc; cc = b; b = a; a = t1 + t2;
    }
    c->state[0] += a; c->state[1] += b; c->state[2] += cc; c->state[3] += dd;
    c->state[4] += e; c->state[5] += f; c->state[6] += g; c->state[7] += h;
}
static void sha256_all(const uint8_t* data, size_t len, uint8_t hash[32]) {
    SHA256_CTX c = {.state = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19}, .bitlen = 0, .datalen = 0};
    for (size_t i = 0; i < len; i++) { c.data[c.datalen++] = data[i]; if (c.datalen == 64) { sha256_transform(&c, c.data); c.bitlen += 512; c.datalen = 0; } }
    size_t i = c.datalen;
    if (c.datalen < 56) { c.data[i++] = 0x80; while (i < 56) c.data[i++] = 0; }
    else { c.data[i++] = 0x80; while (i < 64) c.data[i++] = 0; sha256_transform(&c, c.data); memset(c.data, 0, 56); }
    c.bitlen += c.datalen * 8;
    for (int j = 0; j < 8; j++) c.data[63 - j] = (uint8_t)(c.bitlen >> (j * 8));
    sha256_transform(&c, c.data);
    for (int j = 0; j < 8; j++) { hash[j * 4] = (uint8_t)(c.state[j] >> 24); hash[j * 4 + 1] = (uint8_t)(c.state[j] >> 16); hash[j * 4 + 2] = (uint8_t)(c.state[j] >> 8); hash[j * 4 + 3] = (uint8_t)c.state[j]; }
}

// --- helpers ---
static void hex_encode(const uint8_t h[32], char out[65]) {
    static const char* d = "0123456789abcdef";
    for (int i = 0; i < 32; i++) { out[i * 2] = d[h[i] >> 4]; out[i * 2 + 1] = d[h[i] & 15]; }
    out[64] = 0;
}
static int hex_decode(const char* s, uint8_t h[32]) {
    for (int i = 0; i < 32; i++) {
        unsigned v; if (sscanf(s + i * 2, "%2x", &v) != 1) return 0;
        h[i] = (uint8_t)v;
    }
    return 1;
}
static void put_u64le(uint8_t* p, uint64_t v) { for (int i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (8 * i)); }
static uint64_t get_u64le(const uint8_t* p) { uint64_t v = 0; for (int i = 0; i < 8; i++) v |= (uint64_t)p[i] << (8 * i); return v; }
static uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

// --- pack ---
// Writes one container. Payloads are kept byte for byte; each entry is 4 KiB
// aligned inside the data region, like the .photon format.
static int xsc_pack(const char* path, int n, const char* const names[],
                    const uint8_t* const blobs[], const size_t sizes[]) {
    if (n < 1 || n > XSC_MAX_ENTRIES) return 0;
    char* json = malloc(131072);
    if (!json) return 0;
    size_t j = 0;
    j += (size_t)snprintf(json + j, 131072 - j, "{\"format\":\"xeno-sidecar\",\"version\":1,\"entries\":[");
    uint64_t off = 0;
    for (int i = 0; i < n; i++) {
        uint8_t h[32]; char hx[65];
        sha256_all(blobs[i], sizes[i], h); hex_encode(h, hx);
        j += (size_t)snprintf(json + j, 131072 - j,
                             "%s{\"name\":\"%s\",\"offset\":%llu,\"size\":%llu,\"sha256\":\"%s\"}",
                             i ? "," : "", names[i], (unsigned long long)off,
                             (unsigned long long)sizes[i], hx);
        off = align_up(off + sizes[i], XSC_ALIGN);
    }
    j += (size_t)snprintf(json + j, 131072 - j, "]}");

    FILE* f = fopen(path, "wb");
    if (!f) { free(json); return 0; }
    uint8_t hdr[16];
    memcpy(hdr, "XENOSC1\n", 8);
    put_u64le(hdr + 8, j);
    int ok = fwrite(hdr, 1, 16, f) == 16 && fwrite(json, 1, j, f) == j;
    uint64_t data_start = align_up(16 + j, XSC_ALIGN);
    uint64_t pos = 16 + j;
    uint8_t zero[XSC_ALIGN] = {0};
    while (ok && pos < data_start) {
        size_t w = (size_t)((data_start - pos) < XSC_ALIGN ? (data_start - pos) : XSC_ALIGN);
        ok = fwrite(zero, 1, w, f) == w; pos += w;
    }
    for (int i = 0; ok && i < n; i++) {
        uint64_t at = align_up((uint64_t)(16 + j), XSC_ALIGN) +
                      (i == 0 ? 0 : align_up(0, XSC_ALIGN));  // offsets already summed below
        (void)at;
    }
    // write payloads at their offsets (offsets are relative to the data region)
    off = 0;
    for (int i = 0; ok && i < n; i++) {
        long at = (long)(data_start + off);
        if (fseek(f, at, SEEK_SET) != 0) { ok = 0; break; }
        ok = fwrite(blobs[i], 1, sizes[i], f) == sizes[i];
        off = align_up(off + sizes[i], XSC_ALIGN);
    }
    fclose(f);
    free(json);
    return ok;
}

// --- unpack ---
// Reads and verifies every entry; payloads are returned in out_blobs (caller
// frees each). Any sha256 mismatch (corruption, truncation) fails the read.
static int xsc_unpack(const char* path, int* out_n, char names[][64],
                      uint8_t** out_blobs, size_t* out_sizes) {
    FILE* f = fopen(path, "rb");
    if (!f) return 0;
    uint8_t hdr[16];
    if (fread(hdr, 1, 16, f) != 16 || memcmp(hdr, "XENOSC1\n", 8) != 0) { fclose(f); return 0; }
    uint64_t jl = get_u64le(hdr + 8);
    if (jl < 1 || jl > 131072) { fclose(f); return 0; }
    char* json = malloc(jl + 1);
    if (!json) { fclose(f); return 0; }
    if (fread(json, 1, jl, f) != jl) { free(json); fclose(f); return 0; }
    json[jl] = 0;
    uint64_t data_start = align_up(16 + jl, XSC_ALIGN);

    xsc_entry ent[XSC_MAX_ENTRIES]; int n = 0;
    const char* p = strstr(json, "\"entries\":");
    while (p && n < XSC_MAX_ENTRIES && (p = strstr(p, "\"name\":\""))) {
        p += 8;
        if (sscanf(p, "%63[^\"]", ent[n].name) != 1) break;
        p = strstr(p, "\"offset\":"); if (!p) break;
        unsigned long long v; sscanf(p + 9, "%llu", &v); ent[n].offset = v;
        p = strstr(p, "\"size\":");   if (!p) break;
        sscanf(p + 7, "%llu", &v); ent[n].size = v;
        p = strstr(p, "\"sha256\":\""); if (!p) break;
        p += 10;
        if (!hex_decode(p, ent[n].sha)) break;
        n++;
        p = strchr(p, '}');
    }
    free(json);
    if (n == 0) { fclose(f); return 0; }

    int ok = 1;
    for (int i = 0; ok && i < n; i++) {
        uint8_t* buf = malloc(ent[i].size ? ent[i].size : 1);
        if (!buf) { ok = 0; break; }
        if (fseek(f, (long)(data_start + ent[i].offset), SEEK_SET) != 0 ||
            fread(buf, 1, ent[i].size, f) != ent[i].size) { free(buf); ok = 0; break; }
        uint8_t h[32]; sha256_all(buf, ent[i].size, h);
        if (memcmp(h, ent[i].sha, 32) != 0) { free(buf); ok = 0; break; }
        memcpy(names[i], ent[i].name, 64);
        out_blobs[i] = buf; out_sizes[i] = ent[i].size;
    }
    fclose(f);
    if (!ok) {
        for (int i = 0; i < n; i++) out_blobs[i] = NULL;
        return 0;
    }
    *out_n = n;
    return 1;
}

// --- real GGUF reader (no llama.cpp needed) ---
// Reads the tensor table of a GGUF v2/v3 file and returns the raw bytes of the
// first tensor. The byte span of a tensor is derived from the neighbouring
// tensor offsets (or the file end) instead of a ggml type table, so it works
// for every quant type:
// shortcut: span = next-greater offset - offset; correct for well-formed
// GGUFs with the tensors stored contiguously, upgrade to a type table if a
// caller ever needs exact per-type sizes.
static int rd_bytes(FILE* f, void* p, size_t n) { return fread(p, 1, n, f) == n; }
static int rd_u32(FILE* f, uint32_t* v) {
    uint8_t b[4]; if (!rd_bytes(f, b, 4)) return 0;
    *v = (uint32_t)b[0] | (uint32_t)b[1] << 8 | (uint32_t)b[2] << 16 | (uint32_t)b[3] << 24; return 1;
}
static int rd_u64(FILE* f, uint64_t* v) {
    uint8_t b[8]; if (!rd_bytes(f, b, 8)) return 0; *v = get_u64le(b); return 1;
}
static int rd_str(FILE* f, char** out) {
    uint64_t n; if (!rd_u64(f, &n) || n > (1u << 20)) return 0;
    char* s = malloc(n + 1); if (!s) return 0;
    if (!rd_bytes(f, s, n)) { free(s); return 0; }
    s[n] = 0; *out = s; return 1;
}
// skip one GGUF metadata value of type t
static int skip_val(FILE* f, uint32_t t) {
    uint64_t n; uint32_t et;
    switch (t) {
    case 0: case 1: case 7: return fseek(f, 1, SEEK_CUR) == 0;
    case 2: case 3: return fseek(f, 2, SEEK_CUR) == 0;
    case 4: case 5: case 6: return fseek(f, 4, SEEK_CUR) == 0;
    case 10: case 11: case 12: return fseek(f, 8, SEEK_CUR) == 0;
    case 8: return rd_u64(f, &n) && fseek(f, (long)n, SEEK_CUR) == 0;
    case 9:
        if (!rd_u32(f, &et) || !rd_u64(f, &n)) return 0;
        for (uint64_t i = 0; i < n; i++) if (!skip_val(f, et)) return 0;
        return 1;
    default: return 0;
    }
}
static int gguf_first_tensor(const char* path, char name[64], uint8_t** data, size_t* size) {
    FILE* f = fopen(path, "rb");
    if (!f) return 0;
    uint8_t magic[4]; uint32_t ver, alignment = 32; uint64_t nt, nkv;
    if (!rd_bytes(f, magic, 4) || memcmp(magic, "GGUF", 4) != 0 || !rd_u32(f, &ver) ||
        !rd_u64(f, &nt) || !rd_u64(f, &nkv) || nt == 0) { fclose(f); return 0; }
    for (uint64_t i = 0; i < nkv; i++) {
        char* key; uint32_t t;
        if (!rd_str(f, &key) || !rd_u32(f, &t)) { fclose(f); return 0; }
        if (strcmp(key, "general.alignment") == 0 && t == 4) {
            if (!rd_u32(f, &alignment)) { free(key); fclose(f); return 0; }
        } else if (!skip_val(f, t)) { free(key); fclose(f); return 0; }
        free(key);
    }
    char** names = calloc(nt, sizeof(char*)); uint64_t* offs = calloc(nt, sizeof(uint64_t));
    if (!names || !offs) { free(names); free(offs); fclose(f); return 0; }
    for (uint64_t i = 0; i < nt; i++) {
        uint32_t nd, ty; uint64_t off;
        if (!rd_str(f, &names[i]) || !rd_u32(f, &nd)) { fclose(f); return 0; }
        for (uint32_t d = 0; d < nd; d++) { uint64_t dim; if (!rd_u64(f, &dim)) { fclose(f); return 0; } }
        if (!rd_u32(f, &ty) || !rd_u64(f, &off)) { fclose(f); return 0; }
        offs[i] = off;
    }
    long infos_end = ftell(f);
    uint64_t data_start = align_up((uint64_t)infos_end, alignment);
    fseek(f, 0, SEEK_END); uint64_t file_end = (uint64_t)ftell(f);
    uint64_t span_end = file_end - data_start;
    for (uint64_t i = 0; i < nt; i++) if (offs[i] > offs[0] && offs[i] < span_end) span_end = offs[i];
    uint64_t span = span_end - offs[0];
    uint8_t* buf = malloc(span ? span : 1);
    int ok = buf && fseek(f, (long)(data_start + offs[0]), SEEK_SET) == 0 &&
             rd_bytes(f, buf, span);
    fclose(f);
    if (ok) {
        snprintf(name, 64, "%s", names[0]);
        *data = buf; *size = span;
    } else free(buf);
    for (uint64_t i = 0; i < nt; i++) free(names[i]);
    free(names); free(offs);
    return ok;
}

// --- self-test ---
int main(int argc, char** argv) {
    if (argc > 1) {  // real GGUF mode: pack one real tensor, read it back verified
        const char* path = "xeno_sidecar_test.bin";
        char tname[64]; uint8_t* tdata; size_t tsize;
        if (!gguf_first_tensor(argv[1], tname, &tdata, &tsize)) { printf("FAIL: gguf read\n"); return 1; }
        const char* names[1] = { tname };
        const uint8_t* blobs[1] = { tdata };
        size_t sizes[1] = { tsize };
        int ok = xsc_pack(path, 1, names, blobs, sizes);
        char rnames[16][64]; uint8_t* rb[16]; size_t rs[16]; int rn = 0;
        ok = ok && xsc_unpack(path, &rn, rnames, rb, rs) && rn == 1 &&
             rs[0] == tsize && memcmp(rb[0], tdata, tsize) == 0 && strcmp(rnames[0], tname) == 0;
        for (int i = 0; i < rn; i++) free(rb[i]);
        remove(path); free(tdata);
        printf("%s: real GGUF tensor '%s' (%zu bytes) packed and read back sha256-verified\n",
               ok ? "PASS" : "FAIL", tname, tsize);
        return ok ? 0 : 1;
    }
    const char* path = "xeno_sidecar_test.bin";
    uint8_t a[100], b[5000];
    for (int i = 0; i < 100; i++) a[i] = (uint8_t)(i * 7 + 3);
    for (int i = 0; i < 5000; i++) b[i] = (uint8_t)((i * 131) >> 3);
    const char* names[2] = { "base.gguf", "xeno.plane" };
    const uint8_t* blobs[2] = { a, b };
    size_t sizes[2] = { sizeof a, sizeof b };

    if (!xsc_pack(path, 2, names, blobs, sizes)) { printf("FAIL: pack\n"); return 1; }

    char rnames[16][64]; uint8_t* rb[16]; size_t rs[16]; int rn = 0;
    if (!xsc_unpack(path, &rn, rnames, rb, rs)) { printf("FAIL: unpack\n"); return 1; }
    int ok = rn == 2 && rs[0] == sizeof a && rs[1] == sizeof b &&
             memcmp(rb[0], a, sizeof a) == 0 && memcmp(rb[1], b, sizeof b) == 0 &&
             strcmp(rnames[0], "base.gguf") == 0 && strcmp(rnames[1], "xeno.plane") == 0;
    for (int i = 0; i < rn; i++) free(rb[i]);
    printf("%s: roundtrip bit-exact (%d entries, %zu + %zu bytes)\n",
           ok ? "PASS" : "FAIL", rn, rs[0], rs[1]);
    if (!ok) return 1;

    // corrupt one payload byte -> the sha256 check must reject it
    FILE* f = fopen(path, "r+b");
    fseek(f, 0, SEEK_END); long end = ftell(f);
    fseek(f, end - 10, SEEK_SET); int ch = fgetc(f); fseek(f, end - 10, SEEK_SET); fputc(ch ^ 0xFF, f);
    fclose(f);
    rn = 0;
    int rejected = !xsc_unpack(path, &rn, rnames, rb, rs);
    printf("%s: corrupted payload rejected\n", rejected ? "PASS" : "FAIL");
    remove(path);
    return rejected ? 0 : 1;
}
