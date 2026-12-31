/* Shortest closed CX walk on n <= 4 wires that visits given parities: breadth-first over (wire contents, parities done). See free_phases.py. */
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
/* need: k parity masks (k <= 11). out: control*4+target per step. Returns the length, -1 if longer than most, -2 without memory. */
int walk(int n, const int *need, int k, int most, int *out) {
    uint8_t idx[16]; memset(idx, 255, 16);
    for (int i = 0; i < k; i++) idx[need[i]] = i;
    size_t size = (size_t)1 << (4 * n + k);
    uint8_t *came = calloc(size, 1);                 /* 0: not seen; 1 + move + 16 * (the step added a parity) */
    if (!came) return -2;
    uint32_t home = 0; for (int w = 0; w < n; w++) home |= (uint32_t)(1 << w) << (4 * w);
    uint32_t mask = ((uint32_t)1 << k) - 1, goal = home << k | mask, start = home << k;
    size_t cap = 1 << 16, m = 1; uint32_t *a = malloc(cap * 4), *b; a[0] = start; came[start] = 255;
    int len = -1;
    if (!k) { free(a); free(came); return 0; }
    for (int d = 1; d <= most && m && len < 0; d++) {
        size_t bc = m * n * (n - 1) + 1, nb = 0; b = malloc(bc * 4);
        if (!b) { free(a); free(came); return -2; }
        for (size_t i = 0; i < m && len < 0; i++) {
            uint32_t s = a[i], done = s & mask, w = s >> k;
            for (int c = 0; c < n; c++) for (int t = 0; t < n; t++) if (c != t) {
                uint32_t held = ((w >> 4 * c) ^ (w >> 4 * t)) & 15, w2 = (w & ~((uint32_t)15 << 4 * t)) | held << 4 * t;
                uint32_t bit = idx[held] == 255 ? 0 : (uint32_t)1 << idx[held], s2 = w2 << k | done | bit;
                if (came[s2]) continue;
                came[s2] = 1 + c * 4 + t + (bit && !(done & bit) ? 16 : 0);
                b[nb++] = s2;
                if (s2 == goal) { len = d; goto found; }
            }
        }
found:  free(a); a = b; m = nb;
    }
    if (len > 0) {
        uint32_t s = goal;
        for (int d = len; d > 0; d--) {
            int mv = (came[s] - 1) & 15, add = (came[s] - 1) >> 4, c = mv >> 2, t = mv & 3;
            uint32_t w = s >> k, done = s & mask, held = (w >> 4 * t) & 15, was = held ^ ((w >> 4 * c) & 15);
            out[d - 1] = mv;
            if (add) done &= ~((uint32_t)1 << idx[held]);
            s = ((w & ~((uint32_t)15 << 4 * t)) | was << 4 * t) << k | done;
        }
    }
    free(a); free(came);
    return len;
}
