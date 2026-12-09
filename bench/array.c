#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

// What an Arrow array does: it grows by doubling, and an index is checked.
typedef struct { int64_t len; int64_t cap; int64_t *slots; } Array;

static void push(Array *a, int64_t v) {
    if (a->len == a->cap) {
        a->cap = a->cap == 0 ? 4 : a->cap * 2;
        a->slots = realloc(a->slots, (size_t)a->cap * sizeof(int64_t));
        if (a->slots == NULL) { exit(1); }
    }
    a->slots[a->len] = v;
    a->len = a->len + 1;
}

static int64_t at(const Array *a, int64_t i) {
    if (i < 0 || i >= a->len) {
        printf("Error: Index %lld out of bounds (length %lld)\n", (long long)i, (long long)a->len);
        exit(1);
    }
    return a->slots[i];
}

static int64_t run(int64_t n, int64_t passes) {
    Array xs = {0, 0, NULL};
    for (int64_t i = 0; i < n; i++) { push(&xs, i); }
    int64_t total = 0;
    for (int64_t pass = 0; pass < passes; pass++) {
        for (int64_t j = 0; j < xs.len; j++) { total = total + at(&xs, j); }
    }
    free(xs.slots);
    return total;
}

int main(void) {
    printf("%lld\n", (long long)run(3000000, 20));
    return 0;
}
