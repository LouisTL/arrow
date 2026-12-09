#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

// What Arrow does: each struct is allocated on its own and the array,
// which grows by doubling and checks its indexes, holds their addresses.
typedef struct { int64_t x; int64_t y; } P;
typedef struct { int64_t len; int64_t cap; P **slots; } Array;

static void push(Array *a, P *v) {
    if (a->len == a->cap) {
        a->cap = a->cap == 0 ? 4 : a->cap * 2;
        a->slots = realloc(a->slots, (size_t)a->cap * sizeof(P *));
        if (a->slots == NULL) { exit(1); }
    }
    a->slots[a->len] = v;
    a->len = a->len + 1;
}

static P *at(const Array *a, int64_t i) {
    if (i < 0 || i >= a->len) {
        printf("Error: Index %lld out of bounds (length %lld)\n", (long long)i, (long long)a->len);
        exit(1);
    }
    return a->slots[i];
}

static int64_t run(int64_t n, int64_t passes) {
    Array ps = {0, 0, NULL};
    for (int64_t i = 0; i < n; i++) {
        P *p = malloc(sizeof(P));
        if (p == NULL) { exit(1); }
        p->x = i;
        p->y = 0;
        push(&ps, p);
    }
    for (int64_t pass = 0; pass < passes; pass++) {
        for (int64_t j = 0; j < ps.len; j++) {
            P *p = at(&ps, j);
            p->y = p->y + p->x;
        }
    }
    int64_t total = 0;
    for (int64_t k = 0; k < ps.len; k++) { total = total + at(&ps, k)->y; }
    for (int64_t k = 0; k < ps.len; k++) { free(ps.slots[k]); }
    free(ps.slots);
    return total;
}

int main(void) {
    printf("%lld\n", (long long)run(1000000, 20));
    return 0;
}
