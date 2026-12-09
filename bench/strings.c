#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// What Arrow does: each concatenation allocates a new string, and a
// string is freed when nothing holds it any more.
static char *concat(const char *a, const char *b) {
    size_t la = strlen(a);
    size_t lb = strlen(b);
    char *s = malloc(la + lb + 1);
    if (s == NULL) { exit(1); }
    memcpy(s, a, la);
    memcpy(s + la, b, lb + 1);
    return s;
}

static int64_t run(int64_t n) {
    int64_t total = 0;
    for (int64_t i = 0; i < n; i++) {
        char digits[24];
        snprintf(digits, sizeof digits, "%lld", (long long)i);
        char *start = concat("item ", digits);
        char *s = concat(start, "!");
        free(start);
        total = total + (int64_t)strlen(s);
        free(s);
    }
    return total;
}

int main(void) {
    printf("%lld\n", (long long)run(5000000));
    return 0;
}
