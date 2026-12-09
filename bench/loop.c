#include <stdint.h>
#include <stdio.h>

static int64_t run(int64_t n) {
    int64_t total = 0;
    for (int64_t i = 0; i < n; i++) { total = total + (i * i) % 7; }
    return total;
}

int main(void) {
    printf("%lld\n", (long long)run(100000000));
    return 0;
}
