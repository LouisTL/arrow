class P:
    __slots__ = ("x", "y")

    def __init__(self, x, y):
        self.x = x
        self.y = y


def run(n, passes):
    ps = []
    i = 0
    while i < n:
        ps.append(P(i, 0))
        i = i + 1
    for _ in range(passes):
        j = 0
        while j < len(ps):
            p = ps[j]
            p.y = p.y + p.x
            j = j + 1
    total = 0
    k = 0
    while k < len(ps):
        total = total + ps[k].y
        k = k + 1
    return total

print(run(1000000, 20))
