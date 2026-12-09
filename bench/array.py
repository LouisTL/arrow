def run(n, passes):
    xs = []
    i = 0
    while i < n:
        xs.append(i)
        i = i + 1
    total = 0
    for _ in range(passes):
        j = 0
        while j < len(xs):
            total = total + xs[j]
            j = j + 1
    return total

print(run(3000000, 20))
